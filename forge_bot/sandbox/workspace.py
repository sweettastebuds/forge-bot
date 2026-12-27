"""Isolated, authenticated checkout and CodeGraph workspace for one pull request.

The checkout and review containers have different trust boundaries.  The
checkout container is writable and networked because Docker's archive API
cannot upload into a read-only root filesystem, even into a tmpfs.  It is
removed as soon as the exact head commit is checked out.  The review container
is read-only and network-free, and shares only the checkout volume.
"""

from __future__ import annotations

import asyncio
import io
import logging
import re
import socket
import tarfile
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, unquote, urlsplit, urlunsplit

import docker

from forge_bot.config import Settings
from forge_bot.models import Repository

logger = logging.getLogger(__name__)

_REPO_PATH = "/workspace/repo"
_CREDENTIAL_PATHS = ("/tmp/forge-token", "/tmp/forge-username", "/tmp/forge-askpass")
_ASKPASS_SCRIPT = b"""#!/bin/sh
case \"$1\" in
  *Username*|*username*) cat /tmp/forge-username ;;
  *Password*|*password*) cat /tmp/forge-token ;;
  *) exit 1 ;;
esac
"""
_QUERY_LIMIT = 5
_MAX_QUERY_CHARS = 8_000
_MAX_QUERY_SEARCH_CHARS = 200
_VOLUME_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_SHA_RE = re.compile(r"[0-9a-fA-F]{6,40}")

# A query callable is the only agent-facing part of a workspace.  In particular,
# containers, the token, and the clone URL never cross this interface.
SandboxQuery = Callable[[str], Awaitable[str]]


class WorkspaceError(RuntimeError):
    """A safe-to-log workspace failure with no credential-bearing detail."""


@dataclass(frozen=True)
class CheckoutSpec:
    """The exact repository and commit to check out for a pull request."""

    clone_url: str
    ref: str
    sha: str
    owner: str
    repo: str
    pull_number: int
    head_full_name: str


def _origin(parts: Any) -> tuple[str, str | None, int | None]:
    port = parts.port
    if port is None:
        port = 443 if parts.scheme.lower() == "https" else None
    return parts.scheme.lower(), parts.hostname.lower() if parts.hostname else None, port


def validated_clone_url(instance_url: str, repository: Repository) -> str:
    """Return an HTTPS clone URL confined to the configured Forge repository.

    A webhook controls repository metadata, so checking only the URL scheme is
    insufficient: without same-origin and repository-path checks it could send
    the Forge token to another host or another repository on this instance.
    """
    full_name = repository.full_name.strip("/")
    name_parts = full_name.split("/")
    if len(name_parts) != 2 or not all(name_parts) or any(
        part in {".", ".."} for part in name_parts
    ):
        raise WorkspaceError("repository metadata has an invalid full name")

    try:
        base = urlsplit(instance_url)
        candidate = urlsplit(repository.clone_url) if repository.clone_url else None
    except ValueError:
        raise WorkspaceError("clone URL could not be parsed") from None

    if base.scheme.lower() != "https" or base.username is not None or base.password is not None:
        raise WorkspaceError("configured Forge URL must be HTTPS without user information")
    if candidate is None:
        expected_path = base.path.rstrip("/") + "/" + quote(full_name, safe="/") + ".git"
        candidate = base._replace(path=expected_path, query="", fragment="")
    if candidate.scheme.lower() != "https":
        raise WorkspaceError("PR checkout requires HTTPS")
    if candidate.username is not None or candidate.password is not None:
        raise WorkspaceError("clone URL must not contain user information")
    if candidate.query or candidate.fragment:
        raise WorkspaceError("clone URL must not contain a query or fragment")
    if _origin(base) != _origin(candidate):
        raise WorkspaceError("clone URL must use the configured Forge origin")

    expected_path = base.path.rstrip("/") + "/" + quote(full_name, safe="/") + ".git"
    try:
        actual_path = unquote(candidate.path).rstrip("/")
        expected_path = unquote(expected_path).rstrip("/")
    except ValueError:
        raise WorkspaceError("clone URL path could not be parsed") from None
    if actual_path != expected_path or ".." in actual_path.split("/"):
        raise WorkspaceError("clone URL must point at the pull request head repository")

    # Rebuild rather than trusting userinfo/query components from a payload.
    return urlunsplit((candidate.scheme, candidate.netloc, candidate.path, "", ""))


def _credential_files(token: str, username: str) -> tuple[tuple[str, bytes, int], ...]:
    if not token or not username or any(char in token + username for char in "\r\n\x00"):
        raise WorkspaceError("checkout credentials contain an unsupported character")
    return (
        ("/tmp/forge-askpass", _ASKPASS_SCRIPT, 0o700),
        ("/tmp/forge-token", (token + "\n").encode(), 0o600),
        ("/tmp/forge-username", (username + "\n").encode(), 0o600),
    )


def _credential_archive(token: str, username: str) -> bytes:
    """Build a tar containing only fixed-name askpass files in container tmpfs."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for path, content, mode in _credential_files(token, username):
            info = tarfile.TarInfo(path.rsplit("/", 1)[-1])
            info.size = len(content)
            info.mode = mode
            archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def _write_file_via_stdin(container: Any, path: str, content: bytes, mode: int) -> None:
    """Write one fixed-name file when Docker cannot extract into tmpfs.

    Docker's archive API can return success without extracting into a tmpfs on
    some daemons. The fallback uses the hijacked exec connection for stdin;
    Docker SDK returns either a SocketIO wrapper or, for HTTPS, the TLS
    socket itself. Use the writable socket in either shape. Output is detached
    because some TLS hijacked connections do not reliably deliver EOF, so
    completion is determined by exec inspection instead of recv. The command
    contains only the fixed path and mode.
    """
    command = [
        "/bin/sh",
        "-c",
        f"umask 077; cat > {path}; chmod {mode:o} {path}",
    ]
    api = container.client.api
    exec_id = api.exec_create(
        container.id, command, stdin=True, stdout=False, stderr=False
    )["Id"]
    stream = api.exec_start(exec_id, socket=True)
    raw_socket = getattr(stream, "_sock", None)
    if raw_socket is None and hasattr(stream, "sendall"):
        raw_socket = stream
    if raw_socket is None:
        stream.close()
        raise RuntimeError("Docker exec stdin is unavailable")
    try:
        raw_socket.settimeout(30)
        raw_socket.sendall(content)
        raw_socket.shutdown(socket.SHUT_WR)
        deadline = time.monotonic() + 30
        while True:
            result = api.exec_inspect(exec_id)
            if result.get("ExitCode") is not None and not result.get("Running", False):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("Docker exec stdin write timed out")
            time.sleep(0.05)
    finally:
        stream.close()
    if result.get("ExitCode") != 0:
        raise RuntimeError("Docker exec stdin write failed")


def _output_text(output: Any) -> str:
    """Extract stdout without ever including stderr in an agent response."""
    if isinstance(output, tuple):
        output = output[0] if output else ""
    if isinstance(output, bytes):
        return output.decode("utf-8", errors="replace")
    return output if isinstance(output, str) else ""


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n... (truncated)"


def _name_part(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-") or "repository"


class RepositoryWorkspace:
    """Own the two containers and the volume for one PR review.

    Design rationale: credentials exist only in the checkout container's tmpfs
    and are deleted before that container is removed.  The public query method
    is intentionally narrow so agent tools cannot execute arbitrary container
    commands or read credential files.
    """

    def __init__(
        self,
        settings: Settings,
        client: Any,
        spec: CheckoutSpec,
        *,
        owns_client: bool = False,
        volume_name: str | None = None,
    ) -> None:
        if not _SHA_RE.fullmatch(spec.sha):
            raise WorkspaceError("pull request head SHA is invalid")
        self._settings = settings
        self._client = client
        self._spec = spec
        self._owns_client = owns_client
        self._volume_name = volume_name or self._make_volume_name()
        if not _VOLUME_NAME_RE.fullmatch(self._volume_name):
            raise WorkspaceError("workspace volume name is invalid")
        suffix = uuid.uuid4().hex[:12]
        self._checkout_name = f"forge-checkout-{suffix}"
        self._review_name = f"forge-review-{suffix}"
        self._volume: Any = None
        self._checkout: Any = None
        self._review: Any = None
        self._client_closed = False

    def _make_volume_name(self) -> str:
        prefix = _name_part(self._settings.sandbox_checkout_volume_prefix)
        return (
            f"{prefix}-{_name_part(self._spec.owner)}-{_name_part(self._spec.repo)}-"
            f"{self._spec.pull_number}-{uuid.uuid4().hex[:12]}"
        )

    async def _call(
        self, function: Callable[..., Any], *args: Any, timeout: float, **kwargs: Any
    ) -> Any:
        return await asyncio.wait_for(
            asyncio.to_thread(function, *args, **kwargs), timeout=timeout
        )

    async def _ensure_image(self, image: str) -> None:
        try:
            await self._call(self._client.images.get, image, timeout=30)
            return
        except docker.errors.ImageNotFound:
            pass
        try:
            await self._call(self._client.images.pull, image, timeout=300)
        except Exception:
            raise WorkspaceError("required sandbox image is unavailable") from None

    async def _create_container(
        self,
        image: str,
        *,
        name: str,
        network_mode: str,
        read_only: bool,
        environment: dict[str, str],
    ) -> Any:
        container = await self._call(
            self._client.containers.create,
            image,
            command=["infinity"],
            entrypoint=["/bin/sleep"],
            name=name,
            network_mode=network_mode,
            read_only=read_only,
            # Git executes the askpass helper from tmpfs; Docker defaults to noexec.
            tmpfs={"/tmp": "size=64m,exec"},
            environment=environment,
            volumes={self._volume_name: {"bind": "/workspace", "mode": "rw"}},
            mem_limit=self._settings.sandbox_memory,
            nano_cpus=max(1, int(self._settings.sandbox_cpus * 1_000_000_000)),
            pids_limit=256,
            timeout=30,
        )
        await self._call(container.start, timeout=30)
        # Docker can acknowledge start before the container state is visible.
        # Archive and exec operations require a running container, so wait for
        # the daemon's observed state instead of relying on the start return.
        for _ in range(20):
            await self._call(container.reload, timeout=30)
            if container.status == "running":
                return container
            await asyncio.sleep(0.1)
        raise WorkspaceError("sandbox container did not start")

    async def _exec(
        self, container: Any, command: list[str], timeout: float
    ) -> Any:
        return await self._call(
            container.exec_run, command, demux=True, timeout=timeout
        )

    async def _exec_checked(
        self,
        container: Any,
        command: list[str],
        timeout: float,
        error_message: str,
    ) -> Any:
        try:
            result = await self._exec(container, command, timeout)
        except Exception:
            raise WorkspaceError(error_message) from None
        if result.exit_code != 0:
            raise WorkspaceError(error_message)
        return result

    async def _upload_credentials(self, token: str, username: str) -> None:
        files = _credential_files(token, username)
        archive = _credential_archive(token, username)
        uploaded = False
        try:
            uploaded = await self._call(
                self._checkout.put_archive, "/tmp", archive, timeout=30
            )
        except Exception:
            uploaded = False

        check_command = [
            "/bin/sh",
            "-c",
            "test -f /tmp/forge-token && test -f /tmp/forge-username && "
            "test -x /tmp/forge-askpass",
        ]
        if uploaded:
            try:
                verification = await self._exec(self._checkout, check_command, 30)
                uploaded = verification.exit_code == 0
            except Exception:
                uploaded = False
        if uploaded:
            return

        # Some Docker daemons acknowledge archive extraction into tmpfs without
        # extracting it. Verify the files, then use exec stdin as a safe fallback.
        try:
            for path, content, mode in files:
                await self._call(
                    _write_file_via_stdin,
                    self._checkout,
                    path,
                    content,
                    mode,
                    timeout=30,
                )
            verification = await self._exec(self._checkout, check_command, 30)
        except Exception:
            raise WorkspaceError("checkout credentials could not be uploaded") from None
        if verification.exit_code != 0:
            raise WorkspaceError("checkout credentials could not be uploaded")

    async def _remove_credentials(self, container: Any | None = None) -> None:
        target = container or self._checkout
        if target is None:
            return
        # Argument arrays keep credential paths out of shell parsing and logs.
        await self._exec_checked(
            target,
            ["rm", "-f", *_CREDENTIAL_PATHS],
            self._settings.sandbox_git_timeout,
            "checkout credentials could not be removed",
        )

    async def _remove_container(self, container: Any | None = None) -> None:
        target = container or self._checkout
        if target is None:
            return
        await self._call(target.remove, timeout=30, force=True, v=True)

    async def start(self, *, token: str, username: str) -> None:
        """Clone the exact head, then initialize CodeGraph without credentials."""
        await self._ensure_image(self._settings.sandbox_checkout_image)
        self._volume = await self._call(
            self._client.volumes.create, name=self._volume_name, timeout=30
        )
        self._checkout = await self._create_container(
            self._settings.sandbox_checkout_image,
            name=self._checkout_name,
            network_mode="bridge",
            read_only=False,
            environment={},
        )
        await self._upload_credentials(token, username)

        # No token is placed in the URL, environment, argv, or repository config.
        clone_command = [
            "git",
            "-c",
            "credential.helper=",
            "-c",
            "core.askPass=/tmp/forge-askpass",
            "clone",
            "--no-checkout",
            "--",
            self._spec.clone_url,
            _REPO_PATH,
        ]
        await self._exec_checked(
            self._checkout,
            clone_command,
            self._settings.sandbox_git_timeout,
            "authenticated git clone failed",
        )
        await self._exec_checked(
            self._checkout,
            ["git", "-C", _REPO_PATH, "checkout", "--detach", self._spec.sha],
            self._settings.sandbox_git_timeout,
            "pull request head checkout failed",
        )
        revision = await self._exec_checked(
            self._checkout,
            ["git", "-C", _REPO_PATH, "rev-parse", "HEAD"],
            self._settings.sandbox_git_timeout,
            "checked out commit could not be verified",
        )
        actual_sha = _output_text(revision.output).strip().lower()
        if not actual_sha.startswith(self._spec.sha.lower()):
            raise WorkspaceError("checked out commit does not match the pull request head")

        # Delete credentials before the network-free stage can be created.
        await self._remove_credentials()
        await self._remove_container()
        self._checkout = None

        await self._ensure_image(self._settings.sandbox_review_image)
        self._review = await self._create_container(
            self._settings.sandbox_review_image,
            name=self._review_name,
            network_mode="none",
            read_only=True,
            # Fixed cache paths are safe; no host environment is inherited.
            environment={"HOME": "/tmp", "XDG_CACHE_HOME": "/tmp/.cache", "NO_COLOR": "1"},
        )
        # init creates the project metadata; index then performs the synchronous
        # full rebuild because init can return before its initial index is usable.
        await self._exec_checked(
            self._review,
            ["codegraph", "init", "-y", _REPO_PATH],
            self._settings.sandbox_codegraph_timeout,
            "CodeGraph indexing failed",
        )
        await self._exec_checked(
            self._review,
            ["codegraph", "index", "-q", _REPO_PATH],
            self._settings.sandbox_codegraph_timeout,
            "CodeGraph indexing failed",
        )

    async def query(self, search: str) -> str:
        """Run one bounded CodeGraph query in the network-free review container."""
        if self._review is None:
            raise WorkspaceError("workspace is not ready")
        if not search or len(search) > _MAX_QUERY_SEARCH_CHARS or "\x00" in search:
            raise ValueError("CodeGraph search must be non-empty and at most 200 characters")
        result = await self._exec_checked(
            self._review,
            [
                "codegraph",
                "query",
                "-p",
                _REPO_PATH,
                "-j",
                "-l",
                str(_QUERY_LIMIT),
                "--",
                search,
            ],
            self._settings.sandbox_codegraph_timeout,
            "CodeGraph query failed",
        )
        return _truncate(_output_text(result.output), _MAX_QUERY_CHARS)

    async def close(self) -> None:
        """Best-effort, idempotent cleanup on every exit path.

        Cleanup deliberately continues after individual failures: a failed
        remove must not strand the other container or the volume.  Only exception
        types are logged because Docker errors can contain commands or URLs.
        """
        checkout = self._checkout
        if checkout is not None:
            try:
                await self._remove_credentials(checkout)
            except Exception as exc:
                logger.warning("Checkout credential cleanup failed (%s)", type(exc).__name__)
            try:
                await self._remove_container(checkout)
            except Exception as exc:
                logger.warning("Checkout container cleanup failed (%s)", type(exc).__name__)
            else:
                self._checkout = None

        review = self._review
        if review is not None:
            try:
                await self._call(review.remove, timeout=30, force=True, v=True)
            except Exception as exc:
                logger.warning("Review container cleanup failed (%s)", type(exc).__name__)
            else:
                self._review = None

        if self._volume is not None:
            try:
                await self._call(self._volume.remove, timeout=30, force=True)
            except Exception as exc:
                logger.warning("Workspace volume cleanup failed (%s)", type(exc).__name__)
            else:
                self._volume = None

        if self._owns_client and not self._client_closed:
            try:
                await self._call(self._client.close, timeout=30)
            except Exception as exc:
                logger.warning("Workspace client cleanup failed (%s)", type(exc).__name__)
            self._client_closed = True


class WorkspaceFactory:
    """Create started workspaces with an injectable Docker client factory."""

    def __init__(
        self,
        settings: Settings,
        *,
        client_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._settings = settings
        self._client_factory = client_factory or docker.from_env

    async def create(
        self, spec: CheckoutSpec, *, token: str, username: str
    ) -> RepositoryWorkspace:
        try:
            client = await asyncio.to_thread(self._client_factory)
        except Exception:
            raise WorkspaceError("Docker client could not be created") from None
        try:
            workspace = RepositoryWorkspace(
                self._settings, client, spec, owns_client=True
            )
        except Exception:
            try:
                await asyncio.to_thread(client.close)
            except Exception as exc:
                logger.warning("Workspace client cleanup failed (%s)", type(exc).__name__)
            raise WorkspaceError("PR workspace could not be initialized") from None
        try:
            await workspace.start(token=token, username=username)
        except Exception:
            await workspace.close()
            raise WorkspaceError("PR workspace could not be initialized") from None
        return workspace


__all__ = [
    "CheckoutSpec",
    "RepositoryWorkspace",
    "SandboxQuery",
    "WorkspaceError",
    "WorkspaceFactory",
    "validated_clone_url",
]
