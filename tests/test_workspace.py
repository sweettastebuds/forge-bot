"""Regression tests for the isolated per-PR repository workspace."""

from __future__ import annotations

import io
import socket
import tarfile
from types import SimpleNamespace
from typing import Any

import pytest

import forge_bot.sandbox.workspace as workspace_module
from forge_bot.config import Settings
from forge_bot.models import Repository
from forge_bot.sandbox.workspace import (
    CheckoutSpec,
    RepositoryWorkspace,
    WorkspaceError,
    validated_clone_url,
)

SHA = "a" * 40
TOKEN = "dummy-not-a-secret"


@pytest.fixture
def settings() -> Settings:
    return Settings.model_validate(
        {
            "forge_instance_url": "https://gitea.example.com",
            "forge_api_token": TOKEN,
            "forge_webhook_secret": "test-secret",
            "llm_api_key": "test-llm-key",
            "skills_dir": "",
            "sandbox_checkout_image": "checkout-test",
            "sandbox_review_image": "review-test",
            "sandbox_git_timeout": 5,
            "sandbox_codegraph_timeout": 5,
        }
    )


@pytest.fixture
def spec() -> CheckoutSpec:
    return CheckoutSpec(
        clone_url="https://gitea.example.com/owner/repo.git",
        ref="feature",
        sha=SHA,
        owner="owner",
        repo="repo",
        pull_number=7,
        head_full_name="owner/repo",
    )


class _Volume:
    def __init__(self, client: _Client, name: str) -> None:
        self.client = client
        self.name = name
        self.removed = False

    def remove(self, *, force: bool = False) -> None:
        self.removed = True
        self.client.events.append(("volume-remove", self.name, force))


class _Container:
    def __init__(self, client: _Client, image: str, kwargs: dict[str, Any]) -> None:
        self.client = client
        self.image = image
        self.kwargs = kwargs
        self.commands: list[list[str]] = []
        self.archive: bytes | None = None
        self.started = False
        self.removed = False
        self.status = "created"
        self.remove_attempts = 0
        self.fail_remove = False
        self.remove_v = False

    def start(self) -> None:
        self.started = True
        self.client.events.append(("start", self.image))

    def reload(self) -> None:
        self.status = "running"
        self.client.events.append(("reload", self.image))

    def put_archive(self, path: str, data: bytes) -> bool:
        assert path == "/tmp"
        self.archive = data
        self.client.events.append(("archive", self.image))
        return True

    def exec_run(self, command: list[str], *, demux: bool = False) -> SimpleNamespace:
        assert demux is True
        self.commands.append(command)
        self.client.events.append(("exec", self.image, command))
        if self.client.fail_clone and command[:1] == ["git"] and "clone" in command:
            return SimpleNamespace(exit_code=1, output=(b"", b"clone failed"))
        if self.client.fail_init and command[:2] in (
            ["codegraph", "init"],
            ["codegraph", "index"],
        ):
            return SimpleNamespace(exit_code=1, output=(b"", b"index failed"))
        if command[:2] == ["/bin/sh", "-c"] and "test -f" in command[2]:
            visible = self.client.archive_visible
            return SimpleNamespace(exit_code=0 if visible else 1, output=(b"", b""))
        if command[-1:] == ["HEAD"]:
            output = (SHA.encode() + b"\n", b"")
        elif command[:2] == ["codegraph", "query"]:
            output = (b"x" * 9_000, b"")
        else:
            output = (b"ok", b"")
        return SimpleNamespace(exit_code=0, output=output)

    def remove(self, *, force: bool = False, v: bool = False) -> None:
        self.remove_v = v
        self.remove_attempts += 1
        if self.fail_remove and self.remove_attempts == 1:
            raise RuntimeError("simulated remove failure")
        self.removed = True
        self.client.events.append(("container-remove", self.image, force))


class _Client:
    def __init__(self) -> None:
        self.events: list[tuple[Any, ...]] = []
        self.created_containers: list[_Container] = []
        self.volume: _Volume | None = None
        self.closed = False
        self.fail_clone = False
        self.fail_init = False
        self.archive_visible = True
        # These are small test doubles for Docker's collection attributes.
        self.images: Any = SimpleNamespace(get=lambda image: object(), pull=lambda image: object())
        self.volumes: Any = SimpleNamespace(create=self._create_volume)
        self.containers: Any = SimpleNamespace(create=self._create_container)

    def _create_volume(self, *, name: str) -> _Volume:
        self.volume = _Volume(self, name)
        self.events.append(("volume-create", name))
        return self.volume

    def _create_container(self, image: str, **kwargs: Any) -> _Container:
        container = _Container(self, image, kwargs)
        self.created_containers.append(container)
        self.events.append(("container-create", image, kwargs))
        return container

    def close(self) -> None:
        self.closed = True


def _make_client() -> _Client:
    return _Client()


def _workspace(settings: Settings, spec: CheckoutSpec, client: _Client) -> RepositoryWorkspace:
    return RepositoryWorkspace(
        settings,
        client,
        spec,
        volume_name="forge-checkout-owner-repo-7-test",
    )


async def test_workspace_isolates_checkout_and_bounds_queries(
    settings: Settings, spec: CheckoutSpec
) -> None:
    client = _make_client()
    workspace = _workspace(settings, spec, client)

    await workspace.start(token=TOKEN, username="forge-bot")
    checkout, review = client.created_containers

    assert ("reload", "checkout-test") in client.events
    assert ("reload", "review-test") in client.events
    assert checkout.kwargs["read_only"] is False
    assert checkout.kwargs["network_mode"] == "bridge"
    assert checkout.kwargs["environment"] == {}
    assert checkout.kwargs["tmpfs"] == {"/tmp": "size=64m,exec"}
    assert review.kwargs["read_only"] is True
    assert review.kwargs["network_mode"] == "none"
    assert review.kwargs["volumes"] == checkout.kwargs["volumes"]
    init_command = ["codegraph", "init", "-y", "/workspace/repo"]
    index_command = ["codegraph", "index", "-q", "/workspace/repo"]
    assert init_command in review.commands
    assert index_command in review.commands
    assert review.commands.index(init_command) < review.commands.index(index_command)
    assert TOKEN not in repr(review.kwargs["environment"])
    assert all(TOKEN not in " ".join(command) for command in checkout.commands)

    with tarfile.open(fileobj=io.BytesIO(checkout.archive or b""), mode="r") as archive:
        assert set(archive.getnames()) == {"forge-askpass", "forge-token", "forge-username"}
        assert archive.getmember("forge-token").mode == 0o600
        token_file = archive.extractfile("forge-token")
        assert token_file is not None
        assert token_file.read() == TOKEN.encode() + b"\n"

    # The checkout is gone before the review/index container is created.
    remove_checkout = client.events.index(("container-remove", "checkout-test", True))
    create_review = next(
        index
        for index, event in enumerate(client.events)
        if event[0] == "container-create" and event[1] == "review-test"
    )
    assert remove_checkout < create_review
    assert [
        "rm",
        "-f",
        "/tmp/forge-token",
        "/tmp/forge-username",
        "/tmp/forge-askpass",
    ] in checkout.commands

    result = await workspace.query("WorkerRuntime")
    assert len(result) < 9_000
    query_command = review.commands[-1]
    assert query_command[:2] == ["codegraph", "query"]
    assert query_command[-2:] == ["--", "WorkerRuntime"]
    assert query_command[query_command.index("-l") + 1] == "5"

    await workspace.close()
    assert checkout.removed and review.removed
    assert checkout.remove_v is True
    assert review.remove_v is True
    assert client.volume is not None and client.volume.removed
    await workspace.close()  # idempotent


async def test_workspace_cleanup_runs_after_checkout_failure(
    settings: Settings, spec: CheckoutSpec
) -> None:
    client = _make_client()
    client.fail_clone = True
    workspace = _workspace(settings, spec, client)

    with pytest.raises(WorkspaceError, match="authenticated git clone failed") as error:
        await workspace.start(token=TOKEN, username="forge-bot")
    assert TOKEN not in str(error.value)
    await workspace.close()

    checkout = client.created_containers[0]
    assert [
        "rm",
        "-f",
        "/tmp/forge-token",
        "/tmp/forge-username",
        "/tmp/forge-askpass",
    ] in checkout.commands
    assert checkout.removed
    assert client.volume is not None and client.volume.removed


@pytest.mark.parametrize(
    "clone_url",
    [
        "https://evil.example.com/owner/repo.git",
        "http://gitea.example.com/owner/repo.git",
        "https://gitea.example.com/other/repo.git",
        "https://user:password@gitea.example.com/owner/repo.git",
        "git@gitea.example.com:owner/repo.git",
    ],
)
def test_clone_url_rejects_credential_redirects(clone_url: str) -> None:
    repository = Repository(full_name="owner/repo", clone_url=clone_url)
    with pytest.raises(WorkspaceError):
        validated_clone_url("https://gitea.example.com", repository)


def test_clone_url_is_constructed_without_credentials() -> None:
    repository = Repository(full_name="owner/repo", clone_url="")
    assert validated_clone_url("https://gitea.example.com", repository) == (
        "https://gitea.example.com/owner/repo.git"
    )


async def test_archive_upload_is_verified_and_falls_back_to_stdin(
    settings: Settings, spec: CheckoutSpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_client()
    client.archive_visible = False
    writes: list[tuple[str, bytes, int]] = []

    def fake_write(container: Any, path: str, content: bytes, mode: int) -> None:
        writes.append((path, content, mode))
        client.archive_visible = True

    monkeypatch.setattr(workspace_module, "_write_file_via_stdin", fake_write, raising=False)
    workspace = _workspace(settings, spec, client)
    try:
        await workspace.start(token=TOKEN, username="forge-bot")
        assert [path for path, _, _ in writes] == [
            "/tmp/forge-askpass",
            "/tmp/forge-token",
            "/tmp/forge-username",
        ]
        assert writes[1][1] == TOKEN.encode() + b"\n"
        checkout = client.created_containers[0]
        assert all(TOKEN not in " ".join(command) for command in checkout.commands)
    finally:
        await workspace.close()


@pytest.mark.parametrize("nested_socket", [False, True], ids=["tls-direct", "nested"])
def test_stdin_write_accepts_docker_socket_shapes(nested_socket: bool) -> None:
    class FakeSocket:
        def __init__(self) -> None:
            self.sent = b""
            self.shutdown_write = False

        def sendall(self, content: bytes) -> None:
            self.sent += content

        def shutdown(self, how: int) -> None:
            assert how == socket.SHUT_WR
            self.shutdown_write = True

        def settimeout(self, timeout: float) -> None:
            pass

        def recv(self, size: int) -> bytes:
            raise AssertionError("credential writes must not wait for socket EOF")

        def close(self) -> None:
            pass

    class FakeStream:
        def __init__(self, raw_socket: FakeSocket) -> None:
            self._sock = raw_socket

        def close(self) -> None:
            pass

    class FakeAPI:
        def __init__(self, stream: Any) -> None:
            self.stream = stream
            self.inspected = False
            self.inspect_calls = 0

        def exec_create(self, *args: Any, **kwargs: Any) -> dict[str, str]:
            assert kwargs["stdin"] is True
            return {"Id": "exec-id"}

        def exec_start(self, exec_id: str, socket: bool) -> Any:
            assert socket is True
            return self.stream

        def exec_inspect(self, exec_id: str) -> dict[str, Any]:
            self.inspected = True
            self.inspect_calls += 1
            if self.inspect_calls == 1:
                return {"ExitCode": None, "Running": True}
            return {"ExitCode": 0, "Running": False}

    raw_socket = FakeSocket()
    stream: Any = FakeStream(raw_socket) if nested_socket else raw_socket
    api = FakeAPI(stream)
    container = SimpleNamespace(id="container-id", client=SimpleNamespace(api=api))
    workspace_module._write_file_via_stdin(
        container, "/tmp/forge-token", b"dummy-not-a-secret\n", 0o600
    )
    assert raw_socket.sent == b"dummy-not-a-secret\n"
    assert raw_socket.shutdown_write
    assert api.inspected
    assert api.inspect_calls == 2


async def test_close_retries_container_removal_before_volume_cleanup(
    settings: Settings, spec: CheckoutSpec
) -> None:
    client = _make_client()
    workspace = _workspace(settings, spec, client)
    checkout = client._create_container("checkout-test")
    volume = client._create_volume(name="forge-checkout-owner-repo-7-test")
    workspace._checkout = checkout
    workspace._volume = volume
    checkout.fail_remove = True

    await workspace.close()
    assert checkout.remove_attempts == 1
    assert not checkout.removed

    await workspace.close()
    assert checkout.remove_attempts == 2
    assert checkout.removed
    assert volume.removed
