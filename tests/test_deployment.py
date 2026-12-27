"""The shipped deployment must be able to switch on everything the code reads.

``docker-compose.yml`` still forwarded the settings of an earlier version, so
``SKILLS_DIR``, ``MCP_CONFIG_FILE`` and ``ENABLED_PLUGINS`` could be set in
``.env`` and never reach the container. These tests hold the Compose file,
``.env.example`` and the image to the settings the code actually reads.
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

import pytest
import yaml

from forge_bot.config import Settings
from forge_bot.extensions.mcp import load_mcp_configs

ROOT = Path(__file__).resolve().parent.parent

_REQUIRED = {
    "FORGE_INSTANCE_URL": "https://gitea.example.com",
    "FORGE_API_TOKEN": "x",
    "FORGE_WEBHOOK_SECRET": "x",
    "LLM_API_KEY": "x",
}

# Settings that are deliberately not passed to the container.
_NOT_FORWARDED = {
    # Deprecated: nothing reads it, and the agent runtime is always used.
    "AGENT_ENABLED",
    # Nothing reads it either. WEBHOOK_PORT maps the host port, and the
    # container always listens on 8080.
    "WEBHOOK_PORT",
}

# Variables the container needs that are not forge-bot settings.
_CONTAINER_ONLY = {"DOCKER_HOST", "DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH"}


def _compose() -> dict:
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))


def _container_environment() -> dict[str, str]:
    """Return each variable the container is given, with the value Compose
    falls back to when the variable is not set.

    A variable Compose passes through with no fallback maps to an empty string.
    """
    environment: dict[str, str] = {}
    for entry in _compose()["services"]["forge-bot"]["environment"]:
        name, _, value = entry.partition("=")
        fallback = f"${{{name}:-"
        if value == f"${{{name}}}":
            environment[name] = ""
        elif value.startswith(fallback) and value.endswith("}"):
            environment[name] = value[len(fallback) : -1]
        else:
            environment[name] = value
    return environment


def _settings_names() -> set[str]:
    return {name.upper() for name in Settings.model_fields}


def test_compose_forwards_every_setting_the_code_reads() -> None:
    """A setting Compose leaves out cannot be switched on from .env."""
    forwarded = set(_container_environment())

    assert _settings_names() - _NOT_FORWARDED <= forwarded
    # A misspelled setting would show up here as a variable that is not one.
    assert forwarded - _settings_names() == _CONTAINER_ONLY


def test_compose_fallbacks_are_the_defaults_the_code_declares(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An unset variable must leave the container on the code's own default.

    Compose repeats each default so that it can leave the variable out when it
    is unset. A repeated default can drift from the one in Settings, and the
    container would then run with a setting the code never chose.
    """
    # No .env file is read here: the settings come from the environment alone.
    monkeypatch.chdir(tmp_path)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    environment = _container_environment()

    expected = Settings.load(**_REQUIRED).model_dump()

    for name, fallback in environment.items():
        if name not in _CONTAINER_ONLY:
            monkeypatch.setenv(name, fallback)

    assert Settings.load(**_REQUIRED).model_dump() == expected


def test_env_example_documents_every_forwarded_setting() -> None:
    """.env.example is the list an operator copies from."""
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    documented = set(re.findall(r"^#? ?([A-Z_]+)=", text, flags=re.MULTILINE))

    assert set(_container_environment()) - _CONTAINER_ONLY <= documented
    assert "AGENT_ENABLED" not in documented


def test_compose_mounts_skills_and_operator_config_where_the_settings_point() -> None:
    """The switches need their files inside the container."""
    compose = _compose()
    volumes = compose["services"]["forge-bot"]["volumes"]
    workdir = re.search(
        r"^WORKDIR (\S+)$", (ROOT / "Dockerfile").read_text(encoding="utf-8"), re.MULTILINE
    )
    assert workdir is not None
    skills_dir = _container_environment()["SKILLS_DIR"]

    assert f"./skills:{PurePosixPath(workdir[1], skills_dir)}:ro" in volumes
    assert "./config:/app/config:ro" in volumes
    # Compose creates a missing bind source as a directory owned by root, so
    # the repository ships both.
    assert (ROOT / "skills" / "README.md").is_file()
    assert (ROOT / "config" / "README.md").is_file()


def test_dind_client_certificates_are_mounted_at_the_sdk_path() -> None:
    """The DinD volume already contains client/, ca/, and server/."""
    service = _compose()["services"]["forge-bot"]

    # Mounting the whole volume at /certs/client would nest the PEM files one
    # directory too deep for docker.from_env(), which reads DOCKER_CERT_PATH.
    assert "dind-certs:/certs:ro" in service["volumes"]
    assert "DOCKER_CERT_PATH=/certs/client" in service["environment"]


def test_dind_certificate_sans_include_the_compose_service_name() -> None:
    """TLS verification must use the same hostname as DOCKER_HOST."""
    host = _container_environment()["DOCKER_HOST"]
    hostname = host.split("://", 1)[1].split(":", 1)[0]

    dind_environment = _compose()["services"]["dind"]["environment"]
    assert f"DOCKER_TLS_SAN=DNS:{hostname}" in dind_environment


def test_codegraph_image_is_loaded_into_dind_before_runtimes_start() -> None:
    """The review image must exist on the daemon that creates the container."""
    compose = _compose()
    assert "codegraph-image" in compose["services"]
    loader = compose["services"]["codegraph-image"]

    assert loader["image"] == "docker:27-cli"
    assert loader["depends_on"]["dind"]["condition"] == "service_healthy"
    assert "./Dockerfile.codegraph:/src/Dockerfile.codegraph:ro" in loader["volumes"]
    assert "dind-certs:/certs:ro" in loader["volumes"]
    command = " ".join(loader["command"])
    assert "build" in command
    assert "Dockerfile.codegraph" in command
    assert "SANDBOX_REVIEW_IMAGE" in command
    assert "pull" in command
    assert "SANDBOX_CHECKOUT_IMAGE" in command
    assert ".:/src" not in loader["volumes"]

    for service_name in ("forge-bot", "forge-bot-worker"):
        depends_on = compose["services"][service_name]["depends_on"]
        assert depends_on["codegraph-image"]["condition"] == (
            "service_completed_successfully"
        )


def test_codegraph_dockerfile_pins_the_offline_cli() -> None:
    """The review stage cannot install its CLI while it has no network."""
    dockerfile = (ROOT / "Dockerfile.codegraph").read_text(encoding="utf-8")

    assert "@colbymchenry/codegraph@1.6.0" in dockerfile
    assert "COPY " not in dockerfile


def test_operator_docs_explain_codegraph_image_distribution() -> None:
    """The operator-facing docs must name the DinD loading requirement."""
    for relative_path in ("README.md", "docs/tdd.md"):
        text = (ROOT / relative_path).read_text(encoding="utf-8")
        assert "codegraph-image" in text
        assert "Dockerfile.codegraph" in text
        assert ".env" in text


def test_mcp_example_loads_and_the_filled_in_copy_is_ignored() -> None:
    """The operator copies the example; the copy can hold credentials."""
    servers = load_mcp_configs([], str(ROOT / "config" / "mcp.example.yaml"))
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").split()

    assert [server.name for server in servers] == ["local-search", "documentation"]
    assert "config/mcp.yaml" in ignored


def test_image_reads_only_what_the_dockerignore_lets_through() -> None:
    """A build sends the whole checkout to the daemon unless told otherwise.

    A deployment checkout holds ``.env``, and a development one holds
    ``.venv``. The image copies a handful of paths, so the context is cut down
    to exactly those.
    """
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    copied = [
        source
        for sources in re.findall(r"^COPY (.+?) \S+$", dockerfile, flags=re.MULTILINE)
        for source in sources.split()
    ]
    patterns = [
        line.strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    let_back_in = {pattern[1:] for pattern in patterns if pattern.startswith("!")}

    assert "requirements-plugins.txt" in copied
    assert "-r requirements-plugins.txt" in dockerfile
    assert (ROOT / "requirements-plugins.txt").is_file()

    assert patterns[0] == "*"
    for source in copied:
        if source.endswith("/"):
            assert source in let_back_in and source + "**" in let_back_in
        else:
            assert source in let_back_in
