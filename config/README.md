# Operator configuration

`docker-compose.yml` mounts this directory read-only at `/app/config` inside
the container. The container cannot write here.

| File | Purpose | Setting in `.env` |
| --- | --- | --- |
| `mcp.yaml` | MCP servers. Copy `mcp.example.yaml` and replace both of its servers with your own. | `MCP_CONFIG_FILE=/app/config/mcp.yaml` |
| `sandbox-images.json` | Optional override for the sandbox image registry. Start from the `sandbox-images.json` in the repository root. | `SANDBOX_IMAGES_FILE=/app/config/sandbox-images.json` |

Neither file is read until its setting names it.

`mcp.yaml` is ignored by git, because server headers and environment values
can carry credentials. Compose reads `.env` and passes each setting to the
container.

Agent Skills are not configured here. They live in [`../skills`](../skills).
