# Agent extensions: skills, MCP, and plugins

All LLM requests use one Pydantic AI `AgentRuntime`. There is no legacy
OpenAI chat fallback. Skills, MCP servers, read-only Forge tools, and explicitly
enabled plugins are registered as runtime capabilities; webhook handlers and
comment posting remain in the existing handlers.

## Skills

A skill is a directory containing `SKILL.md`. The default `SKILLS_DIR` is
`skills`; set it to another directory or an empty string to disable discovery.
Discovery is recursive and only reads `SKILL.md` files.

```text
skills/
  code-review/
    SKILL.md
  release-notes/
    SKILL.md
```

The frontmatter follows the Agent Skill specification. `name` must match the
parent directory, use lowercase alphanumeric/hyphen characters, and contain no
leading, trailing, or consecutive hyphens. `description` is required. Optional
fields include `license`, `compatibility`, `metadata`, and `allowed-tools`.
`allowed-tools` is a space-separated string; because these skills are
instruction-only, it is not used to execute scripts or grant executable tools.

Skills are registered as deferred Pydantic AI capabilities. Their bodies are
loaded on demand rather than added to every request. No skill script is run
automatically.

A skill can also be requested explicitly: in the comment that mentions the bot,
write `/skill code-review` (using the configured `BOT_COMMAND_PREFIX`) to inject
that skill's instructions eagerly. Only that comment is a command surface:

- Quoted lines (`>`) and inline or fenced code in it are ignored.
- A repeated name is loaded once.
- Other text the bot reads (pull request descriptions, diffs, earlier
  comments) is never scanned for `/skill`, so a diff that mentions the command
  can neither load a skill nor abort a review.
- An unknown name does not cost the answer. It is left out, every requested
  skill that is installed still loads, and the reply opens with a note naming
  the unknown name and the available skills. The note repeats a name only when
  it is plain text, so a pasted mention or markup is never echoed.

## MCP servers

Set `MCP_CONFIG_FILE` to a YAML or JSON file, or provide `MCP_SERVERS` as JSON for
inline configuration. A file can contain a top-level `mcp_servers` list, a single
server object, or a mapping keyed by server name.

```yaml
mcp_servers:
  - name: local-search
    command: /usr/local/bin/repo-mcp
    args: ["--offline"]
    env:
      REPO_ROOT: /srv/repos
    allowed_tools: ["search"]
    defer_loading: true

  - name: documentation
    url: https://mcp.example.com/stream
    headers:
      Authorization: "Bearer replace-with-a-secret"
    include_instructions: false
```

Exactly one of `command` or `url` is required for each server. stdio servers use
`command`, `args`, optional `env`, and optional `cwd`; HTTP servers use `url` and
optional `headers`. Other fields are:

| Field | Meaning |
| --- | --- |
| `enabled` | Include the server in the runtime; default `true`. |
| `defer_loading` | Let the model load the server capability on demand. |
| `include_instructions` | Include MCP server instructions; default `false` for untrusted servers. |
| `allowed_tools` | Tool names exposed by this server. Omit it to expose every tool. |
| `tool_prefix` | Override the model-facing tool namespace. |
| `timeout` / `connect_timeout` | Read and initialization timeouts in seconds. |

An explicit `allowed_tools: []` is rejected at startup. It is never read as
"no restriction", which would silently expose every tool the server offers.

Capability construction does not connect to a server or start a process. The
runtime opens toolset connections when the agent starts and closes them on
shutdown. stdio servers are started without `keep_alive`, so their subprocess
stops when the runtime closes instead of outliving it. Server names are
validated, and names that sanitize to the same MCP capability ID are rejected.

Secrets stay in configuration or environment values. Diagnostics report field
names and validation messages, not header values, environment values, or raw
validation input. This holds for inline `MCP_SERVERS` as well: invalid settings
stop startup with a `ConfigurationError` that names the invalid fields. YAML
read errors report the OS error; parse errors report `invalid YAML` without
echoing file contents. Do not put credentials in logs or share a configuration
file containing them.

## Failure logs

A failed step is logged as its exception type and its stack, never third-party
exception text: a library's message can hold a request body, a URL with a
token, or the input a validator rejected. Frames name code, not values. The
bot's own errors (`ConfigurationError`, `SkillError`, `MCPConfigError`, and the
base `ExtensionError`) also log their message, because forge-bot wrote it to
name a setting, file, or field.

A `PluginError` is the exception. A plugin may have written that message
itself, so the server logs only its type and stack, and the plugin loader logs
its own messages, such as `Could not load plugin 'name': TypeError`. A plugin
that raises during registration stops startup with the exception type, and its
exception text never reaches the log. Every failure log in the package goes
through `forge_bot.utils.logsafe`; a test fails the suite on any other.

## Plugins

Plugins are optional, installed Python packages. They are **not** discovered from
a repository directory and are **not** imported unless explicitly enabled.

Declare an entry point in the plugin package:

```toml
[project.entry-points."forge_bot.plugins"]
my_extension = "my_extension:register"
```

The entry point resolves to `register(ctx)` (or a module containing that
function). Set `ENABLED_PLUGINS=my_extension` to opt in. The context provides:

- `register_capability(capability)` for a Pydantic AI capability bundle.
- `register_tool(tool, id=..., description=..., defer_loading=...)` for one tool.
- `register_skill(path)` for a bundled skill directory, validated like any other
  skill.

Plugins are arbitrary trusted Python code. Install them only from sources you
trust, and keep the enable list small. A plugin must not be treated as a safe
sandbox merely because it is explicitly enabled.

## Forge tools and startup behavior

When a Forge client is available, the runtime exposes read-only tools for file
content, repository trees, commits, pull request diffs, and changed-file metadata.
Paths must be relative and cannot contain `..`; commit SHAs are validated. File,
tree, diff, request, and tool-call limits bound the data and agent loop.
`LLM_CONTEXT_WINDOW` caps the input of each request, measured per request, so a
multi-step tool run is not cut short by a cumulative total. Comment posting
remains in the existing handlers rather than being exposed to the model.

Invalid skills, MCP configuration, plugins, or capability IDs fail startup with
a sanitized `ExtensionError`. The server logs the extension error type, closes
the Forge client, and aborts startup; it never silently selects another LLM API.
`AGENT_ENABLED` is a deprecated compatibility setting and has no effect.

## Running with Docker Compose

Each setting in `.env` reaches the container as its own variable, written
`NAME=${NAME:-default}`. The default is the one the code declares, so an unset
variable leaves the code's own default in place, and a test holds the two lists
equal.

Three of the switches need files. They are mounted read-only instead of being
baked into the image:

| To use | Put it in | Set in `.env` |
| --- | --- | --- |
| Agent Skills | `skills/`, mounted at `/app/skills` | Nothing. `SKILLS_DIR` already points there |
| MCP servers | `config/`, mounted at `/app/config` | `MCP_CONFIG_FILE=/app/config/mcp.yaml` |
| A sandbox image override | `config/` | `SANDBOX_IMAGES_FILE=/app/config/sandbox-images.json` |

Start from `config/mcp.example.yaml` and `config/README.md`. The copy you fill
in, `config/mcp.yaml`, is ignored by git.

A plugin has to be installed before `ENABLED_PLUGINS` can load it. The image
installs `requirements-plugins.txt` for that purpose: add the plugin there and
rebuild.

`.dockerignore` lets only what the image copies into the build, so the rest of
the checkout, `.env` and `.venv` included, is not sent to the Docker daemon.

## Verification

```bash
pytest
ruff check forge_bot/ tests/
```

The test suite includes a real stdio MCP server integration test, skill and plugin
validation tests, Forge tool tests, and the existing webhook/handler suite.
