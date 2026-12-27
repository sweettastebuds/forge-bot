# forge-bot

AI-powered bot for Gitea and Forgejo. Receives webhook events, reviews PRs, answers questions on issues, and executes code in sandboxed containers — all via any OpenAI-compatible LLM.

## Quick Start

```bash
cp .env.example .env
# Edit .env with your Gitea/Forgejo URL, API token, webhook secret, and LLM config
docker compose up -d
```

Then add a webhook on your Gitea/Forgejo repo:
- **URL:** `https://your-bot-host:8080/webhook`
- **Secret:** same as `FORGE_WEBHOOK_SECRET` in `.env`
- **Events:** Pull Request, Issue Comment

## How It Works

1. Bot runs as a regular Gitea/Forgejo user account with an API token
2. Receives `pull_request` and `issue_comment` webhooks
3. Returns HTTP 200 immediately (Gitea has a 5s delivery timeout)
4. Enqueues the delivery on a durable DBOS/Postgres queue; a separate worker
   process routes it: fetches diffs/context, calls LLM, posts comments
5. Optionally runs code in ephemeral Docker containers via DinD

### Per-PR CodeGraph workspaces

With `SANDBOX_WORKSPACE_ENABLED=true` (the default), a PR review uses two
short-lived containers. The writable, networked checkout container clones the
exact PR head with a temporary askpass helper; the helper and token are removed
before the checkout container is destroyed. The review container is read-only
and network-free, shares only the checkout volume, and exposes bounded CodeGraph
queries to the review agent. Workspace setup failures fall back to the existing
API-diff review.

Compose runs a `codegraph-image` one-shot service before the web and worker
containers. It preloads the checkout image and builds the pinned
`Dockerfile.codegraph` image into the same DinD daemon used by PR workspaces.
Only that Dockerfile is mounted as build context, so `.env` and the rest of the
checkout are not sent to the daemon. See [docs/tdd.md](docs/tdd.md) for the
lifecycle and deployment details.

## Trigger Conditions

| Event | When bot acts |
|-------|--------------|
| PR opened/updated | Bot is in assignees or requested reviewers |
| Comment on issue/PR | Bot is @mentioned or assigned to the issue |
| `/run python` in comment | Executes code block in sandbox, posts result |
| `/review` in PR comment | Re-runs code review on current diff |
| Issue assigned to bot | Posts greeting/triage response |

## Architecture

```
Gitea/Forgejo → webhook → FastAPI (HMAC verify, DBOS enqueue, return 200)
                              ↓ durable Postgres queue → worker process
                         Event Router → Handler
                              ↓
                    ┌─────────┼──────────┐
                    ↓         ↓          ↓
              Forge API    LLM API    Sandbox
              (httpx)     (pydantic-ai) (DinD)
```

**Optional RAG:** Retrieves matching pieces of a repository's own code as context for answers and reviews. It is off by default, a repository is indexed only by the `/index` command, and the shipped image cannot run it. See [docs/rag.md](docs/rag.md).

**Agent capabilities:** Every LLM request uses the Pydantic AI runtime, which
supports deferred Agent Skills, configured MCP servers, read-only Forge tools,
and explicitly enabled installed-package plugins. Invalid extension configuration
fails startup rather than selecting a fallback LLM path. See
[docs/extensions.md](docs/extensions.md) for configuration, security boundaries,
and examples.

## Configuration

All config via environment variables. See `.env.example` for the full list.

**Required:**
| Variable | Description |
|----------|-------------|
| `FORGE_INSTANCE_URL` | Gitea/Forgejo base URL |
| `FORGE_API_TOKEN` | Bot account API token |
| `FORGE_WEBHOOK_SECRET` | HMAC secret for webhook verification |
| `LLM_API_KEY` | API key for LLM endpoint |

**Key optional:**
| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Any OpenAI-compatible endpoint |
| `LLM_MODEL` | `gpt-4o` | Model name |
| `SANDBOX_ENABLED` | `true` | Enable `/run` code execution |
| `RAG_ENABLED` | `false` | Use an index built by `/index` as context for answers and reviews. See [docs/rag.md](docs/rag.md) |

### Skills, MCP servers and plugins

The Pydantic AI runtime can use Agent Skills, MCP servers, and installed
plugins. All three stay off until configured.

| To use | What to do |
|--------|------------|
| Agent Skills | Put each skill in `skills/` as a directory with a `SKILL.md`. The directory is mounted into the container |
| MCP servers | Copy `config/mcp.example.yaml` to `config/mcp.yaml`, fill it in, and set `MCP_CONFIG_FILE=/app/config/mcp.yaml` |
| Plugins | Add the package to `requirements-plugins.txt`, rebuild, and set `ENABLED_PLUGINS` to its entry-point names |

Each setting in `.env` is passed to the container. See
[docs/extensions.md](docs/extensions.md#running-with-docker-compose) for the
format of each one and [config/README.md](config/README.md) for the files.

## Local Models (Ollama)

forge-bot works with any OpenAI-compatible endpoint, including [Ollama](https://ollama.com) for local/self-hosted models.

### Setup

```bash
# .env
LLM_BASE_URL=http://ollama:11434/v1
LLM_MODEL=gemma3:12b
LLM_API_KEY=ollama              # Ollama ignores this but the field is required
LLM_CONTEXT_WINDOW=8192         # Match your model's context window
```

### Choosing a Model

| Size | Examples | VRAM | Best For | Limitations |
|------|----------|------|----------|-------------|
| 1-3B | gemma3:1b, phi-4-mini | 2-4 GB | Simple Q&A, fast responses | Poor instruction following, frequent hallucination, limited context |
| 7-8B | mistral:7b, llama3.1:8b, gemma3:4b | 6-8 GB | General use, good balance | May struggle with complex multi-file context |
| 12-14B | gemma3:12b, qwen2.5:14b | 10-16 GB | Code review, detailed answers | Needs adequate VRAM, slower |
| 27B+ | gemma3:27b, llama3.1:70b, qwen2.5:72b | 20-48 GB | Best local quality | High hardware requirements |

### Recommended Settings

| Model Size | `LLM_CONTEXT_WINDOW` | `LLM_MAX_TOKENS` | `LLM_TEMPERATURE` | Notes |
|------------|----------------------|-------------------|--------------------|-------|
| 1-3B | 2048 | 1024 | 0.1 | Lower temperature reduces hallucination |
| 7-8B | 4096 | 2048 | 0.15 | Good starting point for most setups |
| 12-14B | 8192 | 4096 | 0.2 | Default settings work well |
| 27B+ | 32768 | 4096 | 0.2 | Can handle larger context comfortably |
| Cloud API | 32768 | 4096 | 0.2 | GPT-4o, Claude, etc. |

### Tips for Small Models

- **Set `LLM_CONTEXT_WINDOW` accurately** — the bot auto-adjusts how much conversation history and file context it sends to the model based on this value, and rejects any single request whose input exceeds it
- **Lower the temperature** — `0.1` reduces creative hallucination on smaller models
- **Reduce `LLM_MAX_TOKENS`** — smaller models produce better, more focused output with lower limits
- **Use Ollama's `num_ctx` parameter** — ensure Ollama allocates enough context: `ollama run gemma3:12b --num_ctx 8192`
- **Monitor VRAM** — if the model runs out of VRAM it falls back to CPU, causing extreme slowdowns

## Project Structure

```
forge_bot/
├── server.py          # FastAPI app, webhook endpoint, HMAC
├── config.py          # pydantic-settings config
├── agent.py           # Pydantic AI runtime and read-only Forge tools
├── extensions/        # Agent Skills, MCP servers, and opt-in plugins
├── router.py          # Event type → handler dispatch
├── models.py          # Pydantic models for webhook payloads
├── handlers/          # PR review, issue comment, assignment
├── clients/           # Gitea/Forgejo API + LLM clients
├── sandbox/           # DinD container orchestration
├── rag/               # Optional: ingest, chunk, embed, retrieve
└── utils/             # Dedup, diff parsing, formatting
```

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
pytest
```

## License

MIT
