# RAG: what it does, and what it does not

RAG, retrieval-augmented generation, gives the bot pieces of a repository's own
code as context when it answers a question or reviews a pull request. It is
optional and off by default, and it does less than its settings suggest. This
page describes the code as it behaves today.

## At a glance

| Question | Answer |
| --- | --- |
| Is it on? | No, unless `RAG_ENABLED=true`. |
| Can the shipped image run it? | No. Its dependencies are not installed. |
| What indexes a repository? | Only the `/index` command. Nothing else does. |
| What uses the index? | `@bot <question>`, and every PR review. |
| What happens with no index? | The reply is written without retrieved context, and nothing says so. |
| What keeps an index current? | Nothing. Run `/index` again. |

## Nothing is indexed until `/index` is run

With RAG enabled, an answer and a review each ask the index for the pieces of
code closest to the request (`forge_bot/rag/pipeline.py`, `retrieve`). When the
repository has no index yet, that call returns an empty string. The reply is
then written without retrieved context. No handler indexes a repository on
first use, and nothing in the reply or the log says that context was missing.

The `/index` command is the only way an index gets built:

- It indexes the repository's default branch.
- It reads the files through the Forge API. Nothing is cloned.
- It starts over every time it is run.
- It stores one collection per repository, named `owner/repo`, under
  `RAG_STORE_PATH`.
- When it finishes, the bot replies `Re-indexed repository — N chunks stored.`

An index is a snapshot. After the repository changes, answers are built from
the old code until someone runs `/index` again.

With RAG disabled, the command replies
`RAG indexing is disabled on this instance (set `RAG_ENABLED=true` to enable).`

## The shipped image cannot run it

The dependencies are listed in `requirements-rag.txt`, and the image installs
only `requirements.txt`. With `RAG_ENABLED=true` in that image:

- `/index` replies ``Indexing failed: `ModuleNotFoundError` (see the bot logs)``.
- Answers and reviews go ahead without retrieved context. The failure is written
  to the bot log.

This was checked by running the pipeline in an environment that has only
`requirements.txt` installed.

The dependencies stay out because they are heavy. `sentence-transformers` alone
declares 32 requirements, PyTorch and Transformers among them. It is also what
downloads and runs the default embedding model.

## Turning it on

1. Install the dependencies where the bot runs. For the container, build an
   image that also runs `pip install -r requirements-rag.txt`.
2. Set `RAG_ENABLED=true`.
3. Comment `@bot /index` on an issue or pull request of the repository. The
   command starts with the configured `BOT_COMMAND_PREFIX`.
4. Ask the bot something with `@bot`.

With the default settings, the first embedding call downloads the model
`all-MiniLM-L6-v2`. Set `RAG_EMBED_URL` to use an OpenAI-compatible embeddings
endpoint instead. It reuses `LLM_API_KEY`.

## Settings

| Variable | Default | Read by |
| --- | --- | --- |
| `RAG_ENABLED` | `false` | The handlers, to decide whether to retrieve and whether `/index` runs |
| `RAG_STORE_PATH` | `/data/chromadb` | The vector store, for where the index lives |
| `RAG_EMBED_MODEL` | `all-MiniLM-L6-v2` | The embedder, as the model name |
| `RAG_EMBED_URL` | empty | The embedder. Empty means a local model, anything else an API endpoint |
| `RAG_CHUNK_SIZE` | `1500` | The chunker, as the largest chunk in tokens. A token is counted as four characters |
| `RAG_CHUNK_OVERLAP` | `200` | The chunker, as the overlap between neighbouring chunks, in tokens |
| `RAG_TOP_K` | `10` | The handlers, as how many chunks a request retrieves |
| `RAG_MAX_CONTEXT_TOKENS` | `4000` | Nothing. Settings accepts it and no code path reads it |

`/data/chromadb` is the `forge-data` volume in `docker-compose.yml`, so an index
survives a restart.

## Where the design differs from `docs/tdd.md`

`docs/tdd.md` describes the original design. Three statements in it do not match
the code:

- It says indexing is "triggered on first interaction with a repository". No
  handler does that. Only `/index` indexes.
- It says the ingester "clones the repository (shallow clone, `--depth=1`)".
  The ingester reads through the Forge API instead.
- It lists `RAG_MAX_CONTEXT_TOKENS` as the "Max total tokens from RAG context".
  Nothing reads that setting, and retrieved context is not truncated.
