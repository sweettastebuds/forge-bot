# Bounded agent-framework comparison for forge-bot

**Date:** 2026-12-25  
**Scope:** Pydantic AI, LangGraph, CrewAI, Microsoft Agent Framework, and archived AutoGen  
**Method:** Official documentation, package-registry metadata, repository metadata, and inspection of the current forge-bot runtime  
**Evidence limit:** Documentation, package metadata, local code inspection, and a passing scratch Python 3.12 capability prototype. Live model calls, Gitea integration, container execution, and performance benchmarks remain unverified

## Recommendation

**Keep Pydantic AI for the next verified increment.** The current LLM facade already uses a Pydantic AI Agent runtime, and the existing skills, MCP, and installed-package plugin registries use Pydantic AI capabilities. This minimizes migration risk while the full rewrite, real-repository live run, and remaining review work continue.

**Microsoft Agent Framework is the strongest full-rewrite alternative.** It is actively maintained and its Python documentation describes file-based skills with script execution, MCP stdio and HTTP tools, RAG context providers, experimental vector-store contracts, and beta Docker shell execution with isolation defaults. Switching would require a substantial extension-layer rewrite, and several of those APIs are experimental or beta. Evaluate it with a prototype before choosing a switch.

This is a migration-fit recommendation, not a claim that other frameworks lack MCP, Docker, or RAG integrations.

## Candidate comparison

| Candidate | Current status and evidence | Fit for forge-bot | Material caveats |
| --- | --- | --- | --- |
| Pydantic AI 2.84.0 | Current PyPI release; current forge-bot runtime | Lowest migration risk; native async/Pydantic model integration and capability-based skills, MCP, and executable plugins | Custom RAG and DinD orchestration remain application integrations; real-repository live run is still pending |
| Microsoft Agent Framework 1.29.0 | Active repository (`archived=false`, updated 2026-12-24); current PyPI release | Strong candidate for a full rewrite because it documents skills with executable scripts, MCP, RAG providers, and containerized shell tools | Python vector-store APIs are experimental; Chroma is listed through Semantic Kernel rather than a native connector; `DockerShellTool` is beta. Scratch tests passed for agent execution, skill/script execution, local MCP stdio, and Docker argv construction; live model, Gitea, and container execution remain untested |
| LangGraph 1.3.6 | Current PyPI release | Stateful graph orchestration; Chroma is available through the official `langchain-chroma` integration | Lower-level runtime; no equivalent executable-plugin model was established in this bounded review; webhook handling remains application-owned |
| CrewAI 1.15.54 | Current PyPI release; PyPI metadata includes MCP and Chroma extras | MCP and retrieval integrations are available | Documented skills are instruction-oriented; executable entry-point plugin parity and sandbox controls were not established |
| AutoGen AgentChat 0.7.5 | Repository is archived; official docs explicitly advise against production use | Do not select for a new production rewrite | MCP and experimental Docker extensions do not change the maintenance-status disqualifier |

## Requirement notes

- **Async and FastAPI:** The current Pydantic AI path is asynchronous. No framework was benchmarked against the Gitea five-second webhook deadline; HMAC verification and FastAPI routing remain application-owned in the current design.
- **Structured outputs and tools:** Pydantic AI provides first-class Pydantic integration. The other candidates were reviewed at overview level; this document does not claim equivalent typed-output or tool-schema behavior without further verification.
- **MCP:** Pydantic AI and Microsoft Agent Framework document native MCP tool support. The LangGraph overview did not establish a native MCP capability in this review; any MCP support requires a separate integration assessment. CrewAI package metadata includes an MCP extra. No claim is made about equivalent lifecycle or allow-list semantics without testing.
- **Skills and executable plugins:** Pydantic AI capabilities and Microsoft Agent Framework skill/script providers are relevant to the existing extension goal. CrewAI's documented skills are instruction-oriented. LangGraph's executable-plugin parity was not established in this bounded review.
- **RAG:** No candidate was shown to provide forge-bot's complete existing RAG behavior as a drop-in replacement. LangChain has an official Chroma integration; Agent Framework has experimental native Python vector-store contracts and a Semantic Kernel Chroma implementation. The existing ChromaDB pipeline can remain an application integration.
- **Sandbox:** Agent Framework documents beta `DockerShellTool` defaults including disabled networking, non-root execution, read-only root filesystem, dropped capabilities, 512 MiB memory, and 256 process limits. The current custom DinD orchestrator still needs evaluation against any chosen runtime; no candidate was prototyped for equivalence.
- **Webhook boundary:** HMAC verification, event routing, and the FastAPI service remain application responsibilities rather than a framework feature proven by this review.

## Bounded-set limitations

The comparison intentionally covers the candidates above. OpenAI Swarm and other lightweight or emerging frameworks were not evaluated. No candidate was benchmarked for latency, concurrency, or production readiness. A real-repository live run remains required before the project can be called complete.

## Sources

- Pydantic AI: https://pydantic.dev/docs/ai/overview/ and https://pypi.org/pypi/pydantic-ai-slim/json
- LangGraph: https://docs.langchain.com/oss/python/langgraph/overview and https://pypi.org/pypi/langgraph/json
- CrewAI: https://docs.crewai.com/ and https://pypi.org/pypi/crewai/json
- Microsoft Agent Framework: https://learn.microsoft.com/en-us/agent-framework/ and https://pypi.org/pypi/agent-framework/json
- Agent Framework skills: https://learn.microsoft.com/en-us/agent-framework/agents/skills?pivots=programming-language-python
- Agent Framework MCP: https://learn.microsoft.com/en-us/agent-framework/agents/tools/local-mcp-tools?pivots=programming-language-python
- Agent Framework shell tools: https://learn.microsoft.com/en-us/agent-framework/integrations/by-component/tools/shell-tools?pivots=programming-language-python
- Agent Framework vector stores: https://learn.microsoft.com/en-us/agent-framework/integrations/by-component/vector-stores/?pivots=programming-language-python
- LangChain Chroma integration: https://docs.langchain.com/oss/python/integrations/vectorstores/chroma
- AutoGen status: https://microsoft.github.io/autogen/stable/ and https://api.github.com/repos/microsoft/autogen
- Agent Framework repository status: https://api.github.com/repos/microsoft/agent-framework

## Final framework decision

On 2026-12-25 the user decided to **keep Pydantic AI for this increment** and implement the four README behaviours in the existing service layer. The Microsoft Agent Framework prototype remains isolated in scratch; no production migration has been performed. A future full rewrite remains contingent on live-model, Gitea, and sandbox validation.
