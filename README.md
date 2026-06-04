# ai-agent-lab

Building an AI agent from zero to production in 10 incremental steps.

| Step | Branch | Feature |
|------|--------|---------|
| 01 | `feature/step01-hello-agent` | Chatbot + `get_time` tool + manual loop |
| 02 | `feature/step02-multi-tool` | `search_web` + `calculator` |
| 03 | `feature/step03-session-memory` | History compression by token count |
| 04 | `feature/step04-rag` | ChromaDB + `search_notes` |
| 05 | `feature/step05-files` | `read_file` / `write_file` with sandbox |
| 06 | `feature/step06-planner` | Agent writes a plan before acting |
| 07 | `feature/step07-evals` | 20-task eval suite, success rate |
| 08 | `feature/step08-observability` | Langfuse tracing |
| 09 | `feature/step09-multi-agent` | Researcher + Writer agents |
| 10 | `feature/step10-deploy` | FastAPI + Docker + SSE streaming |

## Setup

```bash
cp .env.example .env
# fill in ANTHROPIC_API_KEY
pip install -r requirements.txt
python agent.py
```

## Stack

- **LLM**: Claude (Anthropic SDK)
- **Search**: Tavily
- **Vector DB**: ChromaDB
- **Observability**: Langfuse
- **API**: FastAPI
- **Deploy**: Docker
