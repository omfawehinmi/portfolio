# Azure Option A local build

Held for Michael. Nothing in this change deploys to Azure.

## What this branch adds

- Azure OpenAI on the kg-api model switch, fail closed until `/myorglab/llm/azure_openai_*` exists
- App token caps because APIM Consumption has no `llm-token-limit`
- Async and streaming GraphRAG fallbacks for the 30 s Consumption cap
- Synthetic Azure AI Search Free index sizing
- On-demand PC graph path. Neo4j stays in Docker on DESKTOP-P08972I
- Container image for kg-api GraphRAG

## Graph backend

Michael decided Neo4j stays local. The Azure Container App uses the synthetic graph by default. A test session can point `KG_GRAPH_BACKEND=pc-kg-api` at the Courtland Access hostname. Courtland creates the tunnel and Access app. This repo only ships start/stop scripts.

## Local Docker

```
cd kg-api
docker build -t kg-api-azure:local .
docker run --rm -p 18787:8787 kg-api-azure:local
```

The container serves synthetic data only.

## Local results on DESKTOP-P08972I

- Unit tests: 33 passed
- Image `kg-api-azure:local`: 148 MB
- Synthetic search index: 1224 bytes, under the 50 MB Free tier cap
- Azure OpenAI with no key: 503 `not configured`, `failClosed: true`
- GraphRAG with local Qwen through the container: 9971 ms, under the APIM Consumption 30 s cap ([gateway limits](https://learn.microsoft.com/en-us/azure/api-management/api-management-gateways-overview))
- Async fallback `/graphrag/jobs` completed
- Emulated cold start (`docker stop` / `docker start` to `/health`): 1128 ms
- PC path down: 503 `graph backend offline`

Azure Container Apps cold start has no published SLA. Microsoft documents image pull, resource provisioning, and process start as the cold-start work ([cold start](https://learn.microsoft.com/en-us/azure/container-apps/cold-start)). Treat the local number as a lower bound. Expect Azure to add registry pull time on top of it.
