# Azure Option A local build

Held for Michael. Nothing in this change deploys to Azure.

Michael decided on 24 Dec 2026 at 12:50 AM ET that the Azure showcase uses real household and platform data. HOUSEHOLD_HEALTH is the only dataset that stays synthetic, and it is not Azure GraphRAG showcase data.

## What this branch adds

- Azure OpenAI on the kg-api model switch, fail closed until `/myorglab/llm/azure_openai_*` exists
- App token caps because APIM Consumption has no `llm-token-limit`
- Async and streaming GraphRAG fallbacks for the 30 s Consumption cap
- Azure AI Search Free index sizing. Real graph size must be checked before any apply
- On-demand PC graph path. Neo4j stays in Docker on DESKTOP-P08972I
- Container image for kg-api GraphRAG

## Graph backend

Michael decided Neo4j stays local. The Azure Container App uses `KG_GRAPH_BACKEND=pc-kg-api` and reads real household and platform rows through the on-demand Courtland tunnel. Courtland creates the tunnel and Access app. This repo only ships start/stop scripts.

Guards on that path:

- Read-only Cypher and request caps
- No secrets in git, images, or logs
- Entra JWT on the Azure kg-api, Cloudflare Access service token on the PC origin
- Nothing public. The showcase is not an unauthenticated site
- HOUSEHOLD_HEALTH rows are dropped if they appear

If the tunnel or kg-api is down, the Azure app returns `graph backend offline`. It does not fall back to the synthetic fixture graph.

The public portfolio explorer can still show the synthetic demo. That public site is not the Azure showcase path.

## Local Docker

```
cd kg-api
docker build -t kg-api-azure:local .
docker run --rm -p 18787:8787 kg-api-azure:local
```

The image defaults to the PC graph path, Entra JWT, and internal graph mode. Local unit tests can still set `KG_GRAPH_BACKEND=synthetic` for fixture coverage.

## Local results on DESKTOP-P08972I

- Unit tests after the real-data change: 34 passed
- Image `kg-api-azure:local`: 148 MB
- Fixture search index used only as a Free tier size check: 1224 bytes, under the 50 MB cap
- Azure OpenAI with no key: 503 `not configured`, `failClosed: true`
- GraphRAG with local Qwen through the earlier synthetic container: 9971 ms, under the APIM Consumption 30 s cap ([gateway limits](https://learn.microsoft.com/en-us/azure/api-management/api-management-gateways-overview))
- Async fallback `/graphrag/jobs` completed
- Emulated cold start (`docker stop` / `docker start` to `/health`): 1128 ms
- PC path down: 503 `graph backend offline`

Azure Container Apps cold start has no published SLA. Microsoft documents image pull, resource provisioning, and process start as the cold-start work ([cold start](https://learn.microsoft.com/en-us/azure/container-apps/cold-start)). Treat the local number as a lower bound. Expect Azure to add registry pull time on top of it.
