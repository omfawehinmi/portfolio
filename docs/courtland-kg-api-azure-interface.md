# Courtland interface: on-demand PC kg-api path for the Azure showcase

Held tunnel PR stays behind `kg_api_azure_enabled=false`. This note does not create a tunnel, Access app, DNS record, or service token.

Michael decided on 24 Dec 2026 at 12:50 AM ET that this path serves real household and platform data. HOUSEHOLD_HEALTH is the only synthetic dataset exception, and it is unrelated to Azure GraphRAG showcase data.

## Origin

- Bind: `127.0.0.1`
- Port: `8787`
- Origin: `http://127.0.0.1:8787`
- Health: `GET /health`
- `/healthz` is not a kg-api path
- Do not point the tunnel at `0.0.0.0:8787`. Another Node process also listens there

## Data and guards

- Real household and platform graph rows from the PC kg-api
- Read-only. Cypher validate does not run writes
- No secrets in the tunnel config, git, or logs
- Entra on the Azure caller. Cloudflare Access service token on this origin
- Nothing public. No unauthenticated route
- HOUSEHOLD_HEALTH stays synthetic and is excluded from this showcase path

## Access allow list

Live showcase paths:

- `GET /health`
- `GET /providers`
- `GET /allowlist`
- `GET /graph/search`
- `GET /graph/expand`
- `POST /graphrag`
- `POST /cypher/validate`
- `OPTIONS` for those paths

Azure Option A later adds `GET /search`, `GET /search/index`, `POST /graphrag/jobs`, `GET /graphrag/jobs/{id}`, and `POST /graphrag/stream`. Do not allow those until that build is the process on port 8787.

Leave `GET /glossary` and `GET /eval` off unless Michael asks for them.

## Caps and timeouts

- GraphRAG body cap: 4500 bytes
- Cypher validate body cap: 4000 bytes
- Rate: 30 requests / IP / minute, 120 global / minute
- PC GraphRAG timeout: 90 s
- Azure caller timeout to this path: 8 s, then `graph backend offline`
- APIM Consumption 30 s applies only to Azure kg-api REST, not to this PC origin

## Auth and session

Service token only. Client id and secret come from Azure Key Vault or Container App secrets at deploy time. Path stays off until a test session starts it.
