# kg-api contract

Local read-only API for the Knowledge Graph explorer. Bind address is `127.0.0.1:8787`. The UI may target these endpoints and JSON shapes. This document does not prescribe layout.

All responses are JSON. Errors use:

```json
{ "error": "message", "failClosed": false }
```

`failClosed` is `true` when a cloud provider is unavailable.

## Auth and keys

- AWS profile: `kg-explorer` only
- SSM reads: `GetParameter` with decryption, exact names `/myorglab/llm/xai_api_key`, `/myorglab/llm/openai_api_key`, `/myorglab/llm/azure_openai_api_key`, and `/myorglab/llm/azure_openai_endpoint`
- Azure OpenAI also needs `AZURE_OPENAI_DEPLOYMENT` and `AZURE_OPENAI_MODEL` (Option A default `gpt-4.1-mini`)
- `ParameterNotFound` and `AccessDenied` map to provider message `not configured`
- Azure OpenAI never falls back to Grok, OpenAI, or Qwen
- Results cached about 5 minutes
- Values never appear in responses or logs

## Caps

| Cap | Default |
|---|---|
| Output tokens | 1024 |
| Input tokens | 3000 |
| Tokens / minute | 20000 |
| Prompt characters | 4000 |
| Request timeout | 90000 ms on the PC, 25000 ms in the Azure container |
| APIM Consumption request cap | 30000 ms |
| Per-IP requests / minute | 30 |
| Global requests / minute | 120 |

## GET /health

```json
{ "ok": true, "bind": "127.0.0.1", "neo4j": true, "mode": "internal" }
```

## GET /allowlist

```json
{
  "labels": ["OntologyNode"],
  "predicates": ["has_video"],
  "source_databases": ["MOONSHOTS"]
}
```

## GET /providers

```json
{
  "defaultProvider": "qwen",
  "providers": {
    "grok": {
      "id": "grok",
      "label": "Grok (xAI API)",
      "showcaseOnly": true,
      "available": false,
      "configured": false,
      "message": "not configured",
      "parameterName": "/myorglab/llm/xai_api_key"
    },
    "openai": {
      "id": "openai",
      "label": "OpenAI API",
      "showcaseOnly": true,
      "available": false,
      "configured": false,
      "message": "not configured",
      "parameterName": "/myorglab/llm/openai_api_key"
    },
    "qwen": {
      "id": "qwen",
      "label": "Local Qwen",
      "showcaseOnly": false,
      "available": true,
      "configured": true,
      "message": "Uses the local Ollama qwen2.5:7b-instruct model."
    }
  }
}
```

`defaultProvider` is `grok` only when Grok is configured; otherwise `qwen`.

## GET /graph/search

Query: `q`, `label`, `predicate`, `sourceDb`, `mode` (`public` or `internal`), `demo` (`1` or `0`).

On the PC explorer, internal mode is accepted only from loopback. Public mode returns synthetic demo rows while no live node is export-eligible. The Azure showcase path is separate: it uses real household and platform rows, drops HOUSEHOLD_HEALTH, and requires Entra.

```json
{
  "nodes": [
    {
      "node_id": "syn-studio-1",
      "label": "ExampleStudio",
      "display_name": "Northwind Studio",
      "source_database": "SYNTHETIC_DEMO",
      "visibility_tier": "PUBLIC_CANDIDATE",
      "public_export_eligible": true,
      "sensitivity_class": "PUBLIC_META"
    }
  ],
  "edges": [
    {
      "edge_id": "syn-e1",
      "rel_type": "example_hosts",
      "start_node_id": "syn-studio-1",
      "end_node_id": "syn-show-1",
      "source_database": "SYNTHETIC_DEMO",
      "public_export_eligible": true
    }
  ],
  "demo": true,
  "notice": "Synthetic example graph. Live public export currently has no eligible nodes."
}
```

Public responses include only `public_export_eligible = true` nodes and edges.

## GET /graph/expand

Query: `nodeId`, `hops` (1 to 3), `predicate`, `mode`, `demo`.

Same graph shape as search.

## POST /cypher/validate

```json
{ "query": "MATCH (n:OntologyNode) RETURN n LIMIT $limit" }
```

Success: `{ "ok": true }`

Rejected writes (`CREATE`, `MERGE`, `DELETE`, `SET`, and similar) or unknown labels/predicates return 400.

## GET /eval

Query: `mode`, `run`.

```json
{
  "source": "synthetic",
  "notice": null,
  "baseline_run_id": "slice-1c-v1",
  "runs": [
    {
      "run_id": "slice-1c-v1",
      "run_date": "2026-12-23",
      "model_label": "Qwen2.5 7B Instruct, base vs LoRA",
      "slice": "1C",
      "pinned_baseline": true
    }
  ],
  "baseline": { "run_id": "slice-1c-v1", "report": {} },
  "latest": { "run_id": "slice-1c-v1", "report": {} },
  "same": true
}
```

Runtime reports load from `KG_EVAL_DIR` or `KG_EVAL_MANIFEST` only in internal mode. Public mode returns the synthetic example card. Schema: `kg-api/fixtures/eval-report.schema.json`.

## POST /graphrag

```json
{
  "question": "Which shows does Northwind Studio host, and what topics are they tagged with?",
  "provider": "qwen",
  "mode": "public",
  "demo": true,
  "maxTokens": 1024
}
```

```json
{
  "question": "…",
  "provider": "qwen",
  "mode": "public",
  "total_ms": 0,
  "steps": [
    { "step": "retrieved_subgraph", "ms": 0, "nodes": [], "edges": [] },
    { "step": "generated_cypher", "ms": 0, "cypher": "MATCH …", "params": {}, "kind": "templated" },
    { "step": "result_rows", "ms": 0, "rows": [] },
    { "step": "llm_answer", "ms": 0, "provider": "qwen", "answer": "", "error": null, "model": "qwen2.5:7b-instruct", "maxTokens": 1024 }
  ]
}
```

Selecting `grok`, `openai`, or `azure` while that provider is `not configured` returns 503 with `failClosed: true`.

If a GraphRAG call may exceed the APIM Consumption 30 s cap, use `POST /graphrag/jobs` or `POST /graphrag/stream`.

## Graph backend

PC default: local Neo4j. Azure container default: `pc-kg-api`, which reads real household and platform rows through the on-demand Access path. HOUSEHOLD_HEALTH stays synthetic and is dropped from the Azure showcase path. The Azure path returns `{ "error": "graph backend offline", "failClosed": true }` when that path is down. It does not fall back to the synthetic fixture graph. Entra JWT is required on the Azure container.

See `docs/courtland-kg-api-azure-interface.md`.
