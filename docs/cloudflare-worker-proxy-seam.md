# Future Cloudflare Worker proxy (design only)

This slice does not deploy a Worker.

A later public explorer could sit behind a Worker that:

1. Serves only nodes and edges with `public_export_eligible = true`.
2. Forwards read-only GraphRAG requests to a private origin, never to the browser with keys.
3. Keeps LLM keys in Worker secrets, not in the client bundle.
4. Applies the same Cypher write guard, allowlist, token cap, prompt cap, and rate limits as `kg-api`.
5. Sends `X-Robots-Tag: noindex` until Michael approves a public launch.

Until that review, fawehinmi.io continues to ship the current portfolio only. The explorer stays a local page behind `VITE_ENABLE_KG_EXPLORER`.
