# Slice 1D: Knowledge Graph and Ontology Explorer

Local, read-only explorer for the ontology graph. The public GitHub Pages build leaves this route off. `VITE_ENABLE_KG_EXPLORER` defaults to unset, the page is absent from nav and any sitemap, and `kg-explorer.html` is marked `noindex`.

## Public data gate

This repository is public. Do not commit real graph rows, node names, transcripts, ledger values, screenshots of live Neo4j, or eval artifacts that contain local paths with private data.

- Committed fixtures are synthetic (`kg-api/fixtures/synthetic-graph.json`, `eval-report.example.json`).
- Public and static mode show only nodes with `public_export_eligible = true`. None of the live rows are eligible today, so the public UI shows the synthetic demo plus a notice.
- Internal mode reads live local Neo4j only from `127.0.0.1` / `localhost`.

## Run locally on this PC

1. Start Docker Neo4j `household_neo4j` if you want internal mode. The password stays in the gitignored household-platform `platform/neo4j/.env`.
2. Copy `kg-api/.env.example` to `kg-api/.env` only if you need a local key override. Never commit `.env`.
3. Install and start the API, bound to loopback:

```powershell
cd kg-api
npm install
npm start
```

4. In another shell, start the explorer page:

```powershell
$env:VITE_ENABLE_KG_EXPLORER = "true"
npm install
npx vite --host 127.0.0.1 --port 5173
```

5. Open `http://127.0.0.1:5173/kg-explorer.html`.

The UI talks to `/local-kg-api`, which Vite proxies to `http://127.0.0.1:8787`.

A production-style local preview can bind only to loopback:

```powershell
$env:VITE_ENABLE_KG_EXPLORER = "true"
npm run build
node scripts/serve-local-preview.mjs
```

That server listens on `127.0.0.1:5180`, accepts `Host: kg-review.fawehinmi.io`, sends `X-Robots-Tag: noindex, nofollow` on every response, and answers `/healthz` with 200. Public builds still omit the explorer unless the flag is set.

## Providers

The switch lists Grok (xAI), OpenAI, and local Qwen. Cloud options are testing/showcase only and show **not configured** until a key exists. Local Qwen (`qwen2.5:7b-instruct` on `G:\models\ollama-models`) is the active default.

Keys are read server-side from SSM Parameter Store SecureString parameters `/myorglab/llm/xai_api_key` and `/myorglab/llm/openai_api_key` in `us-east-2`, or from the gitignored `.env`. `kg-api` uses the dedicated AWS profile `kg-explorer` (`KG_AWS_PROFILE`) for IAM user `kg-explorer-local`. It never falls back to `default`, `super_user`, or the environment credential chain. If the profile is missing or broken, cloud providers stay **not configured**.

## GraphRAG trace

A question runs four steps: retrieved subgraph, templated Cypher, result rows, and the model answer, each with timings. Output tokens default to 1,024. Prompt size, per-IP rate, global rate, and request timeouts are enforced in `kg-api`.

## Eval cards

See `docs/eval-card-schema.md`. Slice 1C.1 E7 adds synthetic leaderboard, trend, diff, drill-down, relation confusion, and robustness panels on the Eval rail.

## Verify

```powershell
npm run lint
npm test
npm run test:kg
npm run build
```

Public build must not emit `kg-explorer.html`. Internal Neo4j checks stay on this PC and must not be screenshotted.

## Rollback

Revert the Slice 1D commit. The live site is unchanged while the build flag stays off. Stop the local API and Vite preview when finished.

## Future public proxy

See `docs/cloudflare-worker-proxy-seam.md`. This slice does not deploy a Worker.
