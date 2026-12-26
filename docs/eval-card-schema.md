# Eval card schema and how to add a run

Slice 1D reads versioned eval reports at runtime. The committed files are JSON Schemas and synthetic examples only.

## Versioned card

`kg-api/fixtures/eval-card.schema.json` accepts two shapes:

- Slice 1C v1, the current baseline report with `metrics.base` and `metrics.lora`. The adapter maps that report onto Base Qwen and LoRA Qwen for the Cypher task. Metrics the v1 report does not contain stay empty.
- `1d-eval-card-v2`, the parked multi-task shape. Tasks are triple extraction (`precision`, `recall`, `f1`, `ontology_validity`) and natural language to Cypher (`execution_accuracy`, `syntax_valid`, `latency_ms`, `tokens_per_sec`). Models are Base Qwen, Base Kimi, LoRA Qwen, and optional LoRA Kimi. Each v2 run carries `gold_set_version` and 5 to 10 example wins and failures.

The explorer renders N models by M tasks from the adapted card and opens the examples in a drawer. `eval-card.example-v2.json` is a synthetic layout fixture, not a measured Slice 1C.1 result.

## Schema

`kg-api/fixtures/eval-report.schema.json` requires:

- `slice`, `handoff`, `base_model`, `metrics`
- `metrics.base` and `metrics.lora` with `n`, `valid_cypher`, `allowlist_ok`, `exact_match`, `structural_match`
- optional `latency_ms_mean`, `latency_ms_p50`
- `metrics.delta_lora_minus_base`

Optional run metadata: `run_id`, `run_date`, `model_label`, `pinned_baseline`.

The pinned baseline is Slice 1C v1. The synthetic example keeps the honest Slice 1C scores: valid Cypher 0% for both, allowlist compliance 14.3% vs 42.9%, latency 7.66 s vs 3.04 s.

## Runtime directory

Default directory: `G:\ontology-lora\eval\`

The current `eval_report.json` is treated as run id `slice-1c-v1` and the pinned baseline.

The server also discovers:

- `eval_report*.json` in that directory
- `*/eval_report.json` in child folders

## Manifest

Set `KG_EVAL_MANIFEST` to a JSON file:

```json
{
  "baseline_run_id": "slice-1c-v1",
  "directory": "G:\\ontology-lora\\eval",
  "runs": [
    {
      "run_id": "slice-1c-v1",
      "run_date": "2026-12-23",
      "model_label": "Qwen2.5 7B Instruct, base vs LoRA",
      "slice": "1C",
      "path": "eval_report.json",
      "pinned_baseline": true
    }
  ]
}
```

## Add a later run

1. Write a new report that matches the schema, for example `G:\ontology-lora\eval\slice-1c1\eval_report.json`.
2. Add a manifest row with `run_id`, `run_date`, `model_label`, and `path`.
3. Leave `baseline_run_id` as `slice-1c-v1`.
4. Reload the explorer. The eval panel compares the pinned baseline with the selected or latest run.

Do not copy runtime reports into this public repository.

## Slice 1C.1 E7 dashboard

The Eval rail also reads `kg-api/fixtures/eval-dashboard.example.json`. That fixture is a synthetic layout for the leaderboard, trend, diff, drill-down, relation confusion, and robustness panels. Live cards stay on the PC. Public export stays pending Michael's review.
