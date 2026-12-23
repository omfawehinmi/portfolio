const METRIC_LABELS = {
  precision: 'Precision',
  recall: 'Recall',
  f1: 'F1',
  ontology_validity: 'Ontology validity',
  execution_accuracy: 'Execution accuracy',
  syntax_valid: 'Syntax valid',
  latency_ms: 'Latency',
  tokens_per_sec: 'Tokens per sec',
  allowlist_ok: 'Allowlist compliance',
  exact_match: 'Exact match',
}

export function metricLabel(id) {
  return METRIC_LABELS[id] || id
}

export function formatMetric(id, value) {
  if (value == null) return 'n/a'
  if (id === 'latency_ms') return `${(Number(value) / 1000).toFixed(2)} s`
  if (id === 'tokens_per_sec') return Number(value).toFixed(1)
  return `${(Number(value) * 100).toFixed(1)}%`
}

export function adaptReport(report = {}) {
  if (report?.schema_version === '1d-eval-card-v2' && report.scores) {
    return {
      schema_version: '1d-eval-card-v2',
      run_id: report.run_id,
      gold_set_version: report.gold_set_version,
      tasks: report.tasks || [],
      models: report.models || [],
      scores: report.scores || {},
      examples: report.examples || [],
    }
  }
  const metrics = report.metrics || {}
  const score = (block = {}) => ({
    syntax_valid: block.valid_cypher ?? null,
    allowlist_ok: block.allowlist_ok ?? null,
    exact_match: block.exact_match ?? null,
    latency_ms: block.latency_ms_mean ?? null,
  })
  return {
    schema_version: '1d-eval-card-v2',
    run_id: report.run_id || 'slice-1c-v1',
    gold_set_version: report.gold_set_version || 'slice-1c-v1',
    tasks: [{ id: 'nl_to_cypher', label: 'Natural language to Cypher', metrics: ['syntax_valid', 'allowlist_ok', 'exact_match', 'latency_ms'] }],
    models: [
      { id: 'base_qwen', label: 'Base Qwen' },
      { id: 'lora_qwen', label: 'LoRA Qwen' },
    ],
    scores: {
      base_qwen: { nl_to_cypher: score(metrics.base) },
      lora_qwen: { nl_to_cypher: score(metrics.lora) },
    },
    examples: [],
  }
}

export function cardFromPayload(payload, which) {
  return payload?.[`${which}_card`] || adaptReport(payload?.[which]?.report || {})
}
