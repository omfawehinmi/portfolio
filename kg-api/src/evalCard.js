const MODEL_ORDER = ['base_qwen', 'base_kimi', 'lora_qwen', 'lora_kimi']

const TASKS_V2 = [
  {
    id: 'triple_extraction',
    label: 'Entity and relation triple extraction',
    metrics: ['precision', 'recall', 'f1', 'ontology_validity'],
  },
  {
    id: 'nl_to_cypher',
    label: 'Natural language to Cypher',
    metrics: ['execution_accuracy', 'syntax_valid', 'latency_ms', 'tokens_per_sec'],
  },
]

function cypherScores(block = {}) {
  return {
    execution_accuracy: block.exact_match ?? null,
    syntax_valid: block.valid_cypher ?? null,
    allowlist_ok: block.allowlist_ok ?? null,
    exact_match: block.exact_match ?? null,
    latency_ms: block.latency_ms_mean ?? null,
    tokens_per_sec: block.tokens_per_sec ?? null,
  }
}

export function isMultiTaskCard(report) {
  return report?.schema_version === '1d-eval-card-v2' && Array.isArray(report.models) && report.scores
}

export function adaptEvalReport(report = {}) {
  if (isMultiTaskCard(report)) {
    const models = MODEL_ORDER.filter((id) => report.models.some((model) => model.id === id)).map((id) => {
      const found = report.models.find((model) => model.id === id)
      return { id, label: found.label || id, optional: Boolean(found.optional) }
    })
    return {
      schema_version: '1d-eval-card-v2',
      source_schema: '1d-eval-card-v2',
      run_id: report.run_id || 'unknown',
      gold_set_version: report.gold_set_version || '',
      tasks: report.tasks?.length ? report.tasks : TASKS_V2,
      models,
      scores: report.scores || {},
      examples: Array.isArray(report.examples) ? report.examples.slice(0, 10) : [],
    }
  }

  const metrics = report.metrics || {}
  return {
    schema_version: '1d-eval-card-v2',
    source_schema: 'slice-1c-v1',
    run_id: report.run_id || 'slice-1c-v1',
    gold_set_version: report.gold_set_version || 'slice-1c-v1',
    tasks: [
      {
        id: 'nl_to_cypher',
        label: 'Natural language to Cypher',
        metrics: ['syntax_valid', 'allowlist_ok', 'exact_match', 'latency_ms'],
      },
    ],
    models: [
      { id: 'base_qwen', label: 'Base Qwen', optional: false },
      { id: 'lora_qwen', label: 'LoRA Qwen', optional: false },
    ],
    scores: {
      base_qwen: { nl_to_cypher: cypherScores(metrics.base) },
      lora_qwen: { nl_to_cypher: cypherScores(metrics.lora) },
    },
    examples: [],
  }
}

export function validateMultiTaskCard(report) {
  const errors = []
  if (report?.schema_version !== '1d-eval-card-v2') errors.push('schema_version')
  if (!report?.gold_set_version) errors.push('gold_set_version')
  if (!Array.isArray(report?.tasks) || report.tasks.length < 1) errors.push('tasks')
  if (!Array.isArray(report?.models) || report.models.length < 1) errors.push('models')
  if (!report?.scores || typeof report.scores !== 'object') errors.push('scores')
  const examples = report?.examples
  if (!Array.isArray(examples) || examples.length < 5 || examples.length > 10) errors.push('examples')
  const taskIds = new Set((report?.tasks || []).map((task) => task.id))
  if (!taskIds.has('triple_extraction') || !taskIds.has('nl_to_cypher')) errors.push('task_ids')
  for (const model of report?.models || []) {
    if (!MODEL_ORDER.includes(model.id)) errors.push(`model:${model.id}`)
    if (model.optional) continue
    for (const task of report.tasks || []) {
      if (!report.scores?.[model.id]?.[task.id]) errors.push(`score:${model.id}:${task.id}`)
    }
  }
  return errors
}
