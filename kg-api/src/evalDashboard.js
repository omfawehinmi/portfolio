import fs from 'node:fs'
import path from 'node:path'

export function loadEvalDashboard({ fixturesDir, allowRuntime = false, runtimePath = '' }) {
  const fixturePath = path.join(fixturesDir, 'eval-dashboard.example.json')
  const fixture = JSON.parse(fs.readFileSync(fixturePath, 'utf8'))
  if (!allowRuntime || !runtimePath || !fs.existsSync(runtimePath)) {
    return { source: 'synthetic', dashboard: fixture }
  }
  const runtime = JSON.parse(fs.readFileSync(runtimePath, 'utf8'))
  return { source: 'runtime', dashboard: runtime }
}

export function validateDashboard(dashboard = {}) {
  const errors = []
  if (dashboard.schema_version !== '1c1-eval-dashboard-v1') errors.push('schema_version')
  for (const key of ['leaderboard', 'trends', 'examples', 'relation_confusion', 'robustness']) {
    if (!Array.isArray(dashboard[key]) || dashboard[key].length === 0) errors.push(key)
  }
  if (!dashboard.diff || !Array.isArray(dashboard.diff.fields)) errors.push('diff')
  return errors
}
