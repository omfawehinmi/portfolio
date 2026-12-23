import fs from 'node:fs'
import path from 'node:path'

function readJson(filePath) {
  return JSON.parse(fs.readFileSync(filePath, 'utf8'))
}

function safeJoin(root, rel) {
  const resolved = path.resolve(root, rel)
  const base = path.resolve(root)
  if (!resolved.startsWith(base)) {
    const err = new Error('Eval path is outside the configured directory')
    err.status = 400
    throw err
  }
  return resolved
}

function discoverRuns(directory) {
  if (!directory || !fs.existsSync(directory)) return []
  const entries = fs.readdirSync(directory, { withFileTypes: true })
  const runs = []
  for (const entry of entries) {
    const full = path.join(directory, entry.name)
    if (entry.isFile() && /^eval_report.*\.json$/i.test(entry.name)) {
      runs.push({
        run_id: entry.name === 'eval_report.json' ? 'slice-1c-v1' : entry.name.replace(/\.json$/i, ''),
        path: entry.name,
        pinned_baseline: entry.name === 'eval_report.json',
      })
    }
    if (entry.isDirectory()) {
      const nested = path.join(full, 'eval_report.json')
      if (fs.existsSync(nested)) {
        runs.push({
          run_id: entry.name,
          path: path.join(entry.name, 'eval_report.json'),
          pinned_baseline: false,
        })
      }
    }
  }
  return runs
}

function decorateReport(report, meta) {
  return {
    run_id: meta.run_id || report.run_id || report.slice || 'unknown',
    run_date: meta.run_date || (report.created_at || '').slice(0, 10) || report.run_date || '',
    model_label: meta.model_label || report.model_label || report.base_model || '',
    slice: report.slice || meta.slice || '',
    pinned_baseline: Boolean(meta.pinned_baseline || report.pinned_baseline),
    report,
  }
}

export function loadEvalCatalog({ directory, manifestPath, fixturesDir, allowRuntime }) {
  const exampleManifest = readJson(path.join(fixturesDir, 'eval-manifest.example.json'))
  const exampleReport = readJson(path.join(fixturesDir, 'eval-report.example.json'))

  if (!allowRuntime) {
    return {
      source: 'synthetic',
      baseline_run_id: exampleManifest.baseline_run_id,
      runs: [decorateReport(exampleReport, exampleManifest.runs[0])],
    }
  }

  let manifest = null
  if (manifestPath && fs.existsSync(manifestPath)) {
    manifest = readJson(manifestPath)
  }

  const dir = (manifest && manifest.directory) || directory
  const discovered = discoverRuns(dir)
  const listed = manifest?.runs?.length ? manifest.runs : discovered
  const runs = []
  for (const item of listed) {
    const filePath = item.path?.startsWith('synthetic:')
      ? path.join(fixturesDir, 'eval-report.example.json')
      : safeJoin(dir, item.path)
    if (!fs.existsSync(filePath)) continue
    const report = readJson(filePath)
    runs.push(decorateReport(report, item))
  }

  if (!runs.length) {
    return {
      source: 'synthetic',
      baseline_run_id: exampleManifest.baseline_run_id,
      runs: [decorateReport(exampleReport, exampleManifest.runs[0])],
      notice: 'No runtime eval reports were found. Showing the synthetic example card.',
    }
  }

  const baselineId =
    manifest?.baseline_run_id ||
    runs.find((run) => run.pinned_baseline)?.run_id ||
    'slice-1c-v1'
  return {
    source: 'runtime',
    baseline_run_id: baselineId,
    runs,
  }
}

export function compareRuns(catalog, selectedId) {
  const baseline = catalog.runs.find((run) => run.run_id === catalog.baseline_run_id) || catalog.runs[0]
  const latest =
    catalog.runs.find((run) => run.run_id === selectedId) ||
    catalog.runs.filter((run) => run.run_id !== baseline.run_id).at(-1) ||
    baseline
  return { baseline, latest, same: baseline.run_id === latest.run_id }
}

export function sanitizeReportForClient(run, mode) {
  const clone = structuredClone(run)
  if (mode !== 'internal' && clone.report) {
    clone.report.adapter_path = 'redacted-local-path'
    clone.report.dataset_dir = undefined
  }
  return clone
}
