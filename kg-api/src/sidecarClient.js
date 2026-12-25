import { withTimeout } from './caps.js'

function sidecarError(message, status = 503) {
  const err = new Error(message)
  err.status = status
  err.failClosed = true
  return err
}

async function postJson(url, body, timeoutMs) {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  try {
    const response = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: controller.signal,
    })
    const json = await response.json().catch(() => ({}))
    if (!response.ok) {
      throw sidecarError(json.error || `sidecar HTTP ${response.status}`)
    }
    return json
  } catch (err) {
    if (err.failClosed) throw err
    throw sidecarError(err.name === 'AbortError' ? 'sidecar timed out' : 'sidecar unreachable')
  } finally {
    clearTimeout(timer)
  }
}

export async function probeSidecar(config) {
  if (!config.sidecarUrl) return { online: false, model: config.embedModel || null }
  try {
    const response = await withTimeout(fetch(`${config.sidecarUrl.replace(/\/$/, '')}/health`), 2000, 'sidecar')
    if (!response.ok) return { online: false }
    return await response.json()
  } catch {
    return { online: false }
  }
}

export async function embedTexts(config, texts) {
  if (!config.sidecarUrl) throw sidecarError('embedding sidecar is not configured')
  const json = await postJson(
    `${config.sidecarUrl.replace(/\/$/, '')}/embed`,
    { texts, model: config.embedModel },
    config.sidecarTimeoutMs,
  )
  if (json.model && config.embedModel && json.model !== config.embedModel) {
    throw sidecarError('sidecar embedding model does not match ingest model')
  }
  return json
}

export async function rerankPassages(config, query, passages) {
  if (!config.sidecarUrl) throw sidecarError('re-ranker sidecar is not configured')
  return postJson(
    `${config.sidecarUrl.replace(/\/$/, '')}/rerank`,
    { query, passages, model: config.rerankModel },
    config.sidecarTimeoutMs,
  )
}
