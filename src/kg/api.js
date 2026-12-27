const API_BASE = import.meta.env.VITE_KG_API_BASE || '/local-kg-api'

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options)
  const data = await response.json().catch(() => ({}))
  if (!response.ok) {
    const err = new Error(data.error || `Request failed (${response.status})`)
    err.status = response.status
    err.failClosed = data.failClosed
    throw err
  }
  return data
}

export async function probeApi() {
  try {
    return await request('/health')
  } catch {
    return null
  }
}

export function searchGraph(params) {
  return request(`/graph/search?${new URLSearchParams(params)}`)
}

export function expandGraph(params) {
  return request(`/graph/expand?${new URLSearchParams(params)}`)
}

export function loadProviders() {
  return request('/providers')
}

export function loadEval(params) {
  const query = { ...params }
  if (typeof window !== 'undefined' && new URLSearchParams(window.location.search).get('layout') === 'multi') {
    query.layout = 'multi'
  }
  return request(`/eval?${new URLSearchParams(query)}`)
}

export function loadGlossary(params = {}) {
  return request(`/glossary?${new URLSearchParams(params)}`)
}

export function runGraphRag(body, signal) {
  return request('/graphrag', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
}

export { API_BASE }
