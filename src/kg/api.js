const API_BASE = import.meta.env.VITE_KG_API_BASE || '/local-kg-api'

async function request(path, options) {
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
  const query = new URLSearchParams(params)
  return request(`/graph/search?${query}`)
}

export function expandGraph(params) {
  const query = new URLSearchParams(params)
  return request(`/graph/expand?${query}`)
}

export function loadProviders() {
  return request('/providers')
}

export function loadEval(params) {
  const query = new URLSearchParams(params)
  return request(`/eval?${query}`)
}

export function runGraphRag(body) {
  return request('/graphrag', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
}

export { API_BASE }
