export function clampMaxTokens(requested, configuredCap) {
  const cap = Number.isFinite(configuredCap) && configuredCap > 0 ? configuredCap : 1024
  const value = Number(requested)
  if (!Number.isFinite(value) || value <= 0) return cap
  return Math.min(Math.floor(value), cap)
}

export function estimateTokens(text) {
  return Math.ceil(String(text || '').length / 4)
}

export function assertPromptSize(text, cap) {
  const limit = Number.isFinite(cap) && cap > 0 ? cap : 4000
  const size = String(text || '').length
  if (size > limit) {
    const err = new Error(`Prompt exceeds the ${limit} character cap`)
    err.status = 413
    throw err
  }
  return size
}

export function assertInputTokens(text, cap) {
  const limit = Number.isFinite(cap) && cap > 0 ? cap : 3000
  const tokens = estimateTokens(text)
  if (tokens > limit) {
    const err = new Error(`Prompt exceeds the ${limit} input token cap`)
    err.status = 413
    throw err
  }
  return tokens
}

export function createRateLimiter({ perIp, globalLimit, windowMs = 60_000 }) {
  const ipHits = new Map()
  let globalHits = []

  function prune(list, now) {
    return list.filter((ts) => now - ts < windowMs)
  }

  return {
    check(ip) {
      const now = Date.now()
      globalHits = prune(globalHits, now)
      const key = ip || 'unknown'
      const current = prune(ipHits.get(key) || [], now)
      if (current.length >= perIp) {
        const err = new Error('Per-IP rate limit exceeded')
        err.status = 429
        throw err
      }
      if (globalHits.length >= globalLimit) {
        const err = new Error('Global rate limit exceeded')
        err.status = 429
        throw err
      }
      current.push(now)
      globalHits.push(now)
      ipHits.set(key, current)
    },
  }
}

export function createTokenLimiter({ tokensPerMinute, windowMs = 60_000 }) {
  const cap = Number.isFinite(tokensPerMinute) && tokensPerMinute > 0 ? tokensPerMinute : 20000
  let hits = []

  function prune(now) {
    hits = hits.filter((entry) => now - entry.at < windowMs)
  }

  return {
    check(tokens) {
      const now = Date.now()
      prune(now)
      const used = hits.reduce((sum, entry) => sum + entry.tokens, 0)
      const need = Math.max(0, Number(tokens) || 0)
      if (used + need > cap) {
        const err = new Error('Per-minute token limit exceeded')
        err.status = 429
        throw err
      }
      hits.push({ at: now, tokens: need })
      return { used: used + need, cap }
    },
  }
}

export function withTimeout(promise, ms, label = 'request') {
  let timer
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => {
      const err = new Error(`${label} timed out after ${ms} ms`)
      err.status = 504
      reject(err)
    }, ms)
  })
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer))
}
