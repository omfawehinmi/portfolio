import { clampMaxTokens, withTimeout } from './caps.js'

export const PROVIDER_IDS = ['grok', 'openai', 'azure', 'qwen']

export function registerProvider(id) {
  if (!PROVIDER_IDS.includes(id)) PROVIDER_IDS.push(id)
}

export function selectProvider(requested, status) {
  const id = String(requested || 'qwen').toLowerCase()
  if (!PROVIDER_IDS.includes(id)) {
    const err = new Error('Unknown LLM provider')
    err.status = 400
    throw err
  }
  const entry = status[id]
  if (!entry || !entry.available) {
    const err = new Error(entry?.message || `${id} is unavailable`)
    err.status = 503
    err.failClosed = true
    throw err
  }
  return id
}

async function postJson(url, body, headers, timeoutMs) {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  try {
    const response = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...headers },
      body: JSON.stringify(body),
      signal: controller.signal,
    })
    const text = await response.text()
    let json = null
    try {
      json = JSON.parse(text)
    } catch {
      json = { raw: text.slice(0, 200) }
    }
    if (!response.ok) {
      const err = new Error(`Provider HTTP ${response.status}`)
      err.status = 502
      throw err
    }
    return json
  } finally {
    clearTimeout(timer)
  }
}

function azureChatUrl(config) {
  if (config.apimChatUrl) return String(config.apimChatUrl).replace(/\/$/, '')
  const endpoint = String(config.azureOpenaiEndpoint || '').replace(/\/$/, '')
  if (endpoint.includes('/openai/v1')) {
    return `${endpoint.replace(/\/openai\/v1.*$/, '')}/openai/v1/chat/completions`
  }
  const version = encodeURIComponent(config.azureOpenaiApiVersion || '2024-10-21')
  const deployment = encodeURIComponent(config.azureOpenaiDeployment || config.chatDeployment || '')
  return `${endpoint}/openai/deployments/${deployment}/chat/completions?api-version=${version}`
}

export async function completeChat({
  provider,
  prompt,
  keys,
  config,
  maxTokens,
}) {
  const tokens = clampMaxTokens(maxTokens, config.maxOutputTokens)
  const timeoutMs = config.requestTimeoutMs
  if (provider === 'qwen') {
    const json = await withTimeout(
      postJson(
        `${config.ollamaHost.replace(/\/$/, '')}/api/chat`,
        {
          model: config.chatModel || config.ollamaModel,
          stream: false,
          options: { num_predict: tokens },
          messages: [
            {
              role: 'system',
              content:
                'Answer only from the supplied graph rows. If the rows are synthetic, say so. Do not invent private records.',
            },
            { role: 'user', content: prompt },
          ],
        },
        {},
        timeoutMs,
      ),
      timeoutMs,
      'local Qwen',
    )
    return {
      provider,
      model: config.chatModel || config.ollamaModel,
      text: json?.message?.content || '',
      maxTokens: tokens,
    }
  }

  if (provider === 'grok') {
    const json = await withTimeout(
      postJson(
        'https://api.x.ai/v1/chat/completions',
        {
          model: 'grok-2-latest',
          max_tokens: tokens,
          messages: [{ role: 'user', content: prompt }],
        },
        { Authorization: `Bearer ${keys.xai.key}` },
        timeoutMs,
      ),
      timeoutMs,
      'Grok',
    )
    return {
      provider,
      model: 'grok-2-latest',
      text: json?.choices?.[0]?.message?.content || '',
      maxTokens: tokens,
    }
  }

  if (provider === 'openai') {
    const json = await withTimeout(
      postJson(
        'https://api.openai.com/v1/chat/completions',
        {
          model: 'gpt-4o-mini',
          max_tokens: tokens,
          messages: [{ role: 'user', content: prompt }],
        },
        { Authorization: `Bearer ${keys.openai.key}` },
        timeoutMs,
      ),
      timeoutMs,
      'OpenAI',
    )
    return {
      provider,
      model: 'gpt-4o-mini',
      text: json?.choices?.[0]?.message?.content || '',
      maxTokens: tokens,
    }
  }

  if (provider === 'azure') {
    if (!config.azureOpenaiDeployment && !config.chatDeployment) {
      const err = new Error('Azure chat deployment is not configured')
      err.status = 503
      err.failClosed = true
      throw err
    }
    const json = await withTimeout(
      postJson(
        azureChatUrl(config),
        {
          model: config.chatDeployment || config.azureOpenaiDeployment,
          max_tokens: tokens,
          messages: [{ role: 'user', content: prompt }],
        },
        { 'api-key': keys.azure.key },
        timeoutMs,
      ),
      timeoutMs,
      'Azure OpenAI',
    )
    return {
      provider,
      model: config.azureOpenaiModel,
      deployment: config.azureOpenaiDeployment,
      text: json?.choices?.[0]?.message?.content || '',
      maxTokens: tokens,
    }
  }

  const err = new Error(`Provider ${provider} is registered but has no adapter`)
  err.status = 503
  err.failClosed = true
  throw err
}
