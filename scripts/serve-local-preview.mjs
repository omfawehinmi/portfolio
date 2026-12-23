import http from 'node:http'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'dist')
const host = '127.0.0.1'
const port = Number(process.env.KG_PREVIEW_PORT || 5180)
const api = 'http://127.0.0.1:8787'

const types = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.woff2': 'font/woff2',
  '.pdf': 'application/pdf',
}

function send(res, status, body, headers = {}) {
  res.writeHead(status, {
    'X-Robots-Tag': 'noindex, nofollow',
    ...headers,
  })
  res.end(body)
}

function proxy(req, res) {
  const target = new URL(req.url.replace(/^\/local-kg-api/, '') || '/', api)
  const headers = { ...req.headers, host: '127.0.0.1:8787' }
  const upstream = http.request(target, { method: req.method, headers }, (incoming) => {
    res.writeHead(incoming.statusCode || 502, {
      ...incoming.headers,
      'X-Robots-Tag': 'noindex, nofollow',
    })
    incoming.pipe(res)
  })
  upstream.on('error', () => send(res, 502, 'kg-api unavailable', { 'Content-Type': 'text/plain' }))
  req.pipe(upstream)
}

const server = http.createServer((req, res) => {
  const url = new URL(req.url || '/', `http://${host}:${port}`)
  if (url.pathname === '/healthz') {
    send(res, 200, 'ok', { 'Content-Type': 'text/plain; charset=utf-8' })
    return
  }
  if (url.pathname.startsWith('/local-kg-api')) {
    proxy(req, res)
    return
  }
  let filePath = path.join(root, decodeURIComponent(url.pathname))
  if (url.pathname === '/' || url.pathname === '') filePath = path.join(root, 'index.html')
  if (!filePath.startsWith(root)) {
    send(res, 403, 'forbidden', { 'Content-Type': 'text/plain' })
    return
  }
  fs.readFile(filePath, (err, data) => {
    if (err) {
      const fallback = path.join(root, 'index.html')
      fs.readFile(fallback, (fallbackErr, fallbackData) => {
        if (fallbackErr) send(res, 404, 'not found', { 'Content-Type': 'text/plain' })
        else send(res, 200, fallbackData, { 'Content-Type': 'text/html; charset=utf-8' })
      })
      return
    }
    send(res, 200, data, { 'Content-Type': types[path.extname(filePath)] || 'application/octet-stream' })
  })
})

server.listen(port, host, () => {
  process.stdout.write(`kg preview listening on ${host}:${port}\n`)
})
