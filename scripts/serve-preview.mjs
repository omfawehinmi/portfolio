#!/usr/bin/env node
// Serve a preview build with crawlers blocked. Production Pages deploys
// keep using `npm run build` and do not send this header.
import { createServer } from 'node:http'
import { readFile, stat } from 'node:fs/promises'
import { extname, join, normalize } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = join(fileURLToPath(new URL('.', import.meta.url)), '..', 'dist')
const port = Number(process.env.PREVIEW_PORT || 4173)
const host = process.env.PREVIEW_HOST || '127.0.0.1'

const TYPES = {
  '.css': 'text/css; charset=utf-8',
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.woff2': 'font/woff2',
  '.pdf': 'application/pdf',
  '.ico': 'image/x-icon',
}

function safePath(urlPath) {
  const decoded = decodeURIComponent((urlPath || '/').split('?')[0])
  const relative = decoded === '/' ? '/index.html' : decoded
  const resolved = normalize(join(root, relative))
  if (!resolved.startsWith(root)) return null
  return resolved
}

const server = createServer(async (req, res) => {
  res.setHeader('X-Robots-Tag', 'noindex, nofollow')
  const filePath = safePath(req.url)
  if (!filePath) {
    res.writeHead(400)
    res.end('Bad request')
    return
  }
  try {
    const info = await stat(filePath)
    const target = info.isDirectory() ? join(filePath, 'index.html') : filePath
    const body = await readFile(target)
    res.writeHead(200, { 'Content-Type': TYPES[extname(target)] || 'application/octet-stream' })
    res.end(body)
  } catch {
    try {
      const body = await readFile(join(root, 'index.html'))
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' })
      res.end(body)
    } catch {
      res.writeHead(404)
      res.end('Not found')
    }
  }
})

server.listen(port, host, () => {
  console.log(`Preview serving ${root} at http://${host}:${port}/`)
})
