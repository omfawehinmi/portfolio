import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

function previewNoIndex() {
  return {
    name: 'preview-noindex',
    transformIndexHtml(html) {
      if (html.includes('name="robots"')) return html
      return html.replace(
        '</head>',
        '    <meta name="robots" content="noindex, nofollow" />\n  </head>',
      )
    },
  }
}

export default defineConfig(({ mode }) => ({
  plugins: [react(), mode === 'preview' ? previewNoIndex() : null].filter(Boolean),
  base: '/',
  server: {
    host: '0.0.0.0',
    port: 5173,
    strictPort: true,
    // trycloudflare quick tunnels need the public hostname allowed.
    allowedHosts: ['.trycloudflare.com', 'localhost', '127.0.0.1'],
  },
  preview: {
    allowedHosts: ['.trycloudflare.com', 'localhost', '127.0.0.1'],
  },
}))
