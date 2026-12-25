import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { resolve } from 'node:path'

const enableKg = process.env.VITE_ENABLE_KG_EXPLORER === 'true'
const previewPort = Number(process.env.KG_PREVIEW_PORT || 5173)

export default defineConfig({
  plugins: [
    react(),
    {
      name: 'kg-preview-headers',
      configureServer(server) {
        server.middlewares.use((req, res, next) => {
          if (!res.getHeader('X-Robots-Tag')) {
            res.setHeader('X-Robots-Tag', 'noindex, nofollow')
          }
          next()
        })
      },
      configurePreviewServer(server) {
        server.middlewares.use((req, res, next) => {
          if (!res.getHeader('X-Robots-Tag')) {
            res.setHeader('X-Robots-Tag', 'noindex, nofollow')
          }
          next()
        })
      },
    },
  ],
  base: '/',
  build: {
    rollupOptions: {
      input: enableKg
        ? {
            main: resolve(__dirname, 'index.html'),
            kg: resolve(__dirname, 'kg-explorer.html'),
          }
        : {
            main: resolve(__dirname, 'index.html'),
          },
    },
  },
  server: {
    host: '127.0.0.1',
    port: previewPort,
    strictPort: true,
    allowedHosts: ['.trycloudflare.com', 'localhost', '127.0.0.1', 'kg-review.fawehinmi.io'],
    headers: {
      'X-Robots-Tag': 'noindex, nofollow',
    },
    proxy: {
      '/local-kg-api': {
        target: 'http://127.0.0.1:8787',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/local-kg-api/, ''),
      },
    },
  },
  preview: {
    host: '127.0.0.1',
    port: 5180,
    strictPort: true,
    allowedHosts: ['kg-review.fawehinmi.io', 'localhost', '127.0.0.1'],
    headers: {
      'X-Robots-Tag': 'noindex, nofollow',
    },
  },
})
