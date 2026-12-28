import { useEffect, useRef, useState } from 'react'
import Icon from './ui/Icon.jsx'

function filenameFromUrl(url) {
  try {
    const clean = String(url || '').split(/[?#]/)[0]
    const parts = clean.split('/')
    return decodeURIComponent(parts[parts.length - 1] || 'document.pdf')
  } catch {
    return 'document.pdf'
  }
}

export function titleFromPdfLink(link) {
  const explicit = link.getAttribute('data-pdf-title')
  if (explicit) return explicit
  const file = filenameFromUrl(link.getAttribute('href') || '')
  return file.replace(/\.pdf$/i, '').replace(/[-_]+/g, ' ')
}

let pdfjsPromise = null
async function loadPdfJs() {
  if (!pdfjsPromise) {
    pdfjsPromise = Promise.all([
      import('pdfjs-dist/legacy/build/pdf.min.mjs'),
      import('pdfjs-dist/legacy/build/pdf.worker.min.mjs'),
    ])
      .then(([pdfjs, workerMod]) => {
        if (workerMod?.WorkerMessageHandler) {
          globalThis.pdfjsWorker = workerMod
        }
        return pdfjs
      })
      .catch((err) => {
        pdfjsPromise = null
        throw err
      })
  }
  return pdfjsPromise
}

export default function PdfViewerModal({ pdf, onClose }) {
  const dialogRef = useRef(null)
  const openerRef = useRef(null)
  const pagesRef = useRef(null)
  const [status, setStatus] = useState('idle') // idle | loading | ready | fallback
  const [pageCount, setPageCount] = useState(0)

  useEffect(() => {
    const dialog = dialogRef.current
    if (!dialog) return undefined
    if (pdf) {
      openerRef.current = document.activeElement
      if (typeof dialog.showModal === 'function') {
        if (!dialog.open) dialog.showModal()
      } else {
        dialog.setAttribute('open', '')
      }
      return undefined
    }
    if (dialog.open) {
      if (typeof dialog.close === 'function') dialog.close()
      else dialog.removeAttribute('open')
    }
    return undefined
  }, [pdf])

  useEffect(() => {
    if (pdf) return
    const prev = openerRef.current
    if (prev && typeof prev.focus === 'function') {
      prev.focus()
      openerRef.current = null
    }
  }, [pdf])

  useEffect(() => {
    if (!pdf?.url) {
      setStatus('idle')
      setPageCount(0)
      return undefined
    }

    let cancelled = false
    let docTask = null
    setStatus('loading')
    setPageCount(0)

    const container = pagesRef.current
    if (container) container.innerHTML = ''

    ;(async () => {
      try {
        const pdfjs = await loadPdfJs()
        if (cancelled) return
        const res = await fetch(pdf.url, { credentials: 'same-origin' })
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        const buffer = await res.arrayBuffer()
        if (cancelled) return

        docTask = pdfjs.getDocument({ data: new Uint8Array(buffer) })
        const doc = await docTask.promise
        if (cancelled) {
          doc.destroy?.()
          return
        }

        setPageCount(doc.numPages)
        const host = pagesRef.current
        if (!host) return
        host.innerHTML = ''

        const availableWidth = Math.max(320, Math.min(920, (host.clientWidth || 860) - 32))
        const dpr = Math.min(window.devicePixelRatio || 1, 2)

        for (let num = 1; num <= doc.numPages; num += 1) {
          if (cancelled) break
          const page = await doc.getPage(num)
          if (cancelled) break
          const baseViewport = page.getViewport({ scale: 1 })
          const cssScale = availableWidth / baseViewport.width
          const viewport = page.getViewport({ scale: cssScale * dpr })

          const wrap = document.createElement('div')
          wrap.className = 'pdf-modal__page'

          const canvas = document.createElement('canvas')
          canvas.className = 'pdf-modal__canvas'
          canvas.width = Math.floor(viewport.width)
          canvas.height = Math.floor(viewport.height)
          canvas.style.width = `${Math.floor(baseViewport.width * cssScale)}px`
          canvas.style.height = `${Math.floor(baseViewport.height * cssScale)}px`
          canvas.setAttribute('aria-label', `${pdf.title} — page ${num} of ${doc.numPages}`)

          await page.render({ canvas, viewport }).promise
          if (cancelled) break

          wrap.appendChild(canvas)
          host.appendChild(wrap)
        }

        if (!cancelled) setStatus('ready')
      } catch (err) {
        console.warn('PDF.js inline render fell back to iframe:', err)
        if (!cancelled) setStatus('fallback')
      }
    })()

    return () => {
      cancelled = true
      docTask?.destroy?.()
    }
  }, [pdf])

  if (!pdf) return null

  const filename = filenameFromUrl(pdf.url)
  const viewerSrc = `${pdf.url}${pdf.url.includes('#') ? '' : '#view=FitH'}`

  return (
    <dialog
      ref={dialogRef}
      className="pdf-modal"
      aria-labelledby="pdf-modal-title"
      onCancel={(event) => {
        event.preventDefault()
        onClose()
      }}
      onClick={(event) => {
        if (event.target === dialogRef.current) onClose()
      }}
    >
      <div className="pdf-modal__shell">
        <header className="pdf-modal__header">
          <div className="pdf-modal__meta">
            <span className="pdf-modal__icon" aria-hidden="true">
              <Icon name="uil-file-alt" />
            </span>
            <div className="pdf-modal__titles">
              <h2 id="pdf-modal-title" className="pdf-modal__title">
                {pdf.title}
              </h2>
              <span className="pdf-modal__file">
                {filename}
                {pageCount > 0 ? ` · ${pageCount} ${pageCount === 1 ? 'page' : 'pages'}` : ''}
              </span>
            </div>
          </div>

          <div className="pdf-modal__actions">
            <a
              href={pdf.url}
              download={filename}
              data-pdf-direct="true"
              className="pdf-modal__btn pdf-modal__btn--primary"
            >
              <Icon name="uil-download-alt" />
              <span>Download</span>
            </a>
            <a
              href={pdf.url}
              target="_blank"
              rel="noreferrer"
              data-pdf-direct="true"
              className="pdf-modal__btn pdf-modal__btn--ghost"
            >
              <Icon name="uil-external-link-alt" />
              <span>New tab</span>
            </a>
            <button
              type="button"
              className="pdf-modal__close"
              aria-label="Close PDF viewer"
              onClick={onClose}
            >
              <Icon name="uil-times" />
            </button>
          </div>
        </header>

        <div className="pdf-modal__mobile-bar" role="note">
          <span>Prefer native view? Open full-screen or download directly.</span>
          <div className="pdf-modal__mobile-actions">
            <a
              href={pdf.url}
              target="_blank"
              rel="noreferrer"
              data-pdf-direct="true"
              className="pdf-modal__btn pdf-modal__btn--primary"
            >
              Open PDF
            </a>
            <a
              href={pdf.url}
              download={filename}
              data-pdf-direct="true"
              className="pdf-modal__btn pdf-modal__btn--ghost"
            >
              Download
            </a>
          </div>
        </div>

        <div className="pdf-modal__body">
          {status === 'fallback' ? (
            <iframe
              className="pdf-modal__frame"
              src={viewerSrc}
              title={pdf.title}
            />
          ) : null}
          <div className="pdf-modal__scroll" hidden={status === 'fallback'}>
            {status === 'loading' ? (
              <p className="pdf-modal__status" role="status">
                Rendering PDF…
              </p>
            ) : null}
            <div ref={pagesRef} className="pdf-modal__pages" />
          </div>
        </div>
      </div>
    </dialog>
  )
}
