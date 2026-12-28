import { useEffect, useRef } from 'react'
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

export default function PdfViewerModal({ pdf, onClose }) {
  const dialogRef = useRef(null)
  const openerRef = useRef(null)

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
              <span className="pdf-modal__file">{filename}</span>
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
          <span>On mobile? Open the PDF full-screen or download it directly.</span>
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
          <iframe
            className="pdf-modal__frame"
            src={viewerSrc}
            title={pdf.title}
          />
        </div>
      </div>
    </dialog>
  )
}
