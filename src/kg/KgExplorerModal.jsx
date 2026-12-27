import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import KgExplorerApp from './KgExplorerApp.jsx'
import './kg.css'

const FOCUSABLE =
  'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'

function scrollbarWidth() {
  return Math.max(0, window.innerWidth - document.documentElement.clientWidth)
}

export default function KgExplorerModal({ open, onClose, returnFocusRef }) {
  const dialogRef = useRef(null)
  const closeRef = useRef(null)
  const [loadState, setLoadState] = useState('loading')
  const [wide, setWide] = useState(() => (typeof window !== 'undefined' ? window.innerWidth >= 1440 : true))

  useEffect(() => {
    const onResize = () => setWide(window.innerWidth >= 1440)
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [])

  useEffect(() => {
    if (!open) {
      setLoadState('loading')
      return undefined
    }
    setLoadState('loading')
    const timer = window.setTimeout(() => setLoadState('ready'), 180)
    return () => window.clearTimeout(timer)
  }, [open])

  useEffect(() => {
    if (!open) return undefined
    const html = document.documentElement
    const previousHtmlOverflow = html.style.overflow
    const previousOverflow = document.body.style.overflow
    const previousPadding = document.body.style.paddingRight
    const gap = scrollbarWidth()
    html.style.overflow = 'hidden'
    document.body.style.overflow = 'hidden'
    if (gap) document.body.style.paddingRight = `${gap}px`
    const root = document.getElementById('root')
    if (root) root.setAttribute('inert', '')
    const previouslyFocused = document.activeElement
    closeRef.current?.focus()

    const onKey = (event) => {
      if (event.key === 'Escape') {
        if (dialogRef.current?.querySelector('.kg-drawer, .kg-drawer-root')) return
        event.preventDefault()
        onClose()
        return
      }
      if (event.key !== 'Tab' || !dialogRef.current) return
      const items = [...dialogRef.current.querySelectorAll(FOCUSABLE)].filter(
        (node) => node.offsetParent !== null || node === closeRef.current,
      )
      if (!items.length) return
      const first = items[0]
      const last = items[items.length - 1]
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault()
        last.focus()
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault()
        first.focus()
      }
    }

    document.addEventListener('keydown', onKey, true)
    return () => {
      html.style.overflow = previousHtmlOverflow
      document.body.style.overflow = previousOverflow
      document.body.style.paddingRight = previousPadding
      if (root) root.removeAttribute('inert')
      document.removeEventListener('keydown', onKey, true)
      const restore = returnFocusRef?.current || previouslyFocused
      if (restore && typeof restore.focus === 'function') restore.focus()
    }
  }, [open, onClose, returnFocusRef])

  if (!open || typeof document === 'undefined') return null

  return createPortal(
    <div className="kg-modal-root" data-testid="kg-explorer-modal">
      <button
        type="button"
        className="kg-modal-scrim"
        aria-label="Close Knowledge Graph Explorer"
        onClick={() => {
          if (wide) onClose()
        }}
      />
      <div
        className="kg-modal-panel"
        id="kg-explorer-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="kgm-title"
        ref={dialogRef}
      >
        <div className="kg-modal-bar">
          <div>
            <h2 id="kgm-title">Knowledge Graph Explorer</h2>
            <p className="kg-modal-note">Synthetic example data</p>
          </div>
          <button
            type="button"
            className="kg-modal-close"
            ref={closeRef}
            aria-label="Close Knowledge Graph Explorer"
            onClick={onClose}
          >
            <span aria-hidden="true">×</span>
          </button>
        </div>
        <div className="kg-modal-body">
          {loadState === 'loading' ? (
            <div className="kg-modal-status" role="status">
              Loading the Explorer
            </div>
          ) : null}
          {loadState === 'error' ? (
            <div className="kg-modal-error" role="alert">
              <p>The Explorer could not be loaded.</p>
              <button type="button" className="kg-btn" onClick={() => setLoadState('ready')}>
                Try again
              </button>
            </div>
          ) : null}
          {loadState === 'ready' ? <KgExplorerApp embedded chat onClose={onClose} /> : null}
        </div>
      </div>
    </div>,
    document.body,
  )
}
