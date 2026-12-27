import { useEffect, useRef } from 'react'
import { classLabel, domainLabel, predicateLabel, sourceLabel } from './labels.js'

export default function DetailDrawer({ open, kind, node, edge, nodes, internal, onClose, onFocus, onExpand }) {
  const closeRef = useRef(null)
  const panelRef = useRef(null)

  useEffect(() => {
    if (!open) return undefined
    const previous = document.activeElement
    closeRef.current?.focus()
    function onKey(event) {
      if (event.key === 'Escape') {
        event.preventDefault()
        onClose()
        return
      }
      if (event.key !== 'Tab' || !panelRef.current) return
      const items = [...panelRef.current.querySelectorAll('button, a, [href], input, select, textarea')]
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
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('keydown', onKey)
      if (previous && previous.focus) previous.focus()
    }
  }, [open, onClose])

  if (!open) return null
  const byId = new Map((nodes || []).map((item) => [item.node_id, item]))
  const title = kind === 'edge' ? 'Selected relationship' : 'Selected node'
  const name = kind === 'edge' ? predicateLabel(edge?.rel_type) : node?.display_name

  return (
    <div className="kg-drawer-root">
      <button type="button" className="kg-scrim" aria-label="Close details" onClick={onClose} />
      <aside
        className="kg-drawer"
        role="dialog"
        aria-modal="true"
        aria-labelledby="kg-drawer-title"
        ref={panelRef}
      >
        <header className="kg-drawer__head">
          <div>
            <p className="kg-muted">{title}</p>
            <h2 id="kg-drawer-title">{name}</h2>
            <p className="kg-muted">
              {kind === 'edge'
                ? <span className="kg-source-caption">{sourceLabel(edge?.source_database)}</span>
                : `${classLabel(node?.label)} · ${domainLabel(node?.source_database)}`}
            </p>
          </div>
          <button type="button" className="kg-icon-btn" aria-label="Close details" ref={closeRef} onClick={onClose}>
            ×
          </button>
        </header>
        <div className="kg-drawer__body">
          {kind === 'node' && node ? (
            <dl className="kg-dl">
              <div><dt>Type</dt><dd>{classLabel(node.label)}</dd></div>
              <div><dt>Domain</dt><dd>{domainLabel(node.source_database)}</dd></div>
              <div><dt>Source</dt><dd className="kg-source-caption">{sourceLabel(node.source_database)}</dd></div>
              {internal ? <div><dt>Visibility</dt><dd>{node.visibility_tier || 'Internal, this PC only'}</dd></div> : null}
            </dl>
          ) : null}
          {kind === 'edge' && edge ? (
            <dl className="kg-dl">
              <div><dt>Relationship</dt><dd>{predicateLabel(edge.rel_type)}</dd></div>
              <div><dt>From</dt><dd>{byId.get(edge.start_node_id)?.display_name}</dd></div>
              <div><dt>To</dt><dd>{byId.get(edge.end_node_id)?.display_name}</dd></div>
              <div><dt>Source</dt><dd className="kg-source-caption">{sourceLabel(edge.source_database)}</dd></div>
            </dl>
          ) : null}
        </div>
        <footer className="kg-drawer__foot">
          {kind === 'node' ? (
            <>
              <button type="button" className="kg-btn" onClick={onFocus}>Focus here</button>
              <button type="button" className="kg-btn kg-btn-secondary" onClick={onExpand}>Expand 1 hop</button>
            </>
          ) : (
            <button type="button" className="kg-btn kg-btn-secondary" onClick={onClose}>Close</button>
          )}
        </footer>
      </aside>
    </div>
  )
}
