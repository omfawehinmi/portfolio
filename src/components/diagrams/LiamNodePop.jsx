import { useLayoutEffect, useRef, useState } from 'react'

function noteFrom(node) {
  const title = node.getAttribute('data-note-title')
  const text = node.getAttribute('data-note-text')
  if (title || text) return { title: title || 'Detail', text: text || '' }
  const label = Array.from(node.querySelectorAll('text'))
    .map((el) => el.textContent)
    .join(' ')
    .replace(/\s+/g, ' ')
    .trim()
  return label ? { title: label, text: 'Select another node to read its place on this card.' } : null
}

export default function LiamNodePop({ children, className = '' }) {
  const hostRef = useRef(null)
  const popRef = useRef(null)
  const [pop, setPop] = useState(null)

  useLayoutEffect(() => {
    const host = hostRef.current
    if (!host) return undefined

    let current = null
    const clear = () => {
      if (current && !current.classList.contains('bx-conn-card')) current.classList.remove('is-selected')
      current = null
      setPop(null)
    }

    const select = (node) => {
      if (!node || !node.classList.contains('nd') || node.classList.contains('nd-tag')) return
      const already = current === node
      clear()
      if (already) return
      current = node
      if (!node.classList.contains('bx-conn-card')) node.classList.add('is-selected')
      const note = noteFrom(node)
      if (!note) return
      const hostBox = host.getBoundingClientRect()
      const box = node.getBoundingClientRect()
      const below = box.bottom - hostBox.top + 8
      const flip = below + 120 > hostBox.height && box.top - hostBox.top > 130
      setPop({
        ...note,
        left: Math.min(Math.max(box.left - hostBox.left + box.width / 2, 130), Math.max(130, hostBox.width - 130)),
        top: flip ? box.top - hostBox.top - 8 : below,
        flip,
      })
    }

    const onPointer = (event) => {
      const node = event.target.closest?.('.nd')
      if (!node || !host.contains(node) || node.classList.contains('nd-tag')) return
      select(node)
    }

    const onKey = (event) => {
      if (event.key !== 'Enter' && event.key !== ' ') return
      const node = event.target.closest?.('.nd')
      if (!node || !host.contains(node) || node.classList.contains('nd-tag')) return
      // Native buttons already fire click on Enter and Space.
      if (node.tagName === 'BUTTON') return
      event.preventDefault()
      select(node)
    }

    const onOutside = (event) => {
      const node = event.target.closest?.('.nd')
      if (node && host.contains(node) && !node.classList.contains('nd-tag')) return
      const r = popRef.current?.getBoundingClientRect()
      if (r && event.clientX >= r.left && event.clientX <= r.right && event.clientY >= r.top && event.clientY <= r.bottom) return
      clear()
    }

    const onEsc = (event) => {
      if (event.key === 'Escape') clear()
    }

    host.addEventListener('click', onPointer, true)
    host.addEventListener('keydown', onKey)
    document.addEventListener('click', onOutside, true)
    document.addEventListener('keydown', onEsc)
    return () => {
      host.removeEventListener('click', onPointer, true)
      host.removeEventListener('keydown', onKey)
      document.removeEventListener('click', onOutside, true)
      document.removeEventListener('keydown', onEsc)
    }
  }, [])

  return (
    <div className={`bx-svg-wrap bx-liam-pop ${className}`.trim()} ref={hostRef}>
      {children}
      {pop ? (
        <div
          ref={popRef}
          className={`bx-node-pop${pop.flip ? ' is-above' : ''}`}
          role="status"
          style={{ left: pop.left, top: pop.top }}
        >
          <strong>{pop.title}</strong>
          <span>{pop.text}</span>
        </div>
      ) : null}
    </div>
  )
}
