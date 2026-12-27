import { useLayoutEffect, useRef, useState } from 'react'
import {
  ARCH_ALT,
  AZURE_FLOW_STEPS,
  FLOW_ALT,
  azureArchitectureSvg,
  azureCardLayout,
  azureProcessFlowSvg,
} from './azureGraphFigures.js'

function AzureGraphCardFigure({ inst = 'tile' }) {
  const hostRef = useRef(null)
  const [flow, setFlow] = useState('')
  const [arch, setArch] = useState('')

  useLayoutEffect(() => {
    const render = () => {
      const layout = azureCardLayout()
      const width = Math.round(hostRef.current?.getBoundingClientRect().width || 0)
      setFlow(azureProcessFlowSvg(inst, layout, width))
      setArch(azureArchitectureSvg(inst, layout, width))
    }
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(render)
    else render()
    window.addEventListener('resize', render)
    const observer = typeof ResizeObserver !== 'undefined' && hostRef.current ? new ResizeObserver(render) : null
    if (observer && hostRef.current) observer.observe(hostRef.current)
    return () => {
      window.removeEventListener('resize', render)
      if (observer) observer.disconnect()
    }
  }, [inst])

  return (
    <div className="bx-svg-wrap" ref={hostRef}>
      {!flow || !arch ? null : (
        <>
          <figure className="bx-azure-fig">
            <div dangerouslySetInnerHTML={{ __html: flow }} />
            <figcaption>Process flow</figcaption>
            <p className="bx-azure-desc">{FLOW_ALT}</p>
            <ol className="bx-azure-desc">
              {AZURE_FLOW_STEPS.map((step) => (
                <li key={step.n}>
                  Step {step.n}, {step.type}: {step.label.join(' ')}
                  {step.branch ? `; if ${step.branch.tag.toLowerCase()}: ${step.branch.text.join(' ')}` : ''}
                </li>
              ))}
            </ol>
          </figure>
          <figure className="bx-azure-fig">
            <div dangerouslySetInnerHTML={{ __html: arch }} />
            <figcaption>Architecture</figcaption>
            <p className="bx-azure-desc">{ARCH_ALT}</p>
          </figure>
        </>
      )}
    </div>
  )
}

export default function AzureGraphCardFigures() {
  return (
    <div className="bx-azure-cardfigs">
      <AzureGraphCardFigure inst="tile" />
    </div>
  )
}
