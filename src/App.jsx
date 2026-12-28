import { useEffect, useState } from 'react'
import Header from './components/Header.jsx'
import Home from './components/Home.jsx'
import Qualification from './components/Qualification.jsx'
import Projects from './components/Projects.jsx'
import Leadership from './components/Leadership.jsx'
import Skills from './components/Skills.jsx'
import Contact from './components/Contact.jsx'
import Footer from './components/Footer.jsx'
import ScrollUp from './components/ScrollUp.jsx'
import PdfViewerModal, { titleFromPdfLink } from './components/PdfViewerModal.jsx'
import useScrollSpy from './hooks/useScrollSpy.js'

export default function App() {
  const { scrolled, showScroll, activeSection } = useScrollSpy()
  const [openProjectId, setOpenProjectId] = useState(null)
  const [activePdf, setActivePdf] = useState(null)

  useEffect(() => {
    const onDocumentClick = (event) => {
      if (event.defaultPrevented || event.button !== 0) return
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
      const link = event.target?.closest?.('a[href]')
      if (!link || link.getAttribute('data-pdf-direct') === 'true') return
      const rawHref = link.getAttribute('href') || ''
      if (!/\.pdf(?:$|[?#])/i.test(rawHref)) return
      event.preventDefault()
      setActivePdf({
        url: link.href || rawHref,
        title: titleFromPdfLink(link),
      })
    }
    document.addEventListener('click', onDocumentClick)
    return () => document.removeEventListener('click', onDocumentClick)
  }, [])

  return (
    <>
      <Header scrolled={scrolled} activeSection={activeSection} />
      <main className="main">
        <Home />
        <Projects openId={openProjectId} onOpen={setOpenProjectId} />
        <Qualification />
        <Leadership />
        <Skills />
        <Contact />
      </main>
      <Footer />
      <ScrollUp visible={showScroll} />
      <PdfViewerModal pdf={activePdf} onClose={() => setActivePdf(null)} />
    </>
  )
}
