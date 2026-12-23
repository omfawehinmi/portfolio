import { useState } from 'react'
import Header from './components/Header.jsx'
import Home from './components/Home.jsx'
import Qualification from './components/Qualification.jsx'
import Projects from './components/Projects.jsx'
import OpenMetadataWriteup from './components/OpenMetadataWriteup.jsx'
import Leadership from './components/Leadership.jsx'
import Skills from './components/Skills.jsx'
import Contact from './components/Contact.jsx'
import Footer from './components/Footer.jsx'
import ScrollUp from './components/ScrollUp.jsx'
import useScrollSpy from './hooks/useScrollSpy.js'

export default function App() {
  const { scrolled, showScroll, activeSection } = useScrollSpy()
  const [openProjectId, setOpenProjectId] = useState(null)

  return (
    <>
      <Header scrolled={scrolled} activeSection={activeSection} />
      <main className="main">
        <Home />
        <Projects openId={openProjectId} onOpen={setOpenProjectId} />
        <OpenMetadataWriteup />
        <Qualification />
        <Leadership />
        <Skills />
        <Contact />
      </main>
      <Footer />
      <ScrollUp visible={showScroll} />
    </>
  )
}
