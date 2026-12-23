import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import '../styles.css'
import './kg.css'
import KgExplorerApp from './KgExplorerApp.jsx'

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <KgExplorerApp />
  </StrictMode>,
)
