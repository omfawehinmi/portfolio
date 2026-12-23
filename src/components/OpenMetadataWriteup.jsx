import { OPENMETADATA_WRITEUP } from '../data/openmetadataCard.js'
import OpenMetadataDiagram from './diagrams/OpenMetadataDiagram.jsx'
import SectionHeader from './ui/SectionHeader.jsx'

export default function OpenMetadataWriteup() {
  const doc = OPENMETADATA_WRITEUP
  return (
    <section className="section om-writeup" id={doc.id}>
      <SectionHeader title={doc.title} subtitle={doc.kicker} />
      <div className="container om-writeup__body">
        <p className="om-writeup__intro">{doc.intro}</p>
        <figure className="bx-fig om-writeup__fig">
          <OpenMetadataDiagram />
        </figure>
        <div className="om-writeup__grid">
          {doc.sections.map((section) => (
            <article className="om-writeup__card" key={section.title}>
              <h3>{section.title}</h3>
              <p>{section.body}</p>
            </article>
          ))}
        </div>
      </div>
    </section>
  )
}
