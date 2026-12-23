/**
 * Card A ships the honest-now copy. The once-live variant stays out of the
 * UI until each capability is confirmed.
 */
export const OPENMETADATA_WRITEUP_ID = 'openmetadata-architecture'

export const OPENMETADATA_CARD = {
  id: 'openmetadata',
  kicker: 'Governed metadata',
  title: 'OpenMetadata & Business Glossary',
  body:
    'Business glossary terms, lineage, and governed read-only AI access through a localhost MCP endpoint are the foundation for agents that can trust and query metadata. OpenMetadata 2.1 is being set up for that work. Glossary, lineage, and catalog crawl are not live yet.',
  writeupHref: `#${OPENMETADATA_WRITEUP_ID}`,
  writeupLabel: 'Architecture write-up',
}

export const OPENMETADATA_WRITEUP = {
  id: OPENMETADATA_WRITEUP_ID,
  kicker: 'Architecture write-up',
  title: 'Governed metadata foundation',
  intro:
    'This note describes the intended OpenMetadata 2.1 foundation. Glossary terms, lineage, and the catalog crawl are being set up and are not live.',
  sections: [
    {
      title: 'Business glossary',
      body: 'Glossary terms are the planned vocabulary for the ontology. The seed list lives in source control. The terms are not loaded into the catalog yet.',
    },
    {
      title: 'Lineage',
      body: 'Lineage is part of the planned catalog. The warehouse crawl has not run, so no lineage is published.',
    },
    {
      title: 'Governed AI access',
      body: 'Agents are meant to query through a localhost-only MCP endpoint with a read-only role. The read-only bot is still being provisioned.',
    },
    {
      title: 'Catalog',
      body: 'The catalog is the metadata store for warehouse objects and semantic assets. It is deployed as a local OpenMetadata 2.1 setup. Ingestion is not live.',
    },
    {
      title: 'Data quality',
      body: 'Quality checks belong in the catalog plan. Sample rows and profilers stay off. No quality results are published.',
    },
    {
      title: 'Classification',
      body: 'Classification tags are planned so sensitive fields can be marked in metadata only. No classification scan has run.',
    },
    {
      title: 'Domains',
      body: 'Domains are the planned grouping for catalog assets. Domain records are not loaded yet.',
    },
  ],
}
