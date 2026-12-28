// Verified ontology facts from
// household-platform platform/snowflake/ontology/seed/ontology_contract.json.
// Catalog scale on the OpenMetadata card comes from the live local catalog read
// recorded in catalogLive.js.

export const ONTOLOGY_COUNTS = {
  classes: 30,
  predicates: 23,
  prodDatabases: 6,
  devDatabases: 7,
  bridgeKeys: 7,
  crossDbPredicates: 1,
  dagFiles: 22,
  semanticViews: 15,
  dbtModels: 59,
  snowflakeNodes: 2419113,
  snowflakeEdges: 2078468,
}

export const ONTOLOGY_PROJECTION_METRICS = {
  snowflake: {
    label: 'Snowflake CONTROL.ONTOLOGY (live projection)',
    nodes: '2,419,113',
    nodesView: 'V_GRAPH_NODE',
    edges: '2,078,468',
    edgesView: 'V_GRAPH_EDGE',
  },
  neo4jSample: {
    label: 'Local Neo4j 5.26 (Slice 1B sample)',
    nodes: '~89K',
    edges: '~97K',
    note: 'Curated local Slice 1B property-graph sample; full totals live in Snowflake V_GRAPH_NODE / V_GRAPH_EDGE.',
  },
  oxigraph: {
    label: 'Oxigraph SPARQL 1.1 sidecar',
    defaultEndpoint: 'http://localhost:7878/query',
    note: 'Dockerized RDF triple store projected from CONTROL.ONTOLOGY (being built in household-platform).',
  },
}

export const ONTOLOGY_DATABASE_SHAPE = [
  { name: 'HOUSEHOLD_LEDGER', cluster: 'ledger', classes: 12, predicates: 9, status: 'live' },
  { name: 'MOONSHOTS', cluster: 'moonshots', classes: 6, predicates: 5, status: 'live' },
  { name: 'AGENTIC_WORKFORCE', cluster: 'workforce', classes: 5, predicates: 4, status: 'live' },
  { name: 'HOUSEHOLD_HEALTH', cluster: 'health', classes: 5, predicates: 4, status: 'planned' },
  { name: 'CONTROL', cluster: 'control', classes: 1, predicates: 0, status: 'live' },
  { name: 'AUDIT', cluster: 'audit', classes: 1, predicates: 0, status: 'live' },
]

export const ONTOLOGY_COVERAGE_GAPS = [
  'HOUSEHOLD_HEALTH: all 5 classes (HealthPatient, HealthEncounter, HealthCondition, HealthObservation, HealthCoverage) are typed empty placeholder branches until dbt health_build lands.',
  'LedgerEmail currently has 0 declared predicates in CONTROL.ONTOLOGY.',
]

export const SPARQL_SAMPLE_QUERIES = [
  {
    id: 'triples',
    label: 'Count triples',
    description: 'Total RDF triples loaded into the local Oxigraph store.',
    sparql: `SELECT (COUNT(*) AS ?triples)
WHERE {
  ?s ?p ?o .
}`,
    previewCols: ['triples'],
    previewRows: [['2,078,468 (full Snowflake V_GRAPH_EDGE scale)']],
  },
  {
    id: 'classes',
    label: 'Top classes',
    description: 'Count projected instances by rdf:type across the 30 ontology classes.',
    sparql: `PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
SELECT ?type (COUNT(?s) AS ?nodes)
WHERE {
  ?s rdf:type ?type .
}
GROUP BY ?type
ORDER BY DESC(?nodes)
LIMIT 10`,
    previewCols: ['type', 'nodes'],
    previewRows: [
      ['ont:LedgerTransaction', 'HOUSEHOLD_LEDGER'],
      ['ont:TranscriptSegment', 'MOONSHOTS'],
      ['ont:ChatgptMessage', 'AGENTIC_WORKFORCE'],
    ],
  },
  {
    id: 'bridge',
    label: 'Cross-DB bridge',
    description: 'Inspect the cross-database tested_in_pipeline bridge from CONTROL to AUDIT.',
    sparql: `PREFIX ont: <https://ontology.fawehinmi.io/>
SELECT ?testResult ?pipelineEvent
WHERE {
  ?testResult ont:tested_in_pipeline ?pipelineEvent .
}
LIMIT 10`,
    previewCols: ['testResult', 'pipelineEvent'],
    previewRows: [['ont:ControlTestResult/*', 'ont:AuditPipelineEvent/*']],
  },
  {
    id: 'predicates',
    label: 'Predicate counts',
    description: 'Distribution of the 23 declared predicates in the loaded graph.',
    sparql: `SELECT ?predicate (COUNT(*) AS ?edges)
WHERE {
  ?s ?predicate ?o .
}
GROUP BY ?predicate
ORDER BY DESC(?edges)
LIMIT 12`,
    previewCols: ['predicate', 'edges'],
    previewRows: [
      ['ont:posted_to', 'HOUSEHOLD_LEDGER'],
      ['ont:has_segment', 'MOONSHOTS'],
      ['ont:conversation_has_message', 'AGENTIC_WORKFORCE'],
    ],
  },
]

export const ONTOLOGY_CLASSES = [
  { id: 'LedgerInstitution', label: 'Institution', cluster: 'ledger' },
  { id: 'LedgerAccount', label: 'Account', cluster: 'ledger' },
  { id: 'LedgerTransaction', label: 'Transaction', cluster: 'ledger' },
  { id: 'LedgerCategory', label: 'Category', cluster: 'ledger' },
  { id: 'LedgerMerchant', label: 'Merchant', cluster: 'ledger' },
  { id: 'LedgerHolding', label: 'Holding', cluster: 'ledger' },
  { id: 'LedgerLoan', label: 'Loan', cluster: 'ledger' },
  { id: 'LedgerEntity', label: 'Entity', cluster: 'ledger' },
  { id: 'LedgerDocument', label: 'Document', cluster: 'ledger' },
  { id: 'LedgerObligation', label: 'Obligation', cluster: 'ledger' },
  { id: 'LedgerEmail', label: 'Email', cluster: 'ledger' },
  { id: 'RecurringStream', label: 'Recurring', cluster: 'ledger' },
  { id: 'MoonshotChannel', label: 'Channel', cluster: 'moonshots' },
  { id: 'MoonshotVideo', label: 'Video', cluster: 'moonshots' },
  { id: 'TranscriptSegment', label: 'Segment', cluster: 'moonshots' },
  { id: 'VideoTopic', label: 'Topic', cluster: 'moonshots' },
  { id: 'VideoEmbedding', label: 'Video embed', cluster: 'moonshots' },
  { id: 'TranscriptEmbedding', label: 'Text embed', cluster: 'moonshots' },
  { id: 'DeskAgent', label: 'Desk agent', cluster: 'workforce' },
  { id: 'DeskMessage', label: 'Desk message', cluster: 'workforce' },
  { id: 'DeskChatMessage', label: 'Desk chat', cluster: 'workforce' },
  { id: 'ChatgptConversation', label: 'GPT thread', cluster: 'workforce' },
  { id: 'ChatgptMessage', label: 'GPT message', cluster: 'workforce' },
  { id: 'HealthPatient', label: 'Patient', cluster: 'health' },
  { id: 'HealthEncounter', label: 'Encounter', cluster: 'health' },
  { id: 'HealthCondition', label: 'Condition', cluster: 'health' },
  { id: 'HealthObservation', label: 'Observation', cluster: 'health' },
  { id: 'HealthCoverage', label: 'Coverage', cluster: 'health' },
  { id: 'ControlTestResult', label: 'Test result', cluster: 'control' },
  { id: 'AuditPipelineEvent', label: 'Pipeline', cluster: 'audit' },
]

export const ONTOLOGY_PREDICATES = [
  { id: 'held_at', label: 'held at', from: 'LedgerAccount', to: 'LedgerInstitution' },
  { id: 'posted_to', label: 'posted to', from: 'LedgerTransaction', to: 'LedgerAccount' },
  { id: 'categorized_as', label: 'categorized as', from: 'LedgerTransaction', to: 'LedgerCategory' },
  { id: 'paid_to', label: 'paid to', from: 'LedgerTransaction', to: 'LedgerMerchant' },
  { id: 'held_in', label: 'held in', from: 'LedgerHolding', to: 'LedgerAccount' },
  { id: 'loan_on', label: 'loan on', from: 'LedgerLoan', to: 'LedgerAccount' },
  { id: 'owns_document', label: 'owns document', from: 'LedgerEntity', to: 'LedgerDocument' },
  { id: 'document_obligates', label: 'document obligates', from: 'LedgerDocument', to: 'LedgerObligation' },
  { id: 'stream_on_account', label: 'stream on account', from: 'RecurringStream', to: 'LedgerAccount' },
  { id: 'has_video', label: 'has video', from: 'MoonshotChannel', to: 'MoonshotVideo' },
  { id: 'has_segment', label: 'has segment', from: 'MoonshotVideo', to: 'TranscriptSegment' },
  { id: 'tagged_topic', label: 'tagged topic', from: 'MoonshotVideo', to: 'VideoTopic' },
  { id: 'embedded_as', label: 'embedded as', from: 'MoonshotVideo', to: 'VideoEmbedding' },
  { id: 'segment_embedded_as', label: 'segment embedded as', from: 'TranscriptSegment', to: 'TranscriptEmbedding' },
  { id: 'collaborates_with', label: 'collaborates with', from: 'DeskAgent', to: 'DeskAgent' },
  { id: 'authored', label: 'authored', from: 'DeskAgent', to: 'DeskMessage' },
  { id: 'chat_authored', label: 'chat authored', from: 'DeskAgent', to: 'DeskChatMessage' },
  { id: 'conversation_has_message', label: 'conversation has message', from: 'ChatgptConversation', to: 'ChatgptMessage' },
  { id: 'patient_has_encounter', label: 'patient has encounter', from: 'HealthPatient', to: 'HealthEncounter' },
  { id: 'patient_has_condition', label: 'patient has condition', from: 'HealthPatient', to: 'HealthCondition' },
  { id: 'patient_has_observation', label: 'patient has observation', from: 'HealthPatient', to: 'HealthObservation' },
  { id: 'patient_has_coverage', label: 'patient has coverage', from: 'HealthPatient', to: 'HealthCoverage' },
  { id: 'tested_in_pipeline', label: 'tested in pipeline', from: 'ControlTestResult', to: 'AuditPipelineEvent' },
]

export const ONTOLOGY_CLUSTERS = [
  { id: 'ledger', label: 'Ledger' },
  { id: 'moonshots', label: 'Moonshots' },
  { id: 'workforce', label: 'Workforce' },
  { id: 'health', label: 'Health' },
  { id: 'control', label: 'Control' },
  { id: 'audit', label: 'Audit' },
]

export const CLASS_SOURCE_DATABASE = {
  LedgerInstitution: 'HOUSEHOLD_LEDGER',
  LedgerAccount: 'HOUSEHOLD_LEDGER',
  LedgerTransaction: 'HOUSEHOLD_LEDGER',
  LedgerCategory: 'HOUSEHOLD_LEDGER',
  LedgerMerchant: 'HOUSEHOLD_LEDGER',
  LedgerHolding: 'HOUSEHOLD_LEDGER',
  LedgerLoan: 'HOUSEHOLD_LEDGER',
  LedgerEntity: 'HOUSEHOLD_LEDGER',
  LedgerDocument: 'HOUSEHOLD_LEDGER',
  LedgerObligation: 'HOUSEHOLD_LEDGER',
  LedgerEmail: 'HOUSEHOLD_LEDGER',
  RecurringStream: 'HOUSEHOLD_LEDGER',
  MoonshotChannel: 'MOONSHOTS',
  MoonshotVideo: 'MOONSHOTS',
  TranscriptSegment: 'MOONSHOTS',
  VideoTopic: 'MOONSHOTS',
  VideoEmbedding: 'MOONSHOTS',
  TranscriptEmbedding: 'MOONSHOTS',
  DeskAgent: 'AGENTIC_WORKFORCE',
  DeskMessage: 'AGENTIC_WORKFORCE',
  DeskChatMessage: 'AGENTIC_WORKFORCE',
  ChatgptConversation: 'AGENTIC_WORKFORCE',
  ChatgptMessage: 'AGENTIC_WORKFORCE',
  HealthPatient: 'HOUSEHOLD_HEALTH',
  HealthEncounter: 'HOUSEHOLD_HEALTH',
  HealthCondition: 'HOUSEHOLD_HEALTH',
  HealthObservation: 'HOUSEHOLD_HEALTH',
  HealthCoverage: 'HOUSEHOLD_HEALTH',
  ControlTestResult: 'CONTROL',
  AuditPipelineEvent: 'AUDIT',
}

export const PREDICATE_SOURCE_DATABASE = {
  held_at: 'HOUSEHOLD_LEDGER',
  posted_to: 'HOUSEHOLD_LEDGER',
  categorized_as: 'HOUSEHOLD_LEDGER',
  paid_to: 'HOUSEHOLD_LEDGER',
  held_in: 'HOUSEHOLD_LEDGER',
  loan_on: 'HOUSEHOLD_LEDGER',
  owns_document: 'HOUSEHOLD_LEDGER',
  document_obligates: 'HOUSEHOLD_LEDGER',
  stream_on_account: 'HOUSEHOLD_LEDGER',
  has_video: 'MOONSHOTS',
  has_segment: 'MOONSHOTS',
  tagged_topic: 'MOONSHOTS',
  embedded_as: 'MOONSHOTS',
  segment_embedded_as: 'MOONSHOTS',
  collaborates_with: 'AGENTIC_WORKFORCE',
  authored: 'AGENTIC_WORKFORCE',
  chat_authored: 'AGENTIC_WORKFORCE',
  conversation_has_message: 'AGENTIC_WORKFORCE',
  patient_has_encounter: 'HOUSEHOLD_HEALTH',
  patient_has_condition: 'HOUSEHOLD_HEALTH',
  patient_has_observation: 'HOUSEHOLD_HEALTH',
  patient_has_coverage: 'HOUSEHOLD_HEALTH',
  tested_in_pipeline: 'CONTROL to AUDIT',
}
