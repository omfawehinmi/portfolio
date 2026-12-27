import { PLATFORM } from '../components/diagrams/architectureSvg.js'

const glyph = (stroke, body) =>
  `data:image/svg+xml;charset=utf-8,${encodeURIComponent(
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${stroke}" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round">${body}</svg>`,
  )}`

export const KG_TONES = {
  ledger: { header: '#e7f3f7', border: '#6a9aaf', ink: '#24566a', fill: '#f4fafc', label: 'Ledger' },
  moonshots: { header: '#fbeaea', border: '#c47a7a', ink: '#7a3333', fill: '#fdf6f6', label: 'Moonshots' },
  workforce: { header: '#eeeaf8', border: '#8b7cb0', ink: '#43386a', fill: '#f7f5fc', label: 'Workforce' },
  health: { header: '#e8f4ee', border: '#5f9d80', ink: '#215c44', fill: '#f4faf7', label: 'Health' },
  control: { header: '#f7f0e2', border: '#c4a15a', ink: '#6a5420', fill: '#fbf7ef', label: 'Control' },
  audit: { header: '#e9edf5', border: '#7b89a8', ink: '#2f3d58', fill: '#f5f7fb', label: 'Audit' },
  predicate: { header: '#f6f1e8', border: '#c4b59a', ink: '#5c4e38', fill: '#fbf8f2', label: 'Predicate' },
}

const mark = (cluster, body, platform) => {
  const tone = KG_TONES[cluster]
  if (platform && PLATFORM[platform]) {
    return { bg: PLATFORM[platform].bg, stroke: PLATFORM[platform].stroke, src: PLATFORM[platform].src }
  }
  return { bg: tone.header, stroke: tone.border, src: glyph(tone.ink, body) }
}

export const KG_CLASS_MARKS = {
  LedgerInstitution: mark('ledger', '<path d="M3 10h18L12 4 3 10z"/><path d="M5 10v8M9 10v8M15 10v8M19 10v8"/><path d="M3 18h18"/>'),
  LedgerAccount: mark('ledger', '<rect x="3" y="7" width="18" height="12" rx="2"/><path d="M3 10h18"/><circle cx="16.5" cy="14.5" r="1.1"/>'),
  LedgerTransaction: mark('ledger', '<path d="M7 8h11l-3-3"/><path d="M17 16H6l3 3"/>'),
  LedgerCategory: mark('ledger', '<path d="M20 13l-7 7-9-9V4h7l9 9z"/><circle cx="8.5" cy="8.5" r="1.2"/>'),
  LedgerMerchant: mark('ledger', '<path d="M4 10l1.5-5h13L20 10"/><path d="M5 10v9h14v-9"/><path d="M9 19v-5h6v5"/>'),
  LedgerHolding: mark('ledger', '<path d="M4 19V5"/><path d="M4 19h16"/><path d="M8 15l3-4 3 2 5-7"/>'),
  LedgerLoan: mark('ledger', '<rect x="6" y="3" width="12" height="18" rx="2"/><path d="M9 8h6M9 12h6M9 16h3"/>'),
  LedgerEntity: mark('ledger', '<rect x="5" y="4" width="14" height="16" rx="1"/><path d="M9 8h2M13 8h2M9 12h2M13 12h2M9 16h6"/>'),
  LedgerDocument: mark('ledger', '<path d="M7 3h7l5 5v13H7z"/><path d="M14 3v5h5"/>'),
  LedgerObligation: mark('ledger', '<rect x="4" y="5" width="16" height="15" rx="2"/><path d="M8 3v4M16 3v4M4 10h16"/>'),
  LedgerEmail: mark('ledger', '', 'gmail'),
  RecurringStream: mark('ledger', '<path d="M17 2l3 3-3 3"/><path d="M20 5H9a5 5 0 0 0-5 5"/><path d="M7 22l-3-3 3-3"/><path d="M4 19h11a5 5 0 0 0 5-5"/>'),
  MoonshotChannel: mark('moonshots', '', 'youtube'),
  MoonshotVideo: mark('moonshots', '<rect x="3" y="6" width="18" height="12" rx="2"/><path d="M10 9.5v5l5-2.5z"/>'),
  TranscriptSegment: mark('moonshots', '<path d="M4 12h2l2-5 3 10 3-8 2 3h4"/>'),
  VideoTopic: mark('moonshots', '<path d="M9 4L7 20M17 4l-2 16M4 9h16M3 15h16"/>'),
  VideoEmbedding: mark('moonshots', '<circle cx="6" cy="12" r="2"/><circle cx="18" cy="7" r="2"/><circle cx="18" cy="17" r="2"/><path d="M8 12h6M16.2 8.4l-4.4 2.4M16.2 15.6l-4.4-2.4"/>'),
  TranscriptEmbedding: mark('moonshots', '<circle cx="6" cy="12" r="2"/><circle cx="18" cy="7" r="2"/><circle cx="18" cy="17" r="2"/><path d="M8 12h6M16.2 8.4l-4.4 2.4M16.2 15.6l-4.4-2.4"/>'),
  DeskAgent: mark('workforce', '', 'grokbot'),
  DeskMessage: mark('workforce', '<path d="M5 6h14v9H9l-4 3z"/>'),
  DeskChatMessage: mark('workforce', '<path d="M4 7h12v8H8l-4 3z"/><path d="M16 10h4v7l-3-2"/>'),
  ChatgptConversation: mark('workforce', '', 'openai'),
  ChatgptMessage: mark('workforce', '', 'openai'),
  HealthPatient: mark('health', '', 'person'),
  HealthEncounter: mark('health', '<rect x="6" y="4" width="12" height="16" rx="2"/><path d="M9 4h6v3H9z"/><path d="M9 12h6M9 16h4"/>'),
  HealthCondition: mark('health', '<path d="M12 20s-7-4.4-7-9a4 4 0 0 1 7-2 4 4 0 0 1 7 2c0 4.6-7 9-7 9z"/>'),
  HealthObservation: mark('health', '<path d="M3 12h4l2-6 4 12 2-6h6"/>'),
  HealthCoverage: mark('health', '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/>'),
  ControlTestResult: mark('control', '<circle cx="12" cy="12" r="8"/><path d="M8.5 12.5l2.5 2.5 4.5-5"/>'),
  AuditPipelineEvent: mark('audit', '<circle cx="6" cy="7" r="2"/><circle cx="18" cy="7" r="2"/><circle cx="12" cy="17" r="2"/><path d="M8 7h8M7.2 8.6L10.8 15M16.8 8.6L13.2 15"/>'),
}

export const KG_CLUSTER_MARKS = {
  ledger: mark('ledger', '<rect x="3" y="7" width="18" height="12" rx="2"/><path d="M3 10h18"/>'),
  moonshots: mark('moonshots', '', 'youtube'),
  workforce: mark('workforce', '', 'grokbot'),
  health: mark('health', '', 'person'),
  control: mark('control', '<circle cx="12" cy="12" r="8"/><path d="M8.5 12.5l2.5 2.5 4.5-5"/>'),
  audit: mark('audit', '<circle cx="6" cy="7" r="2"/><circle cx="18" cy="7" r="2"/><circle cx="12" cy="17" r="2"/><path d="M8 7h8"/>'),
}

export function classRole(id, activeId, neighbors) {
  if (!activeId) return 'class'
  if (id === activeId) return 'subject'
  if (neighbors.has(id)) return 'object'
  return 'class'
}

export function classSubtitle(item, role) {
  if (role === 'subject') return 'Subject'
  if (role === 'object') return 'Object'
  return KG_TONES[item.cluster]?.label || 'Class'
}
