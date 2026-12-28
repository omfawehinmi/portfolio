# Portfolio design tokens

This file records the existing visual system in `src/styles.css`. New UI, including the local Knowledge Graph explorer, uses these tokens and the current page chrome.

## Color

| Token | Value | Use |
|---|---|---|
| `--hue-color` | `250` | Brand hue |
| `--first-color` | `hsl(250, 69%, 61%)` | Accent, links, primary buttons |
| `--first-color-alt` | `hsl(250, 57%, 53%)` | Hover accent |
| `--first-color-lighter` | `hsl(250, 92%, 85%)` | Soft accent fill |
| `--title-color` | `hsl(250, 8%, 15%)` | Headings and primary text |
| `--text-color` | `hsl(250, 8%, 45%)` | Body copy |
| `--text-color-light` | `hsl(250, 8%, 65%)` | Secondary copy |
| `--input-color` | `hsl(250, 70%, 96%)` | Input fill |
| `--body-color` | `hsl(250, 60%, 99%)` | Page background |
| `--container-color` | `#FFF` | Cards and panels |

Light mode only. Contrast for body text on white and on `--body-color` must stay readable.

## Type

| Token | Value |
|---|---|
| `--body-font` | `'Poppins', sans-serif` |
| `--big-font-size` | `2rem` (`3rem` from 968px) |
| `--h1-font-size` | `1.5rem` (`2.25rem` from 968px) |
| `--h2-font-size` | `1.25rem` (`1.5rem` from 968px) |
| `--h3-font-size` | `1.125rem` (`1.25rem` from 968px) |
| `--normal-font-size` | `.938rem` (`1rem` from 968px) |
| `--small-font-size` | `.813rem` (`0.875rem` from 968px) |
| `--smaller-font-size` | `.75rem` (`0.813rem` from 968px) |
| `--font-medium` | `500` |
| `--font-semi-bold` | `600` |

## Spacing and chrome

Spacing uses `--mb-0-25` through `--mb-3`. The sticky header height is `--header-height: 3rem`. Cards sit on `--container-color` with the same title and body colors as the rest of the site.

## Layout guardrails

- Keep cards compact. A card taller than 240px should not be more than 35% empty.
- Neighboring columns should stay within 2x height of each other.
- Marketing cards stay at or under 520px tall.
- A side rail taller than 400px needs at least 150 characters of content.
- Identifiers such as `held_at` belong in `<code>`, not in running text.
- Pages must not overflow, clip, or overlap at 1440px, 768px, and 390px.

## Diagram and architecture cards

Every diagram and architecture card on the portfolio uses the Liam ERD Style A visual system from `src/components/diagrams/architectureSvg.js`. That includes the Household Data Infrastructure cards and the ontology cards.

- Nodes are white `#ffffff` cards with soft drop shadows and `#e2e5eb` 1px borders.
- Header bars use `#f3f5f8`.
- Default connectors use muted `#98a2b3`.
- The green accent `#12b76a` is only for hero nodes and hero arrows. It is not used as label text.
- Platform nodes carry the real platform icon badge from `PLATFORM`.
- Node icons sit in the bottom-right corner of the node. They never sit in the header or at the top. Bottom-right is the default standard on every diagram card.
- Icon badges use the same `PLATFORM` chrome. The base size matches the Data Infrastructure architecture charts. When a node has room, the badge can scale up so the mark stays large and readable.
- Groups use dashed zone containers.
- Nodes use the shared `.nd` interactive click popover.
- Diagram connectors keep their resting Style A stroke. A green highlight travels along each connector path between nodes, and every diagram on the page shares one clock. The resting connector color stays muted gray, or green on a hero arrow. `prefers-reduced-motion: reduce` hides the traveling highlight and leaves the static diagram.

Keep each card's own layout. A process flow stays a process flow, and an ERD stays an ERD. Do not force Web and Applications builds into a process-flow format.

Future diagram cards must reuse the `architectureSvg.js` primitives and must not drift from this chrome.

## Opening paragraph

The Projects title, subtitle, and paragraph under Built for life, not just the office sit in a left-aligned block with a readable max width, aligned cleanly under the hero buttons and bento column left edge. The text inside stays left-aligned.

## Ontology layer

The ontology layer shows exactly four cards, in this order:

1. OpenMetadata & Business Glossary (`openmetadata`): catalog scale, a walkthrough, and the connections list grouped by service type.
2. Knowledge Graph (`knowledge`): hub and spoke view and the class graph, grouped by database. Class nodes keep Style A white bodies, take a database header color, and carry a bottom-right icon that scales up when the node has room. Predicate labels sit on the edges in sand pills. Select a class to read it as the subject and its neighbors as objects.
3. Azure GraphRAG (`graphragazure`): process flow and architecture for private S3, Container Apps Jobs, Neo4j, Neo4j hybrid search, and API Management. A Style A bar under the architecture introduces the Household Data Infrastructure underneath and scrolls to that card with a down arrow.
4. Agent Orchestration (`orchestration`): a hub and spoke diagram with GitHub and Snowflake together at the top and the parallel agent runtimes on the row below.

The local GraphRAG and Chat UI cards are removed. Transfer Learning stays hidden. Portfolio cards carry no date tags.

## Agent Orchestration diagram

The Agent Orchestration card uses the Liam ERD Style A primitives from `src/components/diagrams/architectureSvg.js`.

- White node cards with the shared soft shadow
- Node borders `#e2e5eb`
- Header bars `#f3f5f8`
- Muted connectors `#98a2b3`
- `#12b76a` only on hero nodes and hero arrows
- Real platform icons from the shared `PLATFORM` badges, bottom-right, scaling up when the node has room
- GitHub and Snowflake grouped together as the top center hub
- Hub nodes cover skills, AGENTS.md markdowns, shared operating rules, pull requests and Actions, the desk label index, role guardrails, and gold-layer transcripts
- Parallel agent runtimes line up on the second row, with spokes from the hub
- Shared `.nd` hover, selection, and purpose popovers
- Natural layout: hub and spoke, not a left-to-right stack of three cramped columns

## Knowledge Graph card

The Knowledge Graph class graph stays on Liam ERD Style A chrome and adds glanceable type color.

- Class nodes stay white with the shared shadow. Header bars take a database tint: Ledger slate teal, Moonshots coral, Workforce violet, Health sage, Control amber, Audit slate indigo.
- Predicate pills use a warm sand fill so they read as predicates, not as class cards.
- Each class carries a meaningful icon in the shared badge chrome, bottom-right, scaling up when the node has room.
- Green `#12b76a` stays reserved for selection, hover, and the cross-database bridge.
- Domain pills keep the same database colors and icons.

## Knowledge Graph explorer

The explorer is a local catalog page. Tokens are scoped to `.kg-shell`. Portfolio pages keep the tokens above.

| Token | Value |
|---|---|
| `--kg-bg` | `#f5f6f8` |
| `--kg-panel` | `#ffffff` |
| `--kg-canvas` | `#fbfcfd` |
| `--kg-line` | `#e6e8ec` |
| `--kg-border-strong` | `#7f8c99` |
| `--kg-text` | `#1f2933` |
| `--kg-title` | `#0b1d36` |
| `--kg-muted` | `#5f6b76` |
| `--kg-accent` | `#2f57c9` |
| `--kg-accent-soft` | `#e8eeff` |
| `--kg-edge` | `#6b7785` |
| `--kg-target` | `44px` |

| Token | Value | Use |
|---|---|---|
| `--kg-bg` | `#f5f6f8` | Page background |
| `--kg-panel` | `#ffffff` | Panels |
| `--kg-line` | `#e6e8ec` | Borders |
| `--kg-text` | `#1f2933` | Primary text |
| `--kg-muted` | `#5f6b76` | Secondary text |
| `--kg-accent` | `#3d6df2` | Active tabs, buttons, selection |
| `--kg-rail` | `#1f2933` | Left nav |

Layout: left rail (Explore, Lineage, Glossary, Eval, Settings), entity header with breadcrumb, tabs Overview / Schema / Lineage / Glossary / Relationships, lineage canvas, glossary side panel. Public and static builds show synthetic example rows only. The chrome does not use third-party product names or logos.
