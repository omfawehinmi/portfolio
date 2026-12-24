// Portfolio Snowflake section rewritten from the as-built in
// myorglab-repos/household-data-architecture (synced to household-platform
// fdff221 via HDA PR #12). Counts and security posture sync from
// household-platform docs/architecture-summary.json. Real databases, MCP servers, catalogs,
// EAIs, and DAG names. No secrets, PATs, or account locators. Status language
// matches the as-built: production vs paused; source-data gaps called out honestly.

export const COPY = {
  section: {
    kicker: 'Ontology on top, data infrastructure underneath',
    title: 'Built for life, not just the office',
    intro:
      'The ontology layer comes first: a business glossary in OpenMetadata, a Neo4j knowledge graph, GraphRAG over that graph, and a chat UI to ask it questions. Underneath sits the data infrastructure: workflows and pipelines that land source feeds, model them, and publish a semantic layer the ontology can trust. Snowflake still holds the household warehouse, with six production databases for finance, YouTube, AI agents, shared operations, health records and add-only audit logs. Cortex Search still serves approved retrieval, and MCP still gates agent access. The tiles below show how those pipelines ship, how feeds land, how models and schedules run, how access and cost are controlled, and how agents connect through that ontology.',
  },
  lead: {
    title: 'Household Data Infrastructure, Semantic Layer, and MCP',
    oneLine:
      'OpenMetadata glossary · Neo4j graph · 15 semantic views · 6 prod Snowflake databases · 3 MCP servers · 22 Airflow DAG files · 6 Cortex Search services. Agents hit MCP catalogs, not an open warehouse login.',
    tags: [
      'OpenMetadata',
      'Neo4j',
      'Semantic layer',
      'Snowflake',
      'HOUSEHOLD_LEDGER',
      'AGENTIC_WORKFORCE',
      'Airflow',
      'dbt',
      'Terraform',
      'Cortex',
      'MCP',
      'Monarch',
      'Gmail',
    ],
    stats: [
      { n: '6', label: 'prod databases' },
      { n: '3', label: 'MCP servers' },
      { n: '22', label: 'Airflow DAG files' },
      { n: '11', label: 'warehouses' },
      { n: '15', label: 'semantic views' },
      { n: '6', label: 'Cortex Search services' },
    ],
    intro:
      'This is the household data infrastructure I build and run: source feeds, Airflow workflows, dbt pipelines, a semantic layer, and the Snowflake warehouse those pipelines land in. OpenMetadata holds the glossary, Neo4j holds the knowledge graph, and GraphRAG reads that graph. Snowflake still has six production databases. HOUSEHOLD_LEDGER holds finance. MOONSHOTS holds the YouTube catalog for Moonshots by Peter Diamandis and Market Mondays by Earn Your Leisure. AGENTIC_WORKFORCE holds my AI agents and their chat history from Grokbot, Cursor and OpenAI. CONTROL holds shared procedures, queues and tests. HOUSEHOLD_HEALTH holds Epic MyChart records, loaded every Monday through SMART on FHIR R4. AUDIT holds add-only pipeline, security, CI/CD and app logs. Each database keeps its layers as schemas instead of splitting them into separate databases. Airflow runs every schedule, and Snowflake tasks are retired. Monarch, Gmail and Google Drive feed the ledger. Every bank account is set to send a Gmail alert for each transaction, so new charges show up early. YouTube feeds Moonshots. Grok bots and Cursor never get an open warehouse login: they connect through MCP servers that only expose semantic views, Cortex Search services and approved procedures.',
  },
  tiles: [
    {
      id: 'openmetadata',
      n: '11',
      title: 'OpenMetadata & Business Glossary',
      svg: 'openmetadata',
      body:
        'OpenMetadata 2.1 is the governed metadata layer AI agents can trust. The example ontology classes and predicates form a business glossary across the synthetic catalog, and agents read it through governed read-only MCP access that can look up terms and definitions but never write changes. OpenMetadata 2.1 holds the governed metadata foundation. One business glossary holds terms for every class and relationship in the example ontology. Classes such as Example Studio, Example Show and Example Topic name the kinds of things in the data, and predicates such as hosts and tagged name how they relate. The glossary is organized across the synthetic catalog. Domains group related terms by business area, so the vocabulary is organized the way the catalog is. Agents reach the glossary through governed read-only MCP access. They can look up terms and definitions, and writes are denied, so an agent can read the metadata but never change it. With one governed glossary, a term has one definition that people and agents can look up, instead of separate meanings spread across queries and reports.',
    },
    {
      id: 'knowledge',
      n: '12',
      title: 'Knowledge Graph',
      svg: 'knowledge',
      body:
        'The example ontology tables are projected into a Neo4j property graph that runs locally and maps business terms and how they relate. Agents traverse those relationships across several hops to answer multi-hop questions, grounding GraphRAG retrieval in governed business meaning instead of loose text matches. The example ontology tables hold classes of business terms, such as Example Studio, Example Show and Example Topic, and predicates, such as hosts and tagged, that record how those terms relate. Those tables are synced into a Neo4j property graph that runs locally, where each term becomes a node and each predicate becomes an edge between nodes. Because the relationships are stored as edges, a question can move from one term to the next across several hops instead of stopping at a single table join. Multi-hop traversals return the connected terms along those paths, which helps answer questions that depend on how terms relate rather than on one record alone. The graph is built for this kind of connected question, and it is also meant to ground GraphRAG retrieval in governed business meaning instead of loose text matches.',
    },
    {
      id: 'graphrag',
      n: '13',
      title: 'GraphRAG',
      svg: 'graphrag',
      lead:
        'GraphRAG answers natural-language questions over my local Neo4j graph. A question goes in, templated Cypher retrieves a one hop subgraph, and the model answers only from those rows, with a four step retrieval trace. The model switch is built to choose between local Qwen, Grok and OpenAI, and local Qwen runs the answers today.',
      body:
        'A natural-language question goes into GraphRAG, which runs locally against my Neo4j graph. Templated Cypher finds the terms the question names, and retrieval expands them by one hop to gather a subgraph of nodes and edges. The result rows from that subgraph are passed to the model, which answers only from those rows, so the answer stays tied to what the graph holds. The retrieval trace records four timed steps: the retrieved subgraph, the Cypher with its parameters, the result rows, and the model answer with the model name. The model switch is built to choose between local Qwen, Grok and OpenAI, and local Qwen runs the answers today. Choosing a provider that is not set up stops with an error instead of quietly switching to another model. Every query is read-only: a write guard rejects changes to the graph, and only approved labels are queried.',
    },
    {
      id: 'chatui',
      n: '14',
      title: 'Chat UI',
      svg: 'chatui',
      lead:
        'The Chat UI is the Knowledge Graph Explorer, opened as an on-page pop-up. I type a question into the Ask the graph box, press Run trace, and read four trace cards from the retrieved subgraph to the model answer. I pick the model in the switch. It runs locally today, with local Qwen answering.',
      body:
        'The Chat UI gives the GraphRAG workflow a place to be used. The card opens the Knowledge Graph Explorer as an on-page pop-up, with no links out from the portfolio. In the Ask the graph box I type a natural-language question and press Run trace. While the trace runs, the Explorer shows its progress through the four steps. When it finishes, four trace cards show the retrieved subgraph, the Cypher with its parameters, the result rows, and the model answer with the model name, each with its timing. The model switch lets me pick the model before a run. It runs locally today, with local Qwen answering, and picking Grok or OpenAI, which are not set up, stops with a message instead of quietly switching models. Because every query is read-only, using the Chat UI never changes the graph.',
    },
    {
      id: 'orchestration',
      n: '17',
      title: 'Agent orchestration',
      svg: 'orchestration',
      lead:
        'Open SKILL.md domain skills load on Cursor, Grok Bot, and other platforms. One desk label lookup in Snowflake returns the profile, rules, skills, roles, allowed and denied actions, and routines. Hard role limits stay in force. The repo stays the source, and Snowflake is kept in step.',
      body:
        'Each domain skill is an open SKILL.md file with the steps, allowed roles, and hard limits a runtime needs. Cursor, Grok Bot, and other platforms can load the same pack. Shared operating rules load first, then the desk map names which skills that desk owns or uses. Snowflake keeps a desk label index in step with the repo. One lookup returns the desk profile, standing rules, mapped skills, roles, allowed and denied actions, and routines. The role to action map records what a role may do and what it must not, including ledger writes, email send, and privilege changes. Cursor Project orchestration assigns the work from that pack. The repository remains the source of truth.',
    },
    {
      id: 'workflow',
      n: '2',
      title: 'Ship path: one trunk, a release path per platform',
      svg: 'workflow',
      body:
        'Every change follows the same trunk: a branch, a pull request, the required checks, then a merge that only lands code. After that, each platform has its own way to production. Snowflake infrastructure changes through Terraform. The plan runs on the pull request with a guard that fails on any delete, and the apply is a manual run against production after my explicit go. dbt checks run on DuckDB and in a temporary per-PR schema, and the models run in production from Airflow’s 06:00 ET chain. Airflow cuts a release tag after its tests pass, and a person pulls that tag onto the Airflow host, which swaps back on its own if anything fails to import. The websites I manage ship through the same trunk, and the one shown here, the MyOrgLab public site, deploys only from a manual dispatch with a required reviewer. Pick a platform chip to see its full flow.',
    },
    {
      id: 'pipes',
      choices: [
        { t: 'Local OCR instead of Cortex', d: 'doc_extract reads text with pypdf, then Tesseract, so reading a document never spends Cortex credits.' },
        { t: 'One morning load window', d: 'INGEST_WH wakes once at 07:15 ET for every feed and suspends when the window ends, instead of waking for each feed.' },
      ],
      n: '3',
      title: 'Source feeds into the data platform',
      svg: 'pipes',
      body:
        'Each feed lands in its own product database, not a shared dump. Morning ingest runs once at 07:15 ET on INGEST_WH. Monarch and email load every day. YouTube loads on Mondays and then starts the sync for Moonshots by Peter Diamandis and Market Mondays by Earn Your Leisure. Epic MyChart loads on Mondays in the same window. Monarch comes in through EAI_MONARCH. Every bank account is set to send a Gmail alert for each transaction; those emails come in through EAI_GMAIL, get classified, and are matched to transactions by reconcile_pending. drive_poll picks up new Google Drive documents at the same minute without waking a warehouse, then doc_extract reads the text with pypdf and local Tesseract instead of Cortex OCR. Chat history from Grokbot, Cursor and OpenAI lands in AGENTIC_WORKFORCE through a daily capture and a nightly chat backup. Epic MyChart SMART on FHIR R4 records land in HOUSEHOLD_HEALTH, whose database, schemas, roles and grants are managed in Terraform. Every feed follows the same shape: extract and land, transform with dbt, then test. There is no S3 or Snowpipe path; that design was dropped.',
    },
    {
      id: 'airflow',
      choices: [
        { t: 'Airflow instead of Snowflake tasks', d: 'Scheduling runs as Airflow DAGs instead of Snowflake tasks, which keeps warehouse time down.' },
        { t: 'Drive polling on the load window', d: 'drive_poll runs on the 07:15 ET window, so new documents share the one INGEST_WH wake instead of starting their own.' },
      ],
      n: '4',
      title: 'Airflow: the production DAGs',
      svg: 'airflow',
      body:
        'Airflow runs every production schedule, and Snowflake tasks are retired. Of 22 DAG files, 19 run in production and 3 are dev twins with no schedule. Four schedules start the day. At 06:00 ET ledger_dbt_daily builds the ledger models on LEDGER_WH, then runs hr_dbt_daily and agentic_workforce_dbt_daily and waits for each, so all three share one warehouse window. At 07:15 ET pipeline_load_window wakes INGEST_WH once and runs the Gmail, Monarch and, on Mondays, Epic MyChart and Earn Your Leisure loads back to back before suspending it, then starts moonshots_yt_sync_daily on Mondays. monarch_load, ledger_email_alerts, epic_fhir_load_manual and moonshots_eyl_sync also stay as DAGs for on-demand runs. Also at 07:15 ET, drive_poll checks Google Drive. drive_poll has no Snowflake connection. It asks the Drive Changes API for everything since a saved page token, keeps PDFs and images in the watched snowflake_docs folders, and skips Google-native files. If nothing changed, it moves the token and stops, so an empty poll costs no warehouse time. If files changed, it starts doc_extract with their IDs and checksums, and moves the token only after that trigger succeeds, so a failed or missed run picks up the same changes next time. doc_extract downloads the files, reads the PDF text layer or runs Tesseract inside Airflow, and loads the text through two owner\'s-rights procedures on INGEST_WH. Two Airflow checks run without a warehouse: nightly_app_backup at 19:33 ET and pc_usage_check three times on weekdays. platform_smoke, moonshots_transcript_backfill and ledger_email_pull_poll run only by hand. Code reaches the scheduler only from a tagged release that a person pulls onto the Airflow host.',
    },
    {
      id: 'dbt',
      n: '5',
      title: 'dbt: layers, semantic views, and what starts them',
      svg: 'dbt',
      body:
        'RAW holds data exactly as it landed. CORE holds clean business objects and is often written in the same step as RAW. dbt builds 59 models across staging, marts and ANALYTICS on top of CORE, and the 15 semantic views sit on ANALYTICS as the semantic layer that analysts, MCP tools, and the ontology read. Three things start a dbt run. The schedule: at 06:00 ET, ledger_dbt_daily runs dbt on LEDGER_WH, then triggers hr_dbt_daily and agentic_workforce_dbt_daily and waits for both, so everything fits in one LEDGER_WH window. GitHub: every pull request builds the project on DuckDB and in a temporary per-PR schema, and a merge to main publishes the production manifest so later pull requests only build what changed. Manual runs: dev copies target hl_dev and the *_DEV databases and never run on a schedule. The databases, schemas and warehouse dbt builds into come from Terraform, which has its own block.',
    },
    {
      id: 'terraform',
      n: '6',
      title: 'Terraform: platform infrastructure and recovery',
      svg: 'terraform',
      body:
        'Terraform in infra/terraform/snowflake owns the shape of the Snowflake account: databases, schemas, roles and grants, warehouses, resource monitors and policies. That includes HOUSEHOLD_HEALTH in household_health.tf: the database, its schemas, roles and grants, and the RAW and CTRL tables that the Monday Epic MyChart load writes to. Procedures and tasks stay with the loaders that run them. Dev and prod share one state, so a single plan shows both. Every pull request runs static checks and a read-only plan, and a guard fails the job if the plan would delete or replace anything. Merging lands code only; a manual run on main re-plans, re-runs the guard and applies after my explicit go. A nightly plan opens an issue when the account drifts from the code. Recovery has three layers: the state lives in an S3 backend with versioning and a lock table, Snowflake Time Travel and UNDROP bring back dropped or changed objects, and every apply re-plans first, so a bad change is reverted by applying the previous code.',
    },
    {
      id: 'domains',
      n: '6',
      title: 'Databases: columns, tables, modeling',
      svg: 'erd',
      body:
        'Six production databases. HOUSEHOLD_LEDGER, MOONSHOTS, AGENTIC_WORKFORCE and CONTROL each have a *_DEV twin with the same schemas, tables and columns. Open a database below to see its schemas, example tables and grain. HOUSEHOLD_LEDGER has PUBLIC, RAW, CORE, CTRL, ANALYTICS and AI, plus temporary STAGING and INTERMEDIATE schemas. MOONSHOTS has RAW, CORE, CTRL and AI. AGENTIC_WORKFORCE has AGENTS, CONVERSATIONS, GRAPH and CAPTURE, plus STAGING, INTERMEDIATE, ANALYTICS, AI, TRANSFORM and SECURITY. It is where chat history from Grokbot, Cursor and OpenAI collects, through a daily capture and a nightly chat backup, before agentic_workforce_dbt_daily builds ANALYTICS. CONTROL has PROC, QUEUE, STAGE, FLAGS, TASKS, MCP, SECURITY and TESTS. HOUSEHOLD_HEALTH is the Epic MyChart database, with RAW, STAGING, CORE and CTRL, kept apart so no ledger, Moonshots or agent role reaches health data through inheritance. AUDIT is the add-only log database, with PIPELINE, SECURITY, CICD and APP. In every database, a RAW row is one landed payload, a CORE row is one business object, and ANALYTICS holds reporting tables and semantic views.',
      databases: [
        {
          id: 'ledger',
          name: 'HOUSEHOLD_LEDGER',
          status: 'Production',
          oneLine: 'Finance ledger from Monarch, Gmail and Google Drive Docs',
          schemas: ['PUBLIC', 'RAW', 'CORE', 'CTRL', 'ANALYTICS', 'AI', 'STAGING', 'INTERMEDIATE'],
          detail:
            'Landing and conformed finance data. CTRL hosts MCP_HOUSEHOLD_LEDGER_GROK and MCP_HOUSEHOLD_LEDGER. ANALYTICS holds reporting grain and the 15 semantic views; Cortex Search CS_DOCUMENTS, CS_EMAIL_MESSAGES, CS_GAPS_IDEA, CS_PARSE_REVIEW sit on ledger text. Example path: DOCUMENTS_RAW → DOCUMENTS → FACT_DOCUMENT_STANDING → SV_DOCUMENT_STANDING / CS_DOCUMENTS.',
          objects: [
            { layer: 'RAW', name: 'DOCUMENTS_RAW', note: 'One landed file / payload' },
            { layer: 'CORE', name: 'DOCUMENTS', note: 'One business document' },
            { layer: 'ANALYTICS', name: 'FACT_DOCUMENT_STANDING', note: 'Reporting grain' },
            { layer: 'Catalog', name: 'semantic views / Cortex Search services', note: 'Analyst + Search' },
          ],
        },
        {
          id: 'moonshots',
          name: 'MOONSHOTS',
          status: 'Production',
          oneLine: 'YouTube catalog for Moonshots by Peter Diamandis and Market Mondays by Earn Your Leisure',
          schemas: ['RAW', 'CORE', 'CTRL', 'AI'],
          detail:
            'YouTube domain for Moonshots by Peter Diamandis and Market Mondays by Earn Your Leisure, shortened to EYL. Monday pipeline_load_window triggers moonshots_yt_sync_daily after the INGEST_WH work; EYL captions write in that window. CTRL hosts MCP_MOONSHOTS for Cynthia (Moonshot and architecture advisory). CS_TRANSCRIPTS and CS_VIDEOS are the Moonshots Cortex Search services. Phase 5 added ANALYTICS views over CORE for reporting reads.',
          objects: [
            { layer: 'Scheduler', name: 'moonshots_yt_sync_daily', note: 'Monday window trigger' },
            { layer: 'Scheduler', name: 'moonshots_eyl_sync', note: 'Monday window step' },
            { layer: 'CTRL', name: 'MCP_MOONSHOTS', note: 'YouTube MCP catalog' },
            { layer: 'Search', name: 'CS_TRANSCRIPTS / CS_VIDEOS', note: 'Cortex Search' },
          ],
        },
        {
          id: 'workforce',
          name: 'AGENTIC_WORKFORCE',
          status: 'Production',
          oneLine: 'Grokbot, Cursor and OpenAI chat history, with agents, conversations, graph and capture',
          schemas: [
            'AGENTS',
            'CONVERSATIONS',
            'GRAPH',
            'CAPTURE',
            'STAGING',
            'INTERMEDIATE',
            'ANALYTICS',
            'AI',
            'TRANSFORM',
            'SECURITY',
          ],
          detail:
            'Where Grokbot, Cursor and OpenAI chat history accumulates. A daily capture routine MERGEs agents, conversations, graph, and capture tables. A nightly chat backup MERGEs RAW.CHAT_MESSAGES as SVC_BOX_PIPELINE under R_PIPELINE. agentic_workforce_dbt_daily builds tag:agentic_workforce into AGENTIC_WORKFORCE.ANALYTICS, with AGENTIC_WORKFORCE_DEV as its dev twin. It has no cron of its own and starts after hr_dbt_daily in the 06:00 ledger_dbt_daily chain. Desk marts for the Desks app are still queued and not counted as shipped.',
          objects: [
            { layer: 'Capture', name: 'AGENTS / CONVERSATIONS / GRAPH', note: 'Daily MERGE' },
            { layer: 'Landing', name: 'RAW.CHAT_MESSAGES', note: 'Nightly backup of Grokbot, Cursor and OpenAI chats' },
            { layer: 'dbt', name: 'agentic_workforce_dbt_daily', note: '→ ANALYTICS · 06:00 chain' },
            { layer: 'Planned', name: 'AW desk marts', note: 'Queued, not prod' },
          ],
        },
        {
          id: 'control',
          name: 'CONTROL',
          status: 'Production',
          oneLine: 'Shared control plane for procs, queues, MCP and tests',
          schemas: ['PROC', 'QUEUE', 'STAGE', 'FLAGS', 'TASKS', 'MCP', 'SECURITY', 'TESTS'],
          detail:
            'Cross-product control database. Procedures, queues, stages, feature flags, retired Snowflake tasks inventory, MCP registration, security objects, and test-result tables used by the test-results dashboard. It is not a customer domain database. It is the ops and governance plane for the account.',
          objects: [
            { layer: 'PROC', name: 'Pipeline procedures', note: 'Loader-owned' },
            { layer: 'QUEUE / STAGE', name: 'Work queues + stages', note: 'Ingest support' },
            { layer: 'MCP', name: 'Server registration', note: 'Catalog bind' },
            { layer: 'TESTS', name: 'Test-result tables', note: 'Dashboard reads' },
          ],
        },
        {
          id: 'health',
          name: 'HOUSEHOLD_HEALTH',
          status: 'Production',
          oneLine: 'Epic MyChart FHIR R4 · Terraform-managed · weekly load',
          schemas: ['RAW', 'STAGING', 'CORE', 'CTRL'],
          detail:
            'Production healthcare database on the same product-database pattern as the ledger. Terraform in household_health.tf owns the database, its schemas, roles, grants, RAW.FHIR_RESOURCES and the CTRL run log. SMART on FHIR R4 from Epic MyChart uses a registered patient app, a hosted OAuth callback, and refresh tokens kept in SSM. Every Monday the epic_fhir step of pipeline_load_window pulls each connected org, lands the resources in one PUT and COPY, runs dbt for the health models, and runs watchers that email counts only. epic_fhir_load_manual runs the same path on demand. Patient values never appear on this site.',
          objects: [
            { layer: 'Auth', name: 'SMART app, hosted callback, SSM tokens', note: 'Epic app 64675' },
            { layer: 'Scheduler', name: 'pipeline_load_window, Mondays', note: 'Production step, plus an on-demand rerun' },
            { layer: 'Stage', name: 'RAW.FHIR_LAND_STAGE', note: 'One PUT and COPY per load' },
            { layer: 'RAW', name: 'RAW.FHIR_RESOURCES', note: 'Terraform-managed · dbt builds STAGING and CORE' },
          ],
        },
        {
          id: 'audit',
          name: 'AUDIT',
          status: 'Production',
          oneLine: 'Add-only audit logs for pipeline, security, CI/CD and app events',
          schemas: ['PIPELINE', 'SECURITY', 'CICD', 'APP'],
          detail:
            'Add-only audit database. Writers get schema-scoped write roles rather than broad database write. R_AUDIT_OWNER owns it, and no person holds that role. R_AUDIT_READ is for reviews. Pipeline, security, CI/CD and app events land here so the product databases stay the operating grain.',
          objects: [
            { layer: 'PIPELINE', name: 'pipeline and gate logs', note: 'Add-only' },
            { layer: 'SECURITY', name: 'security events', note: 'Add-only' },
            { layer: 'CICD', name: 'CI/CD records', note: 'Add-only' },
            { layer: 'APP', name: 'app alerts', note: 'Add-only' },
          ],
        },
      ],
    },
    {
      id: 'mcp',
      n: '7',
      title: 'MCP servers, agents, and tools',
      svg: 'mcp',
      body:
        'Three MCP servers connect agents to 89 tools: 46 on MCP_HOUSEHOLD_LEDGER, 26 on MCP_HOUSEHOLD_LEDGER_GROK and 17 on MCP_MOONSHOTS. MCP_HOUSEHOLD_LEDGER_GROK is the read server that Grok desks use. It gives household_finance_agent and ledger_ops_agent analyst tools on the 15 semantic views, search over CS_DOCUMENTS, CS_EMAIL_MESSAGES, CS_GAPS_IDEA and CS_PARSE_REVIEW, and document listing and download. MCP_HOUSEHOLD_LEDGER is the write server that Cursor and Eta (Household COO) use. It has the same reads plus approved procedures for Monarch updates, ledger changes, the Gmail and document pipelines, reconciliation, analytics rebuilds, freshness checks and metal prices. MCP_MOONSHOTS is a separate YouTube server for Cynthia (Moonshot and architecture advisory), with video and channel lookups, transcript and video search over CS_TRANSCRIPTS and CS_VIDEOS, sync status, and sync and embedding jobs. Two Cortex agents, AGENT_HOUSEHOLD_FINANCE and AGENT_LEDGER_OPS, sit behind the ledger servers on the same certified data. Clients sign in with a Snowflake access token under the MCP_LEDGER_CLIENT role, and a read client never gets write tools.',
      rows: [
        {
          name: 'MCP_HOUSEHOLD_LEDGER_GROK',
          role: 'Read server for the Grok desks. Agents: household_finance_agent, ledger_ops_agent. Tools: analyst_* on the 15 semantic views, search_* on 4 Cortex Search services, document stage list and download.',
          status: 'Read only',
        },
        {
          name: 'MCP_HOUSEHOLD_LEDGER',
          role: 'Write server for Cursor and Eta (Household COO). Same read families plus proc_monarch_*, proc_ledger_mutate, proc_gmail_ingest, proc_email_pipeline, proc_reconcile_pending, document land/extract/jobs, proc_rebuild_analytics, freshness / QA, proc_metal_spot.',
          status: 'Read + write',
        },
        {
          name: 'MCP_MOONSHOTS',
          role: 'YouTube server for Cynthia (Moonshot and architecture advisory). Catalog get and list, transcript and video search by keyword, semantic match or Cortex Search, sync status, and sync, embed and search refresh jobs. No household money.',
          status: 'Domain MCP',
        },
      ],
    },
    {
      id: 'security',
      choices: [
        { t: 'Batch warehouse work', d: 'Every desk follows one standard: wake a warehouse once for a batch of work, skip row-by-row inserts, and tag every query.' },
        { t: 'A separate warehouse for bot questions', d: 'Grok service users default to GROK_WH under its own RM_GROK monitor, so a question from a bot never wakes the ledger warehouse.' },
        { t: 'CI results in one insert', d: 'CI test results are written in one INSERT per run instead of one per test.' },
        { t: 'One ledger warehouse', d: 'LEDGER_WH is not split into a second warehouse yet, so ledger work still wakes and bills a single warehouse.' },
      ],
      n: '8',
      title: 'Roles, warehouses & cost',
      svg: 'security',
      body:
        'Each kind of work gets its own warehouse, so cost stays easy to see and easy to cap. Eleven warehouses run today. LEDGER_WH runs the morning dbt builds for R_PIPELINE. INGEST_WH wakes once at 07:15 ET for the Airflow loads under R_PC_PIPELINE, and YT_SYNC_WH runs the YouTube sync under the same role. GROK_WH is the default for the Grok bots, so a question from a bot never wakes the ledger warehouse, and ADHOC_WH holds my own ad-hoc queries. CI_WH takes test results from GitHub Actions, TF_WH runs Terraform, and DEV_MIGRATION_WH serves the dev twins only. DBT_CI_WH runs pull-request dbt builds, LEDGER_RO_XS_WH is the extra-small warehouse for ledger read tools, and WH_AGENTIC_WORKFORCE serves the agentic workforce desks. Production warehouses sleep within a minute of going idle, and named resource monitors cap the warehouses that have them. Account-wide caps sit on top: an account monitor over every warehouse, a root budget, a Cortex AI budget that cuts off agent access at 100%, and a budget on the ingest search services. Monitors only cap warehouse compute, so the budgets are what hold serverless Cortex. People and bots reach data through MCP servers, never an open warehouse login. The table lists every role and what it is for.',
    },
    {
      id: 'infra',
      n: '9',
      title: 'Security & infrastructure',
      svg: 'infra',
      body:
        'Every connection into Snowflake leaves through one WireGuard tunnel on a small Lightsail server, so the account only has to trust a single static address. I am the only person with a password login, and it requires MFA. Airflow signs in with a key pair, the Grok bots use access tokens locked to one role, and a key-only break-glass user covers the day the tunnel is down. Going out, four external access integrations each pair a host allow list with the secrets that call needs, so a procedure can reach Monarch, Gmail, YouTube or a price feed and nothing else. Secrets live in Snowflake, AWS Secrets Manager and encrypted Airflow connections, never in code. Runtime credentials live in AWS Secrets Manager, and Snowflake key pairs rotate automatically with a 90-day credential life. A daily check watches for a changed address, blocked logins and any break-glass use.',
    },
    {
      id: 'grokbot',
      n: '10',
      title: 'Grokbot architecture, agents per MCP',
      svg: 'grokbot',
      body:
        'This shows who talks to the household data and through which door. Stephen (Household CFO) and the Grok finance desks use the read server, MCP_HOUSEHOLD_LEDGER_GROK, for spending, cash flow, balances and document search, and Stephen is the only one who answers money questions. Eta (Household COO) reads too, and she uses the write server, MCP_HOUSEHOLD_LEDGER, when she relays Michael’s go for a change. Cursor uses the write server for ledger and Monarch changes, pipeline runs and rebuilds. Cynthia (Moonshot advisory) uses MCP_MOONSHOTS for the YouTube catalog and transcript search. Behind the ledger servers, two Cortex agents answer from 15 semantic views and 6 Cortex Search services.',
    },
    {
      id: 'webbuilds',
      n: '18',
      title: 'Web and application builds',
      svg: 'webbuilds',
      stats: [
        { n: '2', label: 'public sites' },
        { n: '2', label: 'staging hosts' },
        { n: '2', label: 'prod gates' },
      ],
      lead:
        'Financial services firm and consultancy site. Delivery: checks, staging, manual gate. Caveats: staging WAF off.',
      body:
        'Two public sites: a financial services firm site and a data and AI consultancy site. Route 53 aliases point at CloudFront. Staging certificates are requested in ACM with DNS validation in the existing public zones. Staging distributions use managed caching, HTTPS redirect, and a viewer request function. The financial services staging distribution also sends a noindex header and maps missing client routes back to the app page. The consultancy staging distribution sends a noindex header policy and a dedicated not found page. The consultancy repo also holds a production security header policy that is attached outside Terraform. Release buckets have versioning, public access blocks, origin access control, and lifecycle rules that expire old versions after 30 days. The financial services release bucket also uses SSE-S3 encryption. The consultancy Terraform leaves bucket default encryption unmanaged, and the consultancy production site bucket still allows public reads until the origin migrate finishes. GitHub Actions assumes OIDC roles. Release pointers live in SSM Parameter Store. Contact API secrets are injected by App Runner. Financial services docs name Secrets Manager for those secrets, plus an SSM Turnstile secret. Consultancy production config names SSM, and Secrets Manager is only a local fallback. The contact APIs write form and subscriber records to DynamoDB and send mail through Amazon SES. The consultancy stack also keeps an account monthly budget. Terraform for that stack plans on the pull request and applies only after a manual infra approval. The financial services Terraform is applied by hand. Contact APIs are Flask apps. Deploy scripts push images to ECR, and App Runner serves the API. Those scripts sit outside the static site workflows. Caveats: a Fargate task definition remains in the consultancy repo, and no workflow deploys it. Staging Terraform leaves WAF off. Pull request checks stay on GitHub runners, with staging as the preview host. Production CloudFront stays outside these Terraform stacks. A legacy S3 sync path remains in both repos. App Runner is the documented API host, and an older financial services script still deploys the API to EC2. These stacks define a production App Runner path only. A financial services RDS update script remains, while the live contact API writes DynamoDB. A newsletter Lambda source file remains, with no deploy workflow. Consultancy careers routes remain in source and are not registered. No CloudWatch alarm resources are defined in these Terraform stacks. Cloudflare is the contact form bot check. The site edge is CloudFront. These two stacks are public sites and their contact APIs. No separate private customer web application is in either repo.',
    },
  ],
}

// Diagram labels use the same real object names. Layer label strings are consumed by architectureSvg.js - keep Clients / MCP servers / Cortex / Catalogs / Snowflake.
export const DIAG = {
  lead: {
    title:
      'Lead diagram: agents through MCP_HOUSEHOLD_LEDGER_GROK and MCP_HOUSEHOLD_LEDGER into semantic views / Cortex Search services and HOUSEHOLD_LEDGER schemas',
    layers: [
      {
        label: 'Clients',
        nodes: [
          { t: 'Grok bots / read clients', s: 'MCP_HOUSEHOLD_LEDGER_GROK' },
          { t: 'Cursor / write client', s: 'MCP_HOUSEHOLD_LEDGER' },
        ],
      },
      {
        label: 'MCP servers',
        nodes: [
          { t: 'MCP_HOUSEHOLD_LEDGER_GROK', s: 'read catalog, no write tools', e: 1 },
          { t: 'MCP_HOUSEHOLD_LEDGER', s: 'read tools + mutate / pipeline procs', e: 1 },
        ],
      },
      {
        label: 'Cortex',
        nodes: [
          { t: 'AGENT_HOUSEHOLD_FINANCE' },
          { t: 'Analyst', s: 'text to SQL on semantic views' },
          { t: 'Search', s: 'Cortex Search services' },
        ],
      },
      {
        label: 'Catalogs',
        nodes: [
          { t: 'semantic views', e: 1 },
          { t: 'Cortex Search services', e: 1 },
        ],
      },
      {
        label: 'Snowflake',
        nodes: [
          { t: 'ANALYTICS', s: 'one reporting grain' },
          { t: 'CORE', s: 'one business object' },
        ],
      },
    ],
    edges: [
      [0, 0, 1, 0],
      [0, 1, 1, 1],
      [1, 0, 2, 0],
      [1, 0, 2, 1],
      [1, 0, 2, 2],
      [2, 0, 3, 0],
      [2, 0, 3, 1],
      [2, 1, 3, 0],
      [2, 2, 3, 1],
      [3, 0, 4, 0],
      [3, 1, 4, 1],
      [1, 1, 4, 1],
    ],
  },
  pipes: {
    title: 'Platform flow: Monarch, Gmail, Drive through Airflow into HOUSEHOLD_LEDGER',
    layers: [
      {
        label: 'Sources',
        nodes: [{ t: 'Monarch GraphQL' }, { t: 'Gmail · EAI_GMAIL' }, { t: 'Google Drive Docs' }],
      },
      {
        label: 'Extract and land',
        nodes: [
          {
            t: 'Airflow',
            s: 'production scheduler on pinned releases',
            e: 1,
          },
          {
            t: 'doc_extract',
            s: 'pypdf then Tesseract; no Cortex OCR',
          },
        ],
      },
      {
        label: 'Snowflake',
        nodes: [{ t: 'RAW' }, { t: 'CORE' }],
      },
      {
        label: 'Transform',
        nodes: [{ t: 'dbt / procedures', e: 1 }],
      },
      {
        label: 'Test',
        nodes: [{ t: 'Tests / QA procs' }],
      },
      {
        label: 'Serve',
        nodes: [{ t: 'ANALYTICS + semantic views' }, { t: 'MCP servers', e: 1 }],
      },
    ],
    edges: [
      [0, 0, 1, 0],
      [0, 1, 1, 0],
      [0, 2, 1, 1],
      [1, 0, 2, 0],
      [1, 0, 2, 1],
      [1, 1, 2, 0],
      [2, 0, 3, 0],
      [2, 1, 3, 0],
      [3, 0, 4, 0],
      [4, 0, 5, 0],
      [4, 0, 5, 1],
    ],
  },
  security: {
    title: 'Warehouses by job, with the roles that use them and how each stops spending',
    lanes: [
      { group: 'Production pipelines', wh: { t: 'LEDGER_WH', s: 'ledger and dbt work', logo: 'snowflake', hero: true }, who: { t: 'Airflow · R_PIPELINE', s: 'ledger_dbt_daily at 06:00 ET, then the HR and agentic dbt builds', logo: 'dbt' }, stop: { t: 'Sleeps after 60s', pills: [{ t: 'LEDGER_WH_MONITOR', k: 'ok' }, { t: '30 credits', k: 'plain' }, { t: 'suspend 100%', k: 'red' }, { t: 'hard stop 110%', k: 'red' }] } },
      { group: 'Production pipelines', wh: { t: 'INGEST_WH', s: 'morning loads', logo: 'snowflake', hero: true }, who: { t: 'Airflow · R_PC_PIPELINE', s: 'one 07:15 ET window for email, Monarch and documents', logo: 'airflow' }, stop: { t: 'Sleeps after 60s', pills: [{ t: 'INGEST_MONITOR', k: 'ok' }, { t: 'notify 50/75/90', k: 'plain' }] } },
      { group: 'Production pipelines', wh: { t: 'YT_SYNC_WH', s: 'YouTube sync', logo: 'snowflake' }, who: { t: 'Airflow · R_PC_PIPELINE', s: 'moonshots_yt_sync_daily and transcript embeddings', logo: 'youtube' }, stop: { t: 'Sleeps after 60s', pills: [{ t: 'YT_SYNC_MONITOR', k: 'ok' }, { t: '2 credits', k: 'plain' }, { t: 'suspend 100%', k: 'red' }, { t: 'hard stop 110%', k: 'red' }] } },
      { group: 'Agents and people', wh: { t: 'GROK_WH', s: 'bot questions', logo: 'snowflake' }, who: { t: 'Grok bots · SVC_GROK_*', s: 'read, write and YouTube connectors, plus the test-results reader', logo: 'grokbot' }, stop: { t: 'Sleeps after 60s', pills: [{ t: 'RM_GROK', k: 'ok' }, { t: '2 credits', k: 'plain' }] } },
      { group: 'Agents and people', wh: { t: 'ADHOC_WH', s: 'ad-hoc admin queries', logo: 'snowflake' }, who: { t: 'Michael · admin sign-in', s: 'his default warehouse for ad-hoc work, kept apart from production', logo: 'person' }, stop: { t: 'Sleeps after 60s', pills: [{ t: 'RM_ADHOC', k: 'ok' }, { t: '5 credits', k: 'plain' }, { t: 'suspend 100%', k: 'red' }] } },
      { group: 'Platform', wh: { t: 'CI_WH', s: 'CI test results', logo: 'snowflake' }, who: { t: 'GitHub Actions · R_TEST_RESULTS_WRITE', s: 'JUnit push, batched to one wake per CI burst', logo: 'github' }, stop: { t: 'Own monitor', pills: [{ t: 'RM_CI', k: 'ok' }, { t: '1 credit', k: 'plain' }] } },
      { group: 'Platform', wh: { t: 'TF_WH', s: 'Terraform plans and applies', logo: 'snowflake' }, who: { t: 'Terraform · R_TF_ADMIN', s: 'tf-snowflake plan and apply sessions', logo: 'terraform' }, stop: { t: 'Own monitor', pills: [{ t: 'RM_TF', k: 'ok' }, { t: '3 credits', k: 'plain' }] } },
      { group: 'Dev', wh: { t: 'DEV_MIGRATION_WH', s: 'dev pipelines', logo: 'snowflake' }, who: { t: 'Airflow dev DAGs · R_DEV_PIPELINE', s: 'the *_DEV databases only; production jobs refuse this warehouse', logo: 'airflow' }, stop: { t: 'Own monitor', pills: [{ t: 'RM_DEV_MIGRATION', k: 'ok' }, { t: '8 credits', k: 'plain' }, { t: 'suspend 100%', k: 'red' }, { t: 'hard stop 110%', k: 'red' }] } },
      { group: 'Platform', wh: { t: 'DBT_CI_WH', s: 'pull-request dbt builds', logo: 'snowflake' }, who: { t: 'GitHub Actions · R_DBT_CI', s: 'temporary per-PR schemas, never production', logo: 'github' }, stop: { t: 'Sleeps after 60s', pills: [{ t: 'auto-suspend 60s', k: 'plain' }] } },
      { group: 'Agents and people', wh: { t: 'LEDGER_RO_XS_WH', s: 'ledger read tools', logo: 'snowflake' }, who: { t: 'MCP read clients', s: 'extra-small warehouse for approved ledger read tools', logo: 'snowflake' }, stop: { t: 'Sleeps after 60s', pills: [{ t: 'auto-suspend 60s', k: 'plain' }] } },
      { group: 'Agents and people', wh: { t: 'WH_AGENTIC_WORKFORCE', s: 'agentic workforce desks', logo: 'snowflake' }, who: { t: 'Desks sync and app', s: 'AGENTIC_WORKFORCE.CORE only', logo: 'snowflake' }, stop: { t: 'Sleeps after 60s', pills: [{ t: 'auto-suspend 60s', k: 'plain' }] } },
    ],
    caps: [
      { t: 'Account monitor', s: '50 credits a month across every warehouse, suspends at 100%', pills: [{ t: 'ACCOUNT_MONITOR_40', k: 'ok' }] },
      { t: 'Root budget', s: '70 credits a month, with an email at 90%', pills: [{ t: 'ACCOUNT_ROOT_BUDGET', k: 'gate' }] },
      { t: 'Cortex AI budget', s: '20 credits, then agent access to Cortex is revoked', pills: [{ t: 'BUDGET_CORTEX_AI_20', k: 'gate' }] },
      { t: 'Ingest budget', s: 'a limit of 5 on the ingest Cortex Search services', pills: [{ t: 'BUDGET_INGEST_10USD', k: 'gate' }] },
    ],
    note: 'Credit figures are monthly quotas. Warehouse monitors cap compute only, and serverless Cortex (search, embeddings, agents) is held by the budgets on top.',
    roles: [
      { group: 'Pipelines', items: [
        ['R_PIPELINE', 'Airflow pipelines: loads and the 06:00 ET dbt chain', 'LEDGER_WH'],
        ['R_PC_PIPELINE', 'Airflow loads: the 07:15 ET window and YouTube sync', 'INGEST_WH, YT_SYNC_WH'],
      ] },
      { group: 'Owners', items: [
        ['LEDGER_OWNER', 'Owns the household ledger tables', 'LEDGER_WH'],
        ['MOONSHOTS_OWNER', 'Owns the YouTube research tables', 'LEDGER_WH'],
        ['R_CTRL_OWNER', 'Owns control procedures and tasks; no person holds it', 'Not set'],
      ] },
      { group: 'Bots and MCP', items: [
        ['R_GROK_LEDGER_RO', 'Grok read connector for Stephen and the finance desks', 'GROK_WH'],
        ['R_GROK_LEDGER_RW', 'Grok write connector for Eta', 'GROK_WH'],
        ['MCP_LEDGER_CLIENT', 'Signs in to the ledger MCP servers', 'LEDGER_WH'],
        ['MCP_MOONSHOTS_CLIENT', 'YouTube MCP connector used by Cynthia', 'GROK_WH'],
      ] },
      { group: 'Cortex', items: [
        ['R_CORTEX_GATE', 'The only role allowed to call Cortex AI', 'Not set'],
        ['R_AI_USER', 'Read-only analytics for MCP and agents, through the gate', 'Not set'],
        ['R_AI_ADMIN', 'Manages Cortex objects', 'Not set'],
        ['R_MOONSHOTS_AI_ADMIN', 'Manages the YouTube AI objects', 'Not set'],
      ] },
      { group: 'Builds and admin', items: [
        ['R_DBT_PROD', 'Production dbt builds into ANALYTICS', 'Not set'],
        ['R_DBT_CI', 'Pull-request dbt builds in temporary schemas', 'Not set'],
        ['R_TF_ADMIN', 'Applies Terraform changes', 'TF_WH'],
        ['R_SEC_ADMIN', 'Manages security policies', 'Not set'],
      ] },
      { group: 'Audit and readers', items: [
        ['R_AUDIT_OWNER', 'Owns the audit trail; no person holds it', 'Not set'],
        ['R_AUDIT_READ', 'Reads the audit trail for reviews', 'Not set'],
        ['R_TEST_RESULTS_READ', 'Reads CI test results', 'GROK_WH'],
        ['R_TEST_RESULTS_WRITE', 'Pushes CI test results from GitHub Actions', 'CI_WH'],
        ['R_AW_DESKS_READ', 'Reads agent workforce analytics', 'Not set'],
        ['R_EYL_SVC', 'Read-only service access', 'Not set'],
      ] },
      { group: 'Dev', items: [
        ['R_DEV_PIPELINE', 'Dev pipelines into the _DEV databases', 'DEV_MIGRATION_WH'],
        ['R_AW_DESKS_READ_DEV', 'Dev agent workforce analytics', 'DEV_MIGRATION_WH'],
        ['R_TEST_RESULTS_READ_DEV', 'Dev test results', 'Not set'],
      ] },
    ],
  },
  infra: {
    title: 'Security and infrastructure by layer: network, identity and MFA, secrets, outbound access and detection',
    layers: [
      { label: 'Network', cards: [
        { t: 'WireGuard tunnel', s: 'every connection leaves through it', hero: true },
        { t: 'Lightsail egress', s: 'one static address, in its own AWS account' },
        { t: 'Network policy', s: 'trusts the one tunnel address', pills: [{ t: 'NP_LEDGER_OPEN', k: 'ok' }] },
        { t: 'Break-glass policy', s: 'user-level, so it can never be locked out', pills: [{ t: 'NP_BREAKGLASS', k: 'ok' }] },
      ] },
      { label: 'Identity and MFA', cards: [
        { t: 'Michael', s: 'the only password login', pills: [{ t: 'password + MFA', k: 'gate' }] },
        { t: 'Airflow', s: 'refuses admin roles', pills: [{ t: 'key pair', k: 'ok' }] },
        { t: 'Grok bots', s: 'one token per service user', pills: [{ t: 'role-locked token', k: 'ok' }, { t: '90 days', k: 'plain' }] },
        { t: 'Break-glass admin', s: 'no password, no default warehouse', pills: [{ t: 'key only', k: 'ok' }] },
      ] },
      { label: 'Secrets', cards: [
        { t: 'Snowflake secrets', s: 'SECRET objects in CTRL' },
        { t: 'AWS Secrets Manager', s: 'runtime credentials · 90-day key rotation' },
        { t: 'Airflow connections', s: 'Fernet-encrypted' },
        { t: 'Terraform', s: 'no secrets in code' },
      ] },
      { label: 'Outbound access', cards: [
        { t: 'EAI_MONARCH', pills: [{ t: 'NR_MONARCH_API', k: 'blue' }, { t: 'SEC_MONARCH_TOKEN', k: 'plain' }] },
        { t: 'EAI_GMAIL', pills: [{ t: 'NR_GMAIL_API', k: 'blue' }, { t: '4 secrets', k: 'plain' }] },
        { t: 'EAI_MOONSHOTS_YOUTUBE', pills: [{ t: 'NR_YOUTUBE_API', k: 'blue' }, { t: '2 secrets', k: 'plain' }] },
        { t: 'EAI_MARKET_DATA', pills: [{ t: 'NR_MARKET_DATA', k: 'blue' }, { t: 'no secret', k: 'plain' }] },
      ] },
      { label: 'Detection', cards: [
        { t: 'np_public_ip_check', s: 'flags a changed public address', pills: [{ t: '07:15 ET', k: 'plain' }] },
        { t: 'np_login_watch', s: 'blocked logins and any break-glass login', pills: [{ t: 'alerts', k: 'red' }] },
        { t: 'Dev twin', s: 'EAI_GMAIL_DEV, outbound procedures off' },
        { t: 'Rejected', s: 'an Airflow job editing the allow list, since it needs an admin key on the host' },
      ] },
    ],
  },
  stack: {
    title: 'Stack diagram',
    layers: [
      { label: 'Agent interface', nodes: [{ t: 'MCP in CTRL', e: 1 }] },
      { label: 'Transform', nodes: [{ t: 'dbt', s: 'hl_prod / hl_dev' }] },
      {
        label: 'Warehouse and catalogs',
        nodes: [
          {
            t: 'Snowflake',
            s: 'HOUSEHOLD_LEDGER, MOONSHOTS, AGENTIC_WORKFORCE, CONTROL',
            e: 1,
          },
        ],
      },
      { label: 'Scheduler', nodes: [{ t: 'Airflow', s: 'Docker release pin' }] },
      {
        label: 'Infrastructure and CI',
        nodes: [{ t: 'Terraform' }, { t: 'GitHub Actions' }],
      },
    ],
  },

  mcpTools: {
    title: 'MCP servers, agents, and tool families',
    note: '',
    servers: [
      {
        t: 'MCP_HOUSEHOLD_LEDGER_GROK',
        s: 'Read · Grok desks',
        families: 'agents · analyst_* · search_* · docs',
        z: 'agent',
      },
      {
        t: 'MCP_HOUSEHOLD_LEDGER',
        s: 'Write · Cursor / Eta (Household COO)',
        families: 'read families + mutate / pipeline procs',
        z: 'agent',
      },
      {
        t: 'MCP_MOONSHOTS',
        s: 'YouTube · Cynthia (Moonshot advisory)',
        families: 'catalog · search · sync / embed',
        z: 'src',
      },
    ],
    agents: [
      ['household_finance_agent', 'ledger_ops_agent'],
      ['same agents + write procs', 'Cortex AGENT_* behind'],
      ['Cynthia (Moonshot advisory)', 'YouTube catalog tools'],
    ],
  },
  grokbot: {
    title: 'Who uses each MCP server, what it offers, and the Cortex agents behind it',
    people: [
      { t: 'Stephen', s: 'Household CFO', logo: 'grokbot', to: [0] },
      { t: 'Grok desks', s: 'finance', logo: 'grokbot', to: [0] },
      { t: 'Eta', s: 'Household COO', logo: 'grokbot', to: [0, 1] },
      { t: 'Michael', s: 'gives the go', logo: 'person', go: true },
      { t: 'Cursor', s: 'coding agent', logo: 'person', to: [1] },
      { t: 'Cynthia', s: 'Moonshot advisory', logo: 'grokbot', to: [2] },
    ],
    servers: [
      { t: 'Read server', s: 'MCP_HOUSEHOLD_LEDGER_GROK', logo: 'mcp', hero: true, users: 'Stephen, Grok desks, Eta' },
      { t: 'Write server', s: 'MCP_HOUSEHOLD_LEDGER', logo: 'mcp', hero: true, users: 'Eta, Cursor' },
      { t: 'YouTube server', s: 'MCP_MOONSHOTS', logo: 'mcp', users: 'Cynthia' },
    ],
    families: [
      { t: 'Finance and ops answers', s: 'household_finance_agent, ledger_ops_agent, analyst and search tools' },
      { t: 'The same reads, plus changes', s: 'ledger and Monarch changes, pipeline runs, rebuilds' },
      { t: 'YouTube research', s: 'catalog, transcript search, sync and embed', logo: 'youtube' },
    ],
    cortex: { t: 'Two Cortex agents', s: 'AGENT_HOUSEHOLD_FINANCE and AGENT_LEDGER_OPS, on 15 semantic views and 6 Cortex Search services', logo: 'snowflake' },
  },
  erd: {
    title:
      'Five prod databases including HOUSEHOLD_HEALTH. Select a database in the open panel for its schemas',
    areas: [
      'HOUSEHOLD_LEDGER',
      'MOONSHOTS',
      'AGENTIC_WORKFORCE',
      'CONTROL',
      'HOUSEHOLD_HEALTH',
    ],
    schemas: ['RAW', 'CORE', 'CTRL', 'ANALYTICS'],
    entities: [
      {
        layer: 'LANDING: RAW',
        name: 'DOCUMENTS_RAW',
        rows: [
          ['LOAD_ID', 'PK'],
          ['DOCUMENT_ID', 'PK'],
          ['STAGE_PATH'],
          ['SOURCE_CHANNEL'],
        ],
        meaning: 'One landed file or API payload',
      },
      {
        layer: 'CONFORMED: CORE',
        name: 'DOCUMENTS',
        rows: [
          ['DOCUMENT_ID', 'PK'],
          ['RAW_LOAD_ID', '', 'ref'],
          ['DOCUMENT_KIND', 'FK'],
          ['TEXT_EXTRACT'],
        ],
        meaning: 'One business document',
      },
      {
        layer: 'ANALYTICS',
        name: 'FACT_DOCUMENT_STANDING',
        rows: [
          ['AS_OF_DATE', 'PK'],
          ['DOCUMENT_ID', 'PK'],
          ['STATUS'],
          ['DAYS_TO_EXPIRY'],
        ],
        meaning: 'One reporting grain',
      },
      {
        layer: 'SEMANTIC VIEW',
        name: 'SV_DOCUMENT_STANDING',
        rows: [['facts'], ['dimensions']],
        meaning: 'Analyst catalog',
      },
      {
        layer: 'CORTEX SEARCH',
        name: 'CS_DOCUMENTS',
        rows: [['SEARCH_TEXT'], ['attributes']],
        meaning: 'Search catalog. Indexing stays on even when serving is suspended',
      },
    ],
  },
  workflow: {
    title: 'Ship path: a shared pull request trunk, then one release path per platform',
    trunk: [
      { t: 'Branch + pull request', s: 'household-platform · website repos' },
      { t: 'Required checks', s: 'ruff + pytest · gitleaks · static · plan' },
      { t: 'Merge to main', s: 'lands code only' },
    ],
    platforms: [
      {
        id: 'terraform',
        label: 'Terraform · Snowflake',
        logo: 'terraform',
        path: 'infra/terraform/snowflake',
        merge: 'code only · nightly drift check',
        summary: 'static checks and a read-only plan on the PR, a 0-destroy guard, then a manual apply on main that re-plans and guards again.',
        pr: [
          { t: 'static', s: 'fmt · validate · tflint · migration check' },
          { t: 'plan', s: 'read-only OIDC role · plan posted to the PR' },
          { t: '0-destroy guard', s: 'any delete or replace fails the job', gate: 'override needs a go' },
        ],
        post: [
          { t: 'Manual apply', s: 'apply=true · production · re-plan and guard again', gate: 'Michael’s go' },
        ],
      },
      {
        id: 'dbt',
        label: 'dbt',
        logo: 'dbt',
        path: 'dbt/ models, tests, seeds',
        merge: 'publishes the prod manifest',
        summary: 'PR CI on DuckDB and a per-PR schema, merge publishes the prod manifest, models run in the 06:00 ET chain from the release Airflow pulled.',
        pr: [
          { t: 'DuckDB build', s: 'synthetic seeds · no Snowflake access' },
          { t: 'Per-PR schema', s: 'HOUSEHOLD_LEDGER_CI.DBT_PR_<n> · unit tests' },
          { t: 'Schema cleanup', s: 'dropped on close · nightly sweep' },
        ],
        post: [
          { t: 'Prod manifest', s: 'dbt parse on main for slim CI' },
          { t: 'ledger_dbt_daily', s: '06:00 ET in Airflow · then HR and workforce' },
        ],
      },
      {
        id: 'airflow',
        label: 'Airflow',
        logo: 'airflow',
        path: 'airflow/dags and the Airflow image',
        merge: 'tags a release when tests pass',
        summary: 'DAG and image tests, release tag on main, a person pulls the tag onto the Airflow host, auto swap back on import errors.',
        pr: [
          { t: 'DAG import tests', s: 'every DAG must import cleanly' },
          { t: 'Airflow image check', s: 'Dockerfile built · no import errors' },
        ],
        post: [
          { t: 'Release tag', s: 'airflow-YYYYMMDD-sha after both tests pass' },
          { t: 'Airflow pull', s: 'deploy_airflow.ps1 · dry run unless -Apply', gate: 'run by a person' },
          { t: 'Swap and check', s: 'import errors swap back · rollback is the last tag' },
        ],
      },
      {
        id: 'website',
        label: 'Websites',
        logo: 'github',
        path: 'website repos · MyOrgLab shown',
        merge: 'builds and tests, no deploy',
        summary: 'shown for MyOrgLab. Lint, build and consent tests on PRs, and deploys only by dispatch through a production environment with a required reviewer.',
        pr: [
          { t: 'Lint and build', s: 'lint · production build' },
          { t: 'Consent tests', s: 'Jest · Playwright end to end' },
        ],
        post: [
          { t: 'Deploy dispatch', s: 'production environment · OIDC role', gate: 'required reviewer' },
        ],
      },
    ],
  },
}

DIAG.lead.airflow = {
  t: 'Airflow',
  s: '19 production DAGs · 3 dev twins',
}
DIAG.airflow = {
  title: 'All 19 production Airflow DAGs, one lane per warehouse',
  lanes: [
    { id: 'ledger', t: 'LEDGER_WH', s: '06:00 ET dbt window', logo: 'snowflake' },
    { id: 'ingest', t: 'INGEST_WH', s: '07:15 ET load window', logo: 'snowflake' },
    { id: 'yt', t: 'YT_SYNC_WH', s: 'Mondays', logo: 'snowflake' },
    { id: 'docs', side: 1, t: 'Google Drive documents', s: 'poll needs no warehouse' },
    { id: 'pc', side: 1, t: 'Airflow only, no warehouse', s: 'checks and backups' },
    { id: 'manual', side: 1, t: 'Manual only', s: 'no schedule' },
  ],
  dags: [
    { id: 'ledger_dbt_daily', lane: 'ledger', col: 0, at: '06:00', trigger: 'schedule', by: 'cron 0 6 * * *', runs: 'Daily', writes: 'ledger models, ANALYTICS', logo: 'dbt' },
    { id: 'hr_dbt_daily', lane: 'ledger', col: 1, ncol: 1, after: 'ledger_dbt_daily', trigger: 'parent DAG', by: 'ledger_dbt_daily', runs: 'Daily', writes: 'HR marts', logo: 'dbt' },
    { id: 'agentic_workforce_dbt_daily', lane: 'ledger', col: 2, ncol: 1, after: 'hr_dbt_daily', trigger: 'parent DAG', by: 'hr_dbt_daily', runs: 'Daily', writes: 'AGENTIC_WORKFORCE analytics', logo: 'dbt' },
    { id: 'pipeline_load_window', lane: 'ingest', col: 0, at: '07:15', trigger: 'schedule', by: 'cron 15 7 * * *', runs: 'Daily', writes: 'one wake, then suspend', logo: 'airflow' },
    { id: 'ledger_email_alerts', lane: 'ingest', col: 1, ncol: 1, after: 'pipeline_load_window', trigger: 'window step', by: 'pipeline_load_window', runs: 'Daily', writes: 'HOUSEHOLD_LEDGER RAW, CORE', logo: 'gmail' },
    { id: 'monarch_load', lane: 'ingest', col: 1, ncol: 1, after: 'pipeline_load_window', trigger: 'window step', by: 'pipeline_load_window', runs: 'Daily', writes: 'HOUSEHOLD_LEDGER RAW, CORE', logo: 'monarch' },
    { id: 'moonshots_eyl_sync', lane: 'ingest', col: 1, ncol: 1, after: 'pipeline_load_window', trigger: 'window step', by: 'pipeline_load_window', runs: 'Mondays', writes: 'MOONSHOTS captions', logo: 'youtube' },
    { id: 'epic_fhir_load_manual', lane: 'ingest', col: 1, ncol: 1, after: 'pipeline_load_window', trigger: 'window step', by: 'pipeline_load_window', runs: 'Mondays', also: 'also on demand', writes: 'HOUSEHOLD_HEALTH RAW, then dbt' },
    { id: 'moonshots_yt_sync_daily', lane: 'yt', col: 2, ncol: 1, after: 'pipeline_load_window', trigger: 'parent DAG', by: 'pipeline_load_window', runs: 'Mondays', writes: 'MOONSHOTS, embeddings', logo: 'youtube' },
    { id: 'drive_poll', lane: 'docs', col: 0, at: '07:15', trigger: 'schedule', by: 'cron 15 7 * * *', runs: 'Daily', writes: 'starts doc_extract if new', logo: 'drive' },
    { id: 'doc_extract', lane: 'docs', col: 1, ncol: 1, after: 'drive_poll', trigger: 'parent DAG', by: 'drive_poll', runs: 'New files', writes: 'document text on INGEST_WH', logo: 'drive' },
    { id: 'nightly_app_backup', lane: 'pc', col: 0, at: '19:33', trigger: 'schedule', by: 'cron 33 19 * * *', runs: 'Daily', writes: 'pushes the app backups' },
    { id: 'pc_usage_check', lane: 'pc', col: 1, ncol: 1, at: '09:17', trigger: 'schedule', by: '13:17 · 17:17', runs: 'Weekdays', writes: 'emails on a threshold' },
    { id: 'platform_smoke', lane: 'manual', col: 0, trigger: 'manual', by: 'read-only connection check', runs: 'On demand', writes: 'counts only' },
    { id: 'moonshots_transcript_backfill', lane: 'manual', col: 1, ncol: 1, trigger: 'manual', by: 'one day per run, LEDGER_WH', runs: 'On demand', writes: 'MOONSHOTS transcripts', logo: 'youtube' },
    { id: 'ledger_email_pull_poll', lane: 'manual', col: 0, ncol: 1, trigger: 'manual', by: 'metadata count', runs: 'On demand', writes: 'no warehouse' },
    { id: 'dbt_daily', lane: 'manual', col: 1, ncol: 1, trigger: 'manual', by: 'ships paused beside ledger_dbt_daily', runs: 'On demand', writes: 'ledger models', logo: 'dbt' },
    { id: 'cortex_gate_release', lane: 'manual', col: 0, ncol: 1, trigger: 'manual', by: 'Cortex approval gate', runs: 'On demand', writes: 'approved Cortex releases on LEDGER_WH' },
    { id: 'pc_weekly_org_and_ingest', lane: 'pc', col: 2, ncol: 1, at: '16:00', trigger: 'schedule', by: 'cron 0 16 * * 0', runs: 'Sundays', writes: 'PC catalog, then one LEDGER_WH ingest' },
  ],
}
DIAG.mcpMatrix = {
  servers: [
    { id: 'read', label: 'Read', name: 'MCP_HOUSEHOLD_LEDGER_GROK', users: ['Stephen', 'Eta'] },
    { id: 'write', label: 'Write', name: 'MCP_HOUSEHOLD_LEDGER', users: ['Eta', 'Cursor'] },
    { id: 'yt', label: 'YouTube', name: 'MCP_MOONSHOTS', users: ['Cynthia'] },
  ],
  desks: [
    { name: 'Eta (Household COO)', access: 'read and write' },
    { name: 'Stephen (Household CFO)', access: 'read' },
    { name: 'Cynthia (Moonshot and architecture advisory)', access: 'Moonshots' },
  ],
  otherClients: [{ name: 'Cursor', access: 'write server' }],
  cortexAgents: ['AGENT_HOUSEHOLD_FINANCE', 'AGENT_LEDGER_OPS'],
  cortexNote: 'The household_finance_agent tool calls AGENT_HOUSEHOLD_FINANCE and the ledger_ops_agent tool calls AGENT_LEDGER_OPS. Everything else in the table is a plain tool, and MCP_MOONSHOTS has tools only.',
  families: [
    { id: 'agents', t: 'Cortex agent calls', kind: ['read'], n: { read: 2, write: 2 }, tools: ['household_finance_agent', 'ledger_ops_agent'] },
    { id: 'analyst', t: 'Analyst on semantic views', kind: ['read'], n: { read: 15, write: 15 }, tools: ['analyst_spending', 'analyst_transactions', 'analyst_cashflow', 'analyst_balances_net_worth', 'analyst_liabilities_dues', 'analyst_early_activity', 'analyst_budget_variance', 'analyst_investments', 'analyst_obligations', 'analyst_document_standing', 'analyst_recurring_fixed', 'analyst_accounts_receivable', 'analyst_debt_payoff', 'analyst_savings_goals', 'analyst_ops_freshness'] },
    { id: 'search', t: 'Cortex Search', kind: ['read'], n: { read: 4, write: 4 }, tools: ['search_documents', 'search_emails', 'search_gaps', 'search_parse_review'] },
    { id: 'docs', t: 'Documents', kind: ['read', 'write'], n: { read: 2, write: 8 }, tools: ['proc_document_stage_list', 'proc_document_download', 'proc_document_pipeline_folders', 'proc_drive_docs_ingest', 'proc_document_extract', 'proc_document_ingest_and_extract', 'proc_enqueue_doc_job', 'proc_get_doc_job'], readTools: 2 },
    { id: 'monarch', t: 'Monarch', kind: ['write'], n: { write: 4 }, tools: ['proc_monarch_extract', 'proc_monarch_holdings_extract', 'proc_monarch_mutate', 'proc_enqueue_monarch_extract_followup'] },
    { id: 'ledger', t: 'Ledger and reconcile', kind: ['write'], n: { write: 2 }, tools: ['proc_ledger_mutate', 'proc_reconcile_pending'] },
    { id: 'email', t: 'Email pipeline', kind: ['write'], n: { write: 2 }, tools: ['proc_gmail_ingest', 'proc_email_pipeline'] },
    { id: 'ops', t: 'Freshness, QA and rebuild', kind: ['write'], n: { write: 3 }, tools: ['proc_get_freshness', 'proc_qa_ledger_health', 'proc_rebuild_analytics'] },
    { id: 'market', t: 'Market prices', kind: ['write'], n: { write: 1 }, tools: ['proc_metal_spot'] },
    { id: 'async', t: 'Async agent runs', kind: ['read'], n: { write: 3 }, tools: ['ASYNC_AGENT_RUN_STATUS', 'AGENT_RUN_RESULT', 'ASYNC_AGENT_RUN_CANCEL'] },
    { id: 'ytcat', t: 'YouTube catalog', kind: ['read'], n: { yt: 6 }, tools: ['get_channel', 'list_videos', 'get_video', 'get_video_topics', 'list_transactions', 'get_catalog_counts'] },
    { id: 'ytsearch', t: 'Transcript and video search', kind: ['read'], n: { yt: 6 }, tools: ['search_videos', 'search_transcripts', 'search_transcripts_semantic', 'search_videos_semantic', 'search_cs_transcripts', 'search_cs_videos'] },
    { id: 'ytstatus', t: 'Sync status', kind: ['read'], n: { yt: 2 }, tools: ['get_youtube_sync_status', 'get_transcript_coverage'] },
    { id: 'ytjobs', t: 'Sync and embedding jobs', kind: ['jobs'], n: { yt: 3 }, tools: ['proc_youtube_sync', 'proc_embed_transcripts', 'proc_refresh_cs_transcripts'] },
  ],
}
DIAG.dbt = {
  title: 'What starts dbt and the layers it builds',
  triggers: [
    { t: 'Schedule', s: 'ledger_dbt_daily at 06:00 ET', target: 'hl_prod', logo: 'airflow', hero: true },
    { t: 'GitHub', s: 'pull request on DuckDB and a per-PR schema · main publishes the manifest', target: 'DBT_PR_<n>', logo: 'github' },
    { t: 'Manual', s: 'dev runs into the *_DEV databases, never scheduled', target: 'hl_dev', logo: 'person' },
  ],
  layers: [
    { t: 'RAW', s: 'data as it landed', cyl: true },
    { t: 'CORE', s: 'business objects, often written with RAW', cyl: true },
    { t: 'STAGING and marts', s: 'dbt models on CORE', dbt: true },
    { t: 'ANALYTICS and semantic views', s: '15 Analyst views', dbt: true, hero: true },
  ],
}
DIAG.terraform = {
  title: 'Terraform for Snowflake: what it owns, how it applies, how it recovers',
  apply: [
    { t: 'plan', s: 'read-only OIDC role · dev and prod in one plan' },
    { t: '0-destroy guard', s: 'any delete or replace fails the job', gate: 'override needs a go' },
    { t: 'Manual apply', s: 'on main · re-plan and guard again', gate: 'Michael’s go', hero: true },
  ],
  recover: [
    { t: 'Versioned state', s: 'S3 backend with versioning and a lock table' },
    { t: 'Time Travel and UNDROP', s: 'dropped or changed objects come back' },
    { t: 'Nightly drift check', s: 'opens an issue when Snowflake and code disagree' },
  ],
}
DIAG.erd.searchNote =
  'CS_DOCUMENTS indexes conformed document text. Object names are real. No row data is shown.'

DIAG.code = {
  raw: 'RAW',
  core: 'CORE',
  analytics: 'ANALYTICS',
  readSrv: 'MCP_HOUSEHOLD_LEDGER_GROK',
  writeSrv: 'MCP_HOUSEHOLD_LEDGER',
  svOps: 'CTRL.SV_OPS_FRESHNESS',
  svDoc: 'SV_DOCUMENT_STANDING',
  cs: 'CS_DOCUMENTS',
  airflow: '19 production DAGs · runs the pulled release tag',
  land: 'pipeline_load_window → monarch + email',
  ocr: 'doc_extract · local OCR in Airflow',
  dbt: 'ledger_dbt_daily → hr → agentic',
}

Object.assign(DIAG.pipes, {
  airflow: DIAG.pipes.layers[1].nodes[0],
  ocr: DIAG.pipes.layers[1].nodes[1],
  dbt: DIAG.pipes.layers[3].nodes[0],
})

DIAG.databases = Object.fromEntries(
  (COPY.tiles.find((t) => t.id === 'domains')?.databases || []).map((db) => [db.id, db]),
)
