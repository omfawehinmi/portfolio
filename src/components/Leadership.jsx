import SectionHeader from './ui/SectionHeader.jsx'

export default function Leadership() {
  return (
    <section className="qualification section" id="leadership">
      <SectionHeader title="Leadership" />

      <div className="qualification__container container">
        <div className="role-list">
          <article className="role">
            <div className="role__head">
              <h3 className="role__title">People management</h3>
            </div>
            <ul className="role__bullets">
              <li>Manages 3 direct reports, with 5 years of people management.</li>
              <li>Sets standards and architecture for the team, not just tickets.</li>
              <li>At Global Atlantic, kept HR, IT, and external vendors aligned as technical liaison and ran biweekly cross-functional delivery meetings.</li>
              <li>At Salesforce, led design and delivery of a SuccessFactors conversion application.</li>
              <li>At Novanta, replaced manual query workflows with self-service reporting and eliminated all 50+ recurring Tier 0 and Tier 1 reporting requests.</li>
              <li>At NetApp, built Snowflake Cortex LLM agents for about 130 C-suite and HRBP users.</li>
            </ul>
          </article>
        </div>
      </div>
    </section>
  )
}
