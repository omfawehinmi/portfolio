import { profile } from '../data/profile.js'
import Icon from './ui/Icon.jsx'
import LinkedInLogo from './ui/LinkedInLogo.jsx'
import XLogo from './ui/XLogo.jsx'

export default function Footer() {
  return (
    <footer className="footer">
      <div className="footer__bg">
        <div className="footer__container container grid">
          <div>
            <h2 className="footer__title">{profile.firstName}</h2>
            <span className="footer__subtitle">
              {profile.title} · {profile.titleAlt}
            </span>
          </div>

          <ul className="footer__links">
            <li>
              <a href="#experience" className="footer__link">
                Work
              </a>
            </li>
            <li>
              <a href="#projects" className="footer__link">
                Projects
              </a>
            </li>
            <li>
              <a href="#contact" className="footer__link">
                Contact
              </a>
            </li>
          </ul>

          <div className="footer__socials">
            <a href={profile.linkedin} target="_blank" rel="noreferrer" className="footer__social" aria-label="LinkedIn">
              <LinkedInLogo className="footer__social-logo" tone="white" />
            </a>
            <a href={profile.x} target="_blank" rel="noreferrer" className="footer__social" aria-label="X">
              <XLogo className="footer__social-logo" />
            </a>
            <a href={profile.github} target="_blank" rel="noreferrer" className="footer__social" aria-label="GitHub">
              <Icon name="uil-github-alt" />
            </a>
            <a href={profile.myorglab} target="_blank" rel="noreferrer" className="footer__social" aria-label="MyOrgLab">
              <Icon name="uil-snowflake" />
            </a>
          </div>
        </div>

        <p className="footer__copy">&copy; {new Date().getFullYear()} {profile.name}. All rights reserved.</p>
      </div>
    </footer>
  )
}
