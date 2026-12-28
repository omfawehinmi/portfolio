import { profile } from '../data/profile.js'
import { publicUrl } from '../utils.js'
import Icon from './ui/Icon.jsx'
import LinkedInLogo from './ui/LinkedInLogo.jsx'
import XLogo from './ui/XLogo.jsx'

export default function Home() {
  return (
    <section className="home section" id="home">
      <div className="bx-with-rail">
        <div className="home__container container grid">
          <div className="home__content grid">
            <div className="home__social">
              <a href={profile.linkedin} target="_blank" rel="noreferrer" className="home__social-icon" aria-label="LinkedIn">
                <LinkedInLogo className="home__social-logo" />
              </a>
              <a href={profile.x} target="_blank" rel="noreferrer" className="home__social-icon" aria-label="X">
                <XLogo className="home__social-logo" />
              </a>
            </div>

            <div className="home__img">
              <div className="home__blob home__blob--masked">
                <img
                  className="home__blob-photo"
                  src="./assets/img/home.png"
                  alt="Michael Fawehinmi"
                  width={374}
                  height={500}
                />
              </div>
            </div>

          <div className="home__data">
            <p className="home__eyebrow">{profile.eyebrow}</p>
            <h1 className="home__title">Hi, I&apos;m {profile.firstName}</h1>
            <h3 className="home__subtitle">
              {profile.title}
              <span className="home__subtitle-sep"> · </span>
              {profile.titleAlt}
            </h3>
            <p className="home__lede">{profile.headline}</p>
            <p className="home__description">{profile.summary}</p>
            <p className="home__about">{profile.about}</p>
            <p className="home__meta">
              {profile.years} years in data · {profile.location}
            </p>
            <div className="home__actions">
              <a
                href={publicUrl('assets/pdf/Michael-Fawehinmi-Resume.pdf')}
                data-pdf-title="Michael Fawehinmi — Resume"
                className="button button--flex button--light-text"
              >
                Resume <Icon name="uil-file-alt" className="button__icon" />
              </a>
              <a href="#projects" className="button button--flex button--ghost">
                Projects <Icon name="uil-arrow-right" className="button__icon" />
              </a>
            </div>
          </div>
        </div>

        </div>
      </div>
    </section>
  )
}
