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
              <svg className="home__blob" viewBox="0 0 200 187">
                <mask id="mask0" maskType="alpha">
                  <path d="M190.312 36.4879C206.582 62.1187 201.309 102.826 182.328 134.186C163.346 165.547 130.807 187.559 100.226 186.353C69.6454 185.297 41.0228 161.023 21.7403 129.362C2.45775 97.8511 -7.48481 59.1033 6.67581 34.5279C20.9871 10.1032 59.7028 -0.149132 97.9666 0.00163737C136.23 0.303176 174.193 10.857 190.312 36.4879Z" />
                </mask>
                <g mask="url(#mask0)">
                  <path d="M190.312 36.4879C206.582 62.1187 201.309 102.826 182.328 134.186C163.346 165.547 130.807 187.559 100.226 186.353C69.6454 185.297 41.0228 161.023 21.7403 129.362C2.45775 97.8511 -7.48481 59.1033 6.67581 34.5279C20.9871 10.1032 59.7028 -0.149132 97.9666 0.00163737C136.23 0.303176 174.193 10.857 190.312 36.4879Z" />
                  <image className="home__blob-img" x="6" y="10" href={publicUrl('assets/img/home.png')} />
                </g>
              </svg>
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
              <a download="" href={publicUrl('assets/pdf/Michael-Fawehinmi-Resume.pdf')} className="button button--flex button--light-text">
                Resume <Icon name="uil-download-alt" className="button__icon" />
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
