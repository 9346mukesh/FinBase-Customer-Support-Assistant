import BrandMark from './BrandMark.jsx'

export default function Header() {
  return (
    <header className="support-header">
      <BrandMark size={40} />
      <div className="support-header__copy">
        <div className="support-header__title-row">
          <h1 className="support-header__title">FinBase Support</h1>
          <span className="status-pill">
            <span className="status-pill__dot" aria-hidden="true" />
            Online
          </span>
        </div>
        <p className="support-header__tagline">
          AI-powered financial assistance
        </p>
      </div>
    </header>
  )
}
