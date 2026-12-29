import BrandMark from './BrandMark.jsx'

export default function Header() {
  return (
    <header className="support-header">
      <BrandMark size={40} />
      <div className="support-header__copy">
        <div className="support-header__title-row">
          <h1 className="support-header__title">FinBase Support</h1>
        </div>
        <p className="support-header__tagline">
          Policy-grounded customer answers
        </p>
      </div>
    </header>
  )
}
