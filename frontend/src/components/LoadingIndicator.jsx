import BrandMark from './BrandMark.jsx'

export default function LoadingIndicator() {
  return (
    <li className="message message--assistant message--pending">
      <BrandMark tone="ink" size={34} className="message__avatar" />

      <div className="message__content">
        <div className="message__meta">
          <span className="message__author">FinBase Assistant</span>
        </div>

        <div className="thinking" role="status">
          <span className="thinking__dots" aria-hidden="true">
            <span />
            <span />
            <span />
          </span>
          <span>Searching FinBase policies and checking sources…</span>
        </div>
      </div>
    </li>
  )
}
