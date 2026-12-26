import BrandMark from './BrandMark.jsx'
import { AlertCircleIcon, RefreshIcon } from './Icons.jsx'

export default function ErrorMessage({ error, onRetry, disabled = false }) {
  return (
    <li className="message message--assistant">
      <BrandMark tone="ink" size={34} className="message__avatar" />

      <div className="message__content">
        <div className="message__meta">
          <span className="message__author">FinBase Assistant</span>
        </div>

        <div className="error-card" role="alert">
          <span className="error-card__icon">
            <AlertCircleIcon size={19} />
          </span>
          <div className="error-card__body">
            <p className="error-card__title">That answer didn&apos;t go through</p>
            <p className="error-card__message">{error.message}</p>
            <button
              type="button"
              className="retry-button"
              onClick={onRetry}
              disabled={disabled}
            >
              <RefreshIcon size={15} />
              Try again
            </button>
          </div>
        </div>
      </div>
    </li>
  )
}
