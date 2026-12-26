import AnswerBody from './AnswerBody.jsx'
import BrandMark from './BrandMark.jsx'
import SourceReferences from './SourceReferences.jsx'
import { AlertTriangleIcon, ShieldCheckIcon } from './Icons.jsx'

const TIME_FORMATTER = new Intl.DateTimeFormat(undefined, {
  hour: 'numeric',
  minute: '2-digit',
})

function formatMessageTime(timestamp) {
  const date = new Date(timestamp)

  if (Number.isNaN(date.getTime())) {
    return ''
  }

  return TIME_FORMATTER.format(date)
}

function UserMessage({ message }) {
  return (
    <li className="message message--user">
      <div className="message__content">
        <div className="message__meta message__meta--user">
          <span className="message__author">You</span>
          <time className="message__time" dateTime={message.createdAt}>
            {formatMessageTime(message.createdAt)}
          </time>
        </div>
        <div className="user-bubble">{message.content}</div>
      </div>
    </li>
  )
}

function AssistantMessage({ message }) {
  const sources = message.sources ?? []
  const hasSources = sources.length > 0

  let statusLabel = 'FinBase Assistant'
  let statusClass = 'answer-status'
  let StatusIcon = ShieldCheckIcon

  if (message.abstained) {
    statusLabel = 'Answer not available in FinBase documents'
    statusClass = 'answer-status answer-status--abstained'
    StatusIcon = AlertTriangleIcon
  } else if (hasSources) {
    statusLabel = 'Grounded in FinBase sources'
  }

  return (
    <li className="message message--assistant">
      <BrandMark tone="ink" size={34} className="message__avatar" />

      <div className="message__content">
        <div className="message__meta">
          <span className="message__author">FinBase Assistant</span>
          <time className="message__time" dateTime={message.createdAt}>
            {formatMessageTime(message.createdAt)}
          </time>
        </div>

        <div className={statusClass}>
          <StatusIcon size={14} />
          {statusLabel}
        </div>

        <AnswerBody text={message.content} />

        {message.abstained ? (
          <p className="answer-footnote">
            This answer is not available in the FinBase knowledge base. Try
            rephrasing the question, or ask about a different product or
            service.
          </p>
        ) : null}

        {hasSources ? (
          <SourceReferences sources={sources} messageId={message.id} />
        ) : null}
      </div>
    </li>
  )
}

export default function ChatMessage({ message }) {
  if (message.role === 'user') {
    return <UserMessage message={message} />
  }

  return <AssistantMessage message={message} />
}
