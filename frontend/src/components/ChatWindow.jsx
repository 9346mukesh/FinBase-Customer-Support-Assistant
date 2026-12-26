import { useEffect, useRef } from 'react'
import BrandMark from './BrandMark.jsx'
import ChatInput from './ChatInput.jsx'
import ChatMessage from './ChatMessage.jsx'
import ErrorMessage from './ErrorMessage.jsx'
import LoadingIndicator from './LoadingIndicator.jsx'
import SuggestedQuestions from './SuggestedQuestions.jsx'
import { FollowUpIcon, PlusIcon, ShieldCheckIcon } from './Icons.jsx'

function buildLiveStatus({ messages, isLoading, error }) {
  if (isLoading) {
    return 'Searching FinBase policies and checking sources.'
  }

  if (error) {
    return `Answer failed: ${error.message}`
  }

  const lastMessage = messages[messages.length - 1]

  if (lastMessage?.role === 'assistant') {
    if (lastMessage.abstained) {
      return 'FinBase Assistant could not find that answer in the documents.'
    }

    const sourceCount = lastMessage.sources?.length ?? 0

    if (sourceCount > 0) {
      return `FinBase Assistant answered with ${sourceCount} ${
        sourceCount === 1 ? 'source' : 'sources'
      }.`
    }

    return 'FinBase Assistant answered.'
  }

  return ''
}

function Welcome({ onUseExample, disabled }) {
  return (
    <section className="empty-state" aria-labelledby="welcome-title">
      <div className="empty-state__intro">
        <BrandMark tone="ink" size={54} className="empty-state__mark" />

        <div className="empty-state__copy">
          <h2 className="empty-state__title" id="welcome-title">
            Hello! Ask me anything about FinBase&apos;s financial products and
            services.
          </h2>
          <p className="empty-state__lede">
            I&apos;ll search official FinBase policies and attach the sources
            to every answer, so you can check the details yourself.
          </p>
        </div>
      </div>

      <SuggestedQuestions
        variant="example"
        onUseExample={onUseExample}
        disabled={disabled}
      />
    </section>
  )
}

export default function ChatWindow({
  messages,
  isLoading,
  error,
  isFollowUp,
  activeTopic,
  draft,
  onDraftChange,
  onSubmit,
  onRetry,
  onUseExample,
  onNewChat,
  onClearTopic,
  canReset,
  textareaRef,
}) {
  const scrollRef = useRef(null)

  useEffect(() => {
    const container = scrollRef.current

    if (!container) {
      return
    }

    const prefersReducedMotion = window.matchMedia(
      '(prefers-reduced-motion: reduce)',
    ).matches

    container.scrollTo({
      top: container.scrollHeight,
      behavior: prefersReducedMotion ? 'auto' : 'smooth',
    })
  }, [messages.length, isLoading, error])

  const showWelcome = messages.length === 0 && !isLoading && !error
  const liveStatus = buildLiveStatus({ messages, isLoading, error })

  return (
    <main className="chat-panel" aria-label="FinBase Assistant chat">
      <header className="chat-header">
        <div className="chat-header__inner">
          <div className="chat-header__identity">
            <BrandMark tone="ink" size={42} />

            <div className="chat-header__copy">
              <div className="chat-header__title-row">
                <h2 className="chat-header__title">FinBase Assistant</h2>
                {isFollowUp ? (
                  <span className="follow-up-badge">
                    <FollowUpIcon size={13} />
                    Follow-up
                  </span>
                ) : null}
              </div>
              <p className="chat-header__subtitle">
                <ShieldCheckIcon size={13} />
                <span>Answers grounded in official FinBase documents</span>
              </p>
            </div>
          </div>

          <button
            type="button"
            className="new-chat-button"
            onClick={onNewChat}
            disabled={!canReset}
            aria-label="Start a new conversation"
          >
            <PlusIcon size={16} strokeWidth={2.1} />
            <span className="new-chat-button__label">New conversation</span>
          </button>
        </div>
      </header>

      <p className="sr-only" role="status" aria-live="polite" aria-atomic="true">
        {liveStatus}
      </p>

      <div className="chat-scroll" ref={scrollRef}>
        <div className="chat-scroll__inner">
          {showWelcome ? (
            <Welcome onUseExample={onUseExample} disabled={isLoading} />
          ) : (
            <ol className="messages" aria-label="Conversation messages">
              {messages.map((message) => (
                <ChatMessage key={message.id} message={message} />
              ))}
              {isLoading ? <LoadingIndicator /> : null}
              {error ? (
                <ErrorMessage
                  error={error}
                  onRetry={onRetry}
                  disabled={isLoading}
                />
              ) : null}
            </ol>
          )}
        </div>
      </div>

      <ChatInput
        value={draft}
        onChange={onDraftChange}
        onSubmit={onSubmit}
        textareaRef={textareaRef}
        isLoading={isLoading}
        isFollowUp={isFollowUp}
        activeTopic={activeTopic}
        onClearTopic={onClearTopic}
      />
    </main>
  )
}
