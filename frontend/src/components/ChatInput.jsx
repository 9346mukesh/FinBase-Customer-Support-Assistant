import { useEffect } from 'react'
import { ArrowUpIcon, XIcon } from './Icons.jsx'

const MAX_QUESTION_LENGTH = 2000
const MAX_TEXTAREA_HEIGHT = 172

export default function ChatInput({
  value,
  onChange,
  onSubmit,
  textareaRef,
  isLoading,
  isFollowUp,
  activeTopic,
  onClearTopic,
}) {
  useEffect(() => {
    const textarea = textareaRef.current

    if (!textarea) {
      return
    }

    textarea.style.height = 'auto'
    const nextHeight = Math.min(textarea.scrollHeight, MAX_TEXTAREA_HEIGHT)
    textarea.style.height = `${Math.max(nextHeight, 28)}px`
  }, [value, textareaRef])

  const trimmedValue = value.trim()
  const canSubmit = trimmedValue.length > 0 && !isLoading
  const placeholder = isFollowUp ? 'Ask a follow-up…' : 'Ask your question...'

  const handleSubmit = (event) => {
    event.preventDefault()

    if (!trimmedValue || isLoading) {
      return
    }

    onSubmit()
  }

  const handleKeyDown = (event) => {
    if (
      event.key === 'Enter' &&
      !event.shiftKey &&
      !event.nativeEvent.isComposing
    ) {
      event.preventDefault()

      if (!trimmedValue || isLoading) {
        return
      }

      onSubmit()
    }
  }

  return (
    <div className="composer-area">
      <div className="composer-inner">
        <form
          className="composer"
          onSubmit={handleSubmit}
          aria-label="Ask FinBase Assistant"
        >
          <label className="sr-only" htmlFor="question-input">
            Your question
          </label>
          <textarea
            id="question-input"
            ref={textareaRef}
            className="composer__textarea"
            value={value}
            onChange={(event) => onChange(event.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={placeholder}
            rows={1}
            maxLength={MAX_QUESTION_LENGTH}
            autoComplete="off"
            spellCheck="true"
            aria-invalid={value.length > 0 && trimmedValue.length === 0}
          />

          <div className="composer__footer">
            <div className="composer__context">
              {activeTopic ? (
                <span className="topic-filter">
                  <span className="topic-filter__dot" aria-hidden="true" />
                  <span>{activeTopic.label}</span>
                  <button
                    type="button"
                    className="topic-filter__clear"
                    onClick={onClearTopic}
                    aria-label={`Clear ${activeTopic.label} topic filter`}
                  >
                    <XIcon size={13} strokeWidth={2.3} />
                  </button>
                </span>
              ) : (
                <span className="composer__mode">
                  {isFollowUp
                    ? 'Follow-up in this conversation'
                    : 'All FinBase topics'}
                </span>
              )}

              {value.length > 1600 ? (
                <span className="composer__count" aria-live="polite">
                  {value.length}/{MAX_QUESTION_LENGTH}
                </span>
              ) : null}
            </div>

            <button
              type="submit"
              className="send-button"
              disabled={!canSubmit}
              aria-label={isLoading ? 'Waiting for an answer' : 'Send question'}
            >
              {isLoading ? (
                <span className="spinner" aria-hidden="true" />
              ) : (
                <ArrowUpIcon size={20} strokeWidth={2} />
              )}
            </button>
          </div>
        </form>

        <div className="composer-hints">
          <p id="composer-note">
            FinBase can make mistakes. Check the sources in each answer.
          </p>
          <p className="composer-hints__keys">
            <kbd>Enter</kbd> to send
            <span>
              <kbd>Shift</kbd> + <kbd>Enter</kbd> for a new line
            </span>
          </p>
        </div>
      </div>
    </div>
  )
}
