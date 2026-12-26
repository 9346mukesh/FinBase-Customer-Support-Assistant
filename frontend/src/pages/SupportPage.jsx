import { useCallback, useRef, useState } from 'react'
import ChatWindow from '../components/ChatWindow.jsx'
import Header from '../components/Header.jsx'
import SuggestedQuestions from '../components/SuggestedQuestions.jsx'
import { ShieldCheckIcon } from '../components/Icons.jsx'
import { EXAMPLE_QUESTION, TOPICS } from '../data/topics.js'
import { useChat } from '../hooks/useChat.js'

export default function SupportPage() {
  const { messages, conversationId, isLoading, error, sendQuestion, retry, reset } =
    useChat()

  const [activeTopicId, setActiveTopicId] = useState(null)
  const [draft, setDraft] = useState('')
  const textareaRef = useRef(null)

  const activeTopic =
    TOPICS.find((topic) => topic.id === activeTopicId) ?? null
  const isFollowUp = Boolean(conversationId)

  const focusComposer = useCallback(({ bringIntoView = false } = {}) => {
    window.requestAnimationFrame(() => {
      const textarea = textareaRef.current

      if (!textarea) {
        return
      }

      textarea.focus({ preventScroll: true })

      const cursorPosition = textarea.value.length
      textarea.setSelectionRange(cursorPosition, cursorPosition)

      if (
        bringIntoView &&
        window.matchMedia('(max-width: 1023px)').matches
      ) {
        const prefersReducedMotion = window.matchMedia(
          '(prefers-reduced-motion: reduce)',
        ).matches

        textarea.scrollIntoView({
          behavior: prefersReducedMotion ? 'auto' : 'smooth',
          block: 'center',
        })
      }
    })
  }, [])

  const handleSelectTopic = (topic) => {
    if (activeTopicId === topic.id) {
      setActiveTopicId(null)
      focusComposer()
      return
    }

    setActiveTopicId(topic.id)
    setDraft((currentDraft) => {
      const trimmedDraft = currentDraft.trim()
      const isPristine =
        trimmedDraft.length === 0 ||
        TOPICS.some((item) => item.prompt === trimmedDraft)

      return isPristine ? topic.prompt : currentDraft
    })
    focusComposer({ bringIntoView: true })
  }

  const handleClearTopic = () => {
    setActiveTopicId(null)
    focusComposer()
  }

  const handleUseExample = () => {
    setActiveTopicId(null)
    setDraft(EXAMPLE_QUESTION)
    focusComposer({ bringIntoView: true })
  }

  const handleSubmit = () => {
    const question = draft.trim()

    if (!question || isLoading) {
      return
    }

    setDraft('')
    void sendQuestion(question, { category: activeTopicId })
    focusComposer()
  }

  const handleRetry = () => {
    void retry()
  }

  const handleNewChat = () => {
    reset()
    setActiveTopicId(null)
    setDraft('')
    focusComposer()
  }

  const canReset =
    messages.length > 0 ||
    isLoading ||
    Boolean(error) ||
    draft.trim().length > 0 ||
    Boolean(activeTopicId)

  return (
    <div className="support-shell">
      <aside className="help-panel" aria-label="FinBase help topics">
        <Header />

        <div className="help-panel__intro">
          <h2 className="help-panel__title">How can we help you?</h2>
          <p className="help-panel__lede">
            Ask questions about FinBase financial products and services.
          </p>
        </div>

        <SuggestedQuestions
          topics={TOPICS}
          activeTopicId={activeTopicId}
          onSelectTopic={handleSelectTopic}
          disabled={isLoading}
        />

        <footer className="help-panel__note">
          <ShieldCheckIcon size={20} className="help-panel__note-icon" />
          <p>
            <strong>Answers with receipts.</strong>
            Every reply is grounded in official FinBase policy documents, with
            its sources attached.
          </p>
        </footer>
      </aside>

      <ChatWindow
        messages={messages}
        isLoading={isLoading}
        error={error}
        isFollowUp={isFollowUp}
        activeTopic={activeTopic}
        draft={draft}
        onDraftChange={setDraft}
        onSubmit={handleSubmit}
        onRetry={handleRetry}
        onUseExample={handleUseExample}
        onNewChat={handleNewChat}
        onClearTopic={handleClearTopic}
        canReset={canReset}
        textareaRef={textareaRef}
      />
    </div>
  )
}
