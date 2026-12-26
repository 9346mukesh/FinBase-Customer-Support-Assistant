import { EXAMPLE_QUESTION } from '../data/topics.js'
import {
  ArrowRightIcon,
  ArrowUpRightIcon,
  CheckIcon,
  CreditCardIcon,
  FixedDepositsIcon,
  KycSecurityIcon,
  PersonalLoanIcon,
  QuestionBubbleIcon,
  ShieldCheckIcon,
} from './Icons.jsx'

const TOPIC_ICONS = {
  fixed_deposits_wealth: FixedDepositsIcon,
  credit_cards: CreditCardIcon,
  personal_loans: PersonalLoanIcon,
  kyc_security: KycSecurityIcon,
}

function TopicCard({ topic, isActive, disabled, onSelect }) {
  const TopicIcon = TOPIC_ICONS[topic.id] ?? ShieldCheckIcon

  return (
    <button
      type="button"
      className={`topic-card${isActive ? ' is-active' : ''}`}
      aria-pressed={isActive}
      disabled={disabled}
      onClick={() => onSelect(topic)}
    >
      <span className="topic-card__top">
        <span className="topic-card__icon">
          <TopicIcon size={21} />
        </span>
        {isActive ? (
          <span className="topic-card__active">
            <CheckIcon size={12} strokeWidth={2.6} />
            Active
          </span>
        ) : (
          <span className="topic-card__arrow">
            <ArrowUpRightIcon size={17} />
          </span>
        )}
      </span>
      <span className="topic-card__label">{topic.label}</span>
      <span className="topic-card__description">{topic.description}</span>
    </button>
  )
}

export default function SuggestedQuestions({
  variant = 'topics',
  topics = [],
  activeTopicId = null,
  onSelectTopic,
  onUseExample,
  disabled = false,
}) {
  if (variant === 'example') {
    return (
      <div className="empty-state__example">
        <span className="example-label" id="example-label">
          Example customer question
        </span>
        <button
          type="button"
          className="example-card"
          onClick={onUseExample}
          disabled={disabled}
          aria-describedby="example-label"
        >
          <span className="example-card__icon">
            <QuestionBubbleIcon size={20} />
          </span>
          <span className="example-card__text">{EXAMPLE_QUESTION}</span>
          <span className="example-card__action">
            <span className="example-card__action-text">Use this question</span>
            <ArrowRightIcon size={17} />
          </span>
        </button>
      </div>
    )
  }

  return (
    <section className="topics" aria-labelledby="topics-title">
      <div className="topics__header">
        <h2 className="topics__title" id="topics-title">
          Browse by topic
        </h2>
        <span className="topics__optional">Optional</span>
      </div>

      <div className="topics__grid">
        {topics.map((topic) => (
          <TopicCard
            key={topic.id}
            topic={topic}
            isActive={activeTopicId === topic.id}
            disabled={disabled}
            onSelect={onSelectTopic}
          />
        ))}
      </div>

      <p className="topics__hint">
        Pick a topic to narrow the search and add a starter question. Pick it
        again to clear it.
      </p>
    </section>
  )
}
