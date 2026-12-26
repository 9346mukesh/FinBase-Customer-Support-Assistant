import { useState } from 'react'
import {
  ChevronDownIcon,
  FileTextIcon,
  FilesIcon,
} from './Icons.jsx'

const DOCUMENT_TITLES = {
  'sample_1.pdf': 'Fixed Deposits & Wealth Guidelines',
  'sample_2.pdf': 'Payments, UPI & Settlement SOP',
  'sample_3.pdf': 'Credit Cards Handbook',
  'sample_4.pdf': 'Savings Accounts & Banking Manual',
  'sample_5.pdf': 'Personal Loans Master Policy',
  'sample_6.pdf': 'KYC & Security Master Document',
}

const CATEGORY_LABELS = {
  fixed_deposits_wealth: 'Fixed Deposits & Wealth',
  payments_upi: 'Payments & UPI',
  credit_cards: 'Credit Cards',
  savings_banking: 'Savings & Banking',
  personal_loans: 'Personal Loans',
  kyc_security: 'KYC & Security',
}

function humanize(value) {
  if (!value) {
    return ''
  }

  return value
    .replace(/\.pdf$/i, '')
    .replace(/[_-]+/g, ' ')
    .replace(/\b\w/g, (character) => character.toUpperCase())
}

function getDocumentTitle(file) {
  return DOCUMENT_TITLES[file] ?? humanize(file) ?? 'Policy document'
}

function SourceCard({ source, messageId, index }) {
  const [isOpen, setIsOpen] = useState(false)

  const detailsId = `${messageId}-source-${index}-details`
  const documentTitle = getDocumentTitle(source.file)
  const categoryLabel = source.category
    ? (CATEGORY_LABELS[source.category] ?? humanize(source.category))
    : null
  const pageLabel =
    source.page !== null ? `Page ${source.page}` : 'Page not stated'
  const sectionLabel = source.sectionHeading || 'Policy section'

  const detailRows = [
    source.sectionHeading
      ? { label: 'Section', value: source.sectionHeading }
      : null,
    source.policyReference
      ? { label: 'Policy', value: source.policyReference }
      : null,
    source.clauseReference
      ? { label: 'Clause', value: source.clauseReference, mono: true }
      : null,
    { label: 'Document', value: source.file, mono: true },
    {
      label: 'Category',
      value: categoryLabel ?? 'General',
    },
    {
      label: 'Page',
      value: source.page !== null ? String(source.page) : 'Not stated',
    },
  ].filter(Boolean)

  return (
    <li className={`source-card${isOpen ? ' is-open' : ''}`}>
      <button
        type="button"
        className="source-card__trigger"
        aria-expanded={isOpen}
        aria-controls={detailsId}
        aria-label={`${documentTitle}, ${sectionLabel}. ${
          isOpen ? 'Hide' : 'Show'
        } section details`}
        onClick={() => setIsOpen((open) => !open)}
      >
        <span className="source-card__icon">
          <FileTextIcon size={17} />
        </span>

        <span className="source-card__summary">
          <span className="source-card__title">{documentTitle}</span>
          <span className="source-card__meta">
            {categoryLabel ? (
              <span className="source-card__category">{categoryLabel}</span>
            ) : null}
            <span className="source-card__page">{pageLabel}</span>
            {source.sectionHeading ? (
              <span className="source-card__section">{sectionLabel}</span>
            ) : null}
          </span>
        </span>

        <span className="source-card__toggle" aria-hidden="true">
          <ChevronDownIcon size={18} />
        </span>
      </button>

      <div className="source-card__details" id={detailsId} hidden={!isOpen}>
        <dl>
          {detailRows.map((row) => (
            <div className="source-card__row" key={row.label}>
              <dt>{row.label}</dt>
              <dd className={row.mono ? 'is-mono' : undefined}>{row.value}</dd>
            </div>
          ))}
        </dl>
      </div>
    </li>
  )
}

export default function SourceReferences({ sources, messageId }) {
  if (!sources || sources.length === 0) {
    return null
  }

  return (
    <section
      className="sources"
      aria-label={`Sources for this answer (${sources.length})`}
    >
      <div className="sources__header">
        <h4 className="sources__title">
          <FilesIcon size={16} />
          Sources
          <span className="sources__count">{sources.length}</span>
        </h4>
        <span className="sources__hint">Select a source to inspect</span>
      </div>

      <ol className="sources__list">
        {sources.map((source, index) => (
          <SourceCard
            key={source.id}
            source={source}
            messageId={messageId}
            index={index}
          />
        ))}
      </ol>
    </section>
  )
}
