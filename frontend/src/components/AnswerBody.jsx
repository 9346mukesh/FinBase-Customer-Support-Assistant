import { Fragment } from 'react'

const BULLET_PATTERN = /^\s*[-*•]\s+(.+)$/
const NUMBERED_PATTERN = /^\s*(\d+)[.)]\s+(.+)$/
const HEADING_PATTERN = /^\s*#{1,6}\s+(.+?)\s*#*\s*$/

function renderInline(text, keyPrefix) {
  const parts = text.split(/(\*\*[^*\n]+\*\*)/g).filter(Boolean)

  return parts.map((part, index) => {
    const isBold =
      part.startsWith('**') && part.endsWith('**') && part.length > 4

    if (isBold) {
      return (
        <strong key={`${keyPrefix}-${index}`}>{part.slice(2, -2)}</strong>
      )
    }

    return <Fragment key={`${keyPrefix}-${index}`}>{part}</Fragment>
  })
}

function parseBlocks(rawText) {
  const blocks = []
  const lines = rawText.replace(/\r\n?/g, '\n').split('\n')

  let paragraph = []
  let list = null

  const flushParagraph = () => {
    if (paragraph.length > 0) {
      blocks.push({ type: 'paragraph', text: paragraph.join(' ') })
      paragraph = []
    }
  }

  const flushList = () => {
    if (list) {
      blocks.push(list)
      list = null
    }
  }

  for (const rawLine of lines) {
    const line = rawLine.trim()

    if (!line) {
      flushParagraph()
      flushList()
      continue
    }

    const headingMatch = line.match(HEADING_PATTERN)
    if (headingMatch) {
      flushParagraph()
      flushList()
      blocks.push({ type: 'heading', text: headingMatch[1] })
      continue
    }

    const bulletMatch = line.match(BULLET_PATTERN)
    if (bulletMatch) {
      flushParagraph()
      if (!list || list.type !== 'unordered') {
        flushList()
        list = { type: 'unordered', items: [] }
      }
      list.items.push(bulletMatch[1])
      continue
    }

    const numberedMatch = line.match(NUMBERED_PATTERN)
    if (numberedMatch) {
      flushParagraph()
      if (!list || list.type !== 'ordered') {
        flushList()
        list = { type: 'ordered', items: [] }
      }
      list.items.push(numberedMatch[2])
      continue
    }

    flushList()
    paragraph.push(line)
  }

  flushParagraph()
  flushList()

  return blocks
}

export default function AnswerBody({ text }) {
  const blocks = parseBlocks(text)

  return (
    <div className="answer-body">
      {blocks.map((block, index) => {
        const blockKey = `${block.type}-${index}`

        if (block.type === 'heading') {
          return (
            <h3 className="answer-heading" key={blockKey}>
              {renderInline(block.text, blockKey)}
            </h3>
          )
        }

        if (block.type === 'unordered') {
          return (
            <ul key={blockKey}>
              {block.items.map((item, itemIndex) => (
                <li key={`${blockKey}-${itemIndex}`}>
                  {renderInline(item, `${blockKey}-${itemIndex}`)}
                </li>
              ))}
            </ul>
          )
        }

        if (block.type === 'ordered') {
          return (
            <ol key={blockKey}>
              {block.items.map((item, itemIndex) => (
                <li key={`${blockKey}-${itemIndex}`}>
                  {renderInline(item, `${blockKey}-${itemIndex}`)}
                </li>
              ))}
            </ol>
          )
        }

        return <p key={blockKey}>{renderInline(block.text, blockKey)}</p>
      })}
    </div>
  )
}
