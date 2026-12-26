const DEFAULT_API_BASE_URL = 'http://localhost:8000'

export class ChatApiError extends Error {
  constructor(message, { status = null, cause = null } = {}) {
    super(message, cause ? { cause } : undefined)
    this.name = 'ChatApiError'
    this.status = status
  }
}

function getApiBaseUrl() {
  const configuredBaseUrl = import.meta.env.VITE_API_BASE_URL?.trim()

  return (configuredBaseUrl || DEFAULT_API_BASE_URL).replace(/\/+$/, '')
}

function cleanText(value) {
  if (typeof value !== 'string') {
    return null
  }

  const cleanedValue = value.trim()
  return cleanedValue || null
}

function normalizeSource(source, index) {
  if (!source || typeof source !== 'object') {
    return null
  }

  const file = cleanText(source.source) || 'Unknown document'

  return {
    id: `${file}-${source.page ?? 'no-page'}-${index}`,
    file,
    page: Number.isInteger(source.page) ? source.page : null,
    category: cleanText(source.category),
    sectionHeading: cleanText(source.section_heading),
    policyReference: cleanText(source.policy_reference),
    clauseReference: cleanText(source.clause_reference),
  }
}

function getErrorDetail(payload) {
  if (!payload || typeof payload !== 'object') {
    return null
  }

  if (typeof payload.detail === 'string') {
    return cleanText(payload.detail)
  }

  if (Array.isArray(payload.detail)) {
    const firstMessage = payload.detail.find(
      (item) => item && typeof item.msg === 'string',
    )?.msg

    return cleanText(firstMessage)
  }

  return null
}

/**
 * Send one customer question to POST /api/chat.
 * The caller owns the AbortSignal so a conversation can be cancelled.
 */
export async function sendChatMessage({
  question,
  conversationId,
  category,
  signal,
}) {
  const requestBody = { question }

  if (conversationId) {
    requestBody.conversation_id = conversationId
  }

  if (category) {
    requestBody.category = category
  }

  let response

  try {
    response = await fetch(`${getApiBaseUrl()}/api/chat`, {
      method: 'POST',
      headers: {
        Accept: 'application/json',
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(requestBody),
      signal,
    })
  } catch (error) {
    if (error?.name === 'AbortError') {
      throw error
    }

    throw new ChatApiError(
      "Can't reach the FinBase support service. Check that the backend is running, then try again.",
      { cause: error },
    )
  }

  let payload = null

  try {
    payload = await response.json()
  } catch {
    payload = null
  }

  if (!response.ok) {
    const detail = getErrorDetail(payload)

    throw new ChatApiError(
      detail ||
        (response.status === 422
          ? 'Please check your question and try again.'
          : 'The support service could not answer that right now. Please try again.'),
      { status: response.status },
    )
  }

  if (
    !payload ||
    typeof payload !== 'object' ||
    typeof payload.answer !== 'string' ||
    typeof payload.conversation_id !== 'string' ||
    !payload.conversation_id.trim()
  ) {
    throw new ChatApiError(
      'The support service returned an unexpected response. Please try again.',
      { status: response.status },
    )
  }

  const sources = Array.isArray(payload.sources)
    ? payload.sources
        .map((source, index) => normalizeSource(source, index))
        .filter(Boolean)
    : []

  return {
    answer: payload.answer,
    sources,
    abstained: Boolean(payload.abstained),
    conversationId: payload.conversation_id,
  }
}
