import { useCallback, useEffect, useRef, useState } from 'react'
import { ChatApiError, sendChatMessage } from '../services/api.js'

function createMessageId(prefix) {
  if (typeof crypto !== 'undefined' && 'randomUUID' in crypto) {
    return `${prefix}-${crypto.randomUUID()}`
  }

  return `${prefix}-${Date.now()}-${Math.random().toString(16).slice(2)}`
}

const FALLBACK_ERROR_MESSAGE =
  'Something went wrong while preparing that answer. Please try again.'

export function useChat() {
  const [messages, setMessages] = useState([])
  const [conversationId, setConversationId] = useState(null)
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState(null)

  const abortRef = useRef(null)
  const loadingRef = useRef(false)
  const conversationIdRef = useRef(null)

  useEffect(() => {
    return () => {
      const controller = abortRef.current
      abortRef.current = null
      controller?.abort()
    }
  }, [])

  const sendQuestion = useCallback(async (rawQuestion, options = {}) => {
    const question = rawQuestion.trim()

    if (!question || loadingRef.current) {
      return false
    }

    const category = options.category ?? null
    const controller = new AbortController()

    loadingRef.current = true
    abortRef.current = controller
    setIsLoading(true)
    setError(null)

    if (!options.isRetry) {
      setMessages((currentMessages) => [
        ...currentMessages,
        {
          id: createMessageId('user'),
          role: 'user',
          content: question,
          createdAt: new Date().toISOString(),
        },
      ])
    }

    try {
      const response = await sendChatMessage({
        question,
        conversationId: conversationIdRef.current,
        category,
        signal: controller.signal,
      })

      if (controller.signal.aborted || abortRef.current !== controller) {
        return false
      }

      conversationIdRef.current = response.conversationId
      setConversationId(response.conversationId)
      setMessages((currentMessages) => [
        ...currentMessages,
        {
          id: createMessageId('assistant'),
          role: 'assistant',
          content: response.answer,
          sources: response.sources,
          abstained: response.abstained,
          createdAt: new Date().toISOString(),
        },
      ])
      setError(null)
      return true
    } catch (requestError) {
      if (
        requestError?.name === 'AbortError' ||
        controller.signal.aborted ||
        abortRef.current !== controller
      ) {
        return false
      }

      setError({
        message:
          requestError instanceof ChatApiError
            ? requestError.message
            : FALLBACK_ERROR_MESSAGE,
        question,
        category,
      })
      return false
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null
        loadingRef.current = false
        setIsLoading(false)
      }
    }
  }, [])

  const retry = useCallback(() => {
    if (!error || loadingRef.current) {
      return Promise.resolve(false)
    }

    return sendQuestion(error.question, {
      category: error.category,
      isRetry: true,
    })
  }, [error, sendQuestion])

  const reset = useCallback(() => {
    const controller = abortRef.current
    abortRef.current = null
    loadingRef.current = false
    conversationIdRef.current = null
    controller?.abort()

    setMessages([])
    setConversationId(null)
    setIsLoading(false)
    setError(null)
  }, [])

  return {
    messages,
    conversationId,
    isLoading,
    error,
    sendQuestion,
    retry,
    reset,
  }
}
