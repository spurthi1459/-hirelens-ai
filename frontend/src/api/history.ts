import {
  authorizedHeaders,
  handleUnauthorized,
} from './session'

import type {
  InterviewStatus,
} from './types'

import {
  ApiError,
} from './client'


const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ||
  'http://127.0.0.1:8000'
).replace(/\/+$/, '')


export interface HistoryItem {

  id: string

  job_id: string
  resume_id: string
  job_title: string

  status: InterviewStatus

  duration_seconds: number | null
  end_reason: string | null

  created_at: string
  started_at: string | null
  ended_at: string | null

  has_transcript: boolean
  has_report: boolean
}


export interface HistoryResponse {

  items: HistoryItem[]

  offset: number
  limit: number

  has_more: boolean
}


export async function getInterviewHistory(
  offset = 0,
  limit = 10,
  status: InterviewStatus | 'all' = 'all',
  signal?: AbortSignal,
): Promise<HistoryResponse> {

  const params = new URLSearchParams({
    offset: String(offset),
    limit: String(limit),
  })

  if (status !== 'all') {
    params.set('status', status)
  }

  const controller = new AbortController()

  const cancelRequest = () => {
    controller.abort()
  }

  if (signal?.aborted) {
    controller.abort()
  } else {
    signal?.addEventListener(
      'abort',
      cancelRequest,
      { once: true },
    )
  }

  const timeout = window.setTimeout(
    () => controller.abort(),
    30000,
  )

  try {

    const headers = authorizedHeaders()

    const requestToken = headers
      .get('Authorization')
      ?.replace(/^Bearer /, '')

    const response = await fetch(
      `${API_BASE_URL}/interviews?${params.toString()}`,
      {
        method: 'GET',

        headers,

        signal: controller.signal,

        cache: 'no-store',
      },
    )

    const payload = await response
      .json()
      .catch(() => null)

    if (!response.ok) {

      handleUnauthorized(
        response.status,
        requestToken,
      )

      const detail =
        typeof payload?.detail === 'string'
          ? payload.detail
          : `Unable to load history (${response.status}).`

      throw new ApiError(
        detail,
        response.status,
      )
    }

    if (
      !payload ||
      !Array.isArray(payload.items) ||
      typeof payload.has_more !== 'boolean'
    ) {
      throw new ApiError(
        'Invalid interview history response.',
        response.status,
      )
    }

    return payload as HistoryResponse

  } catch (error) {

    if (error instanceof ApiError) {
      throw error
    }

    if (signal?.aborted) {
      throw error
    }

    if (
      error instanceof Error &&
      error.name === 'AbortError'
    ) {
      throw new ApiError(
        'Interview history request timed out.',
        408,
      )
    }

    throw new ApiError(
      'Unable to connect to the HireLens backend.',
      0,
    )

  } finally {

    window.clearTimeout(timeout)

    signal?.removeEventListener(
      'abort',
      cancelRequest,
    )
  }
}