import {
  authorizedHeaders,
  handleUnauthorized,
} from './session'

import type {
  LoginResponse,
} from './session'

import type {
  HealthResponse,
  ReadinessResponse,
  JobCreate,
  JobResponse,
  ResumeResponse,
  InterviewCreate,
  InterviewResponse,
  InterviewTokenResponse,
  TranscriptResponse,
  ReportResponse,
} from './types'

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ||
  'http://127.0.0.1:8000'
).replace(/\/+$/, '')

export class ApiError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

function getErrorMessage(
  payload: unknown,
  fallback: string,
): string {
  if (
    typeof payload === 'object' &&
    payload !== null &&
    'detail' in payload
  ) {
    const detail = payload.detail

    if (typeof detail === 'string') {
      return detail
    }

    if (Array.isArray(detail)) {
      return detail
        .map((item) =>
          typeof item?.msg === 'string'
            ? item.msg
            : 'Invalid request value.',
        )
        .join('; ')
    }
  }

  return fallback
}

async function request<T>(
  path: string,
  options: RequestInit = {},
  timeoutMs = 30000,
): Promise<T> {
  const controller = new AbortController()

  const timeout = window.setTimeout(
    () => controller.abort(),
    timeoutMs,
  )

  try {
    const isLogin = path === '/auth/login'

    const headers = isLogin
      ? new Headers(options.headers)
      : authorizedHeaders(options.headers)

    headers.set('Accept', 'application/json')

    const requestToken = headers
      .get('Authorization')
      ?.replace(/^Bearer /, '')

    if (
      options.body &&
      !(options.body instanceof FormData)
    ) {
      headers.set('Content-Type', 'application/json')
    }

    const response = await fetch(
      `${API_BASE_URL}${path}`,
      {
        ...options,
        headers,
        signal: controller.signal,
        cache: 'no-store',
      },
    )

    const payload = await response
      .json()
      .catch(() => null)

    if (!response.ok) {
      if (!isLogin) {
        handleUnauthorized(
          response.status,
          requestToken,
        )
      }

      throw new ApiError(
        getErrorMessage(
          payload,
          `Request failed (${response.status}).`,
        ),
        response.status,
      )
    }

    if (payload === null) {
      throw new ApiError(
        'Invalid server response.',
        response.status,
      )
    }

    return payload as T
  } catch (error) {
    if (error instanceof ApiError) {
      throw error
    }

    if (
      error instanceof Error &&
      error.name === 'AbortError'
    ) {
      throw new ApiError('Request timed out.', 408)
    }

    throw new ApiError(
      'Unable to connect to the HireLens backend.',
      0,
    )
  } finally {
    window.clearTimeout(timeout)
  }
}

export const api = {
  login: (accessCode: string) =>
    request<LoginResponse>('/auth/login', {
      method: 'POST',
      body: JSON.stringify({
        access_code: accessCode,
      }),
    }),

  getSession: () =>
    request<{
      session_id: string
      role: 'owner' | 'demo'
    }>('/auth/me'),

  health: () =>
    request<HealthResponse>('/health'),

  readiness: () =>
    request<ReadinessResponse>('/ready'),

  createJob: (payload: JobCreate) =>
    request<JobResponse>('/jobs', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getJob: (id: string) =>
    request<JobResponse>(
      `/jobs/${encodeURIComponent(id)}`,
    ),

  listJobs: (offset = 0, limit = 20) =>
    request<JobResponse[]>(
      `/jobs?offset=${offset}&limit=${limit}`,
    ),

  uploadResume: (file: File) => {
    const formData = new FormData()

    formData.append('file', file)

    return request<ResumeResponse>(
      '/resumes/upload',
      {
        method: 'POST',
        body: formData,
      },
      120000,
    )
  },

  getResume: (id: string) =>
    request<ResumeResponse>(
      `/resumes/${encodeURIComponent(id)}`,
    ),

  createInterview: (payload: InterviewCreate) =>
    request<InterviewResponse>('/interviews', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getInterview: (id: string) =>
    request<InterviewResponse>(
      `/interviews/${encodeURIComponent(id)}`,
    ),

  createToken: (id: string) =>
    request<InterviewTokenResponse>(
      `/interviews/${encodeURIComponent(id)}/token`,
      { method: 'POST' },
    ),

  getTranscript: (id: string) =>
    request<TranscriptResponse>(
      `/interviews/${encodeURIComponent(id)}/transcript`,
    ),

  generateReport: (id: string) =>
    request<ReportResponse>(
      `/interviews/${encodeURIComponent(id)}/report`,
      { method: 'POST' },
      360000,
    ),

  getReport: (id: string) =>
    request<ReportResponse>(
      `/interviews/${encodeURIComponent(id)}/report`,
    ),
}