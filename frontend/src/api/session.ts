export type AuthRole = 'owner' | 'demo'

export interface LoginResponse {
  access_token: string
  token_type: 'bearer'
  role: AuthRole
  session_id: string
  expires_in: number
}

export interface AuthSession {
  accessToken: string
  role: AuthRole
  sessionId: string
  expiresAt: number
}

const STORAGE_KEY = 'hirelens.auth.session'
const SESSION_EVENT = 'hirelens-session-changed'

function notifySessionChange() {
  window.dispatchEvent(new Event(SESSION_EVENT))
}

export function getSession(): AuthSession | null {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY)

    if (!raw) return null

    const value = JSON.parse(raw) as AuthSession

    if (
      typeof value.accessToken !== 'string' ||
      !value.accessToken ||
      typeof value.sessionId !== 'string' ||
      !value.sessionId ||
      !['owner', 'demo'].includes(value.role) ||
      !Number.isFinite(value.expiresAt) ||
      value.expiresAt <= Date.now()
    ) {
      return null
    }

    return value
  } catch {
    return null
  }
}

export function saveSession(
  response: LoginResponse,
): AuthSession {
  if (
    !response ||
    typeof response.access_token !== 'string' ||
    !response.access_token ||
    response.token_type !== 'bearer' ||
    !['owner', 'demo'].includes(response.role) ||
    typeof response.session_id !== 'string' ||
    !response.session_id ||
    !Number.isFinite(response.expires_in) ||
    response.expires_in <= 0 ||
    response.expires_in > 86400
  ) {
    throw new Error('Invalid authentication response.')
  }

  const session: AuthSession = {
    accessToken: response.access_token,
    role: response.role,
    sessionId: response.session_id,
    expiresAt: Date.now() + response.expires_in * 1000,
  }

  sessionStorage.setItem(
    STORAGE_KEY,
    JSON.stringify(session),
  )

  notifySessionChange()

  return session
}

export function clearSession(
  expectedToken?: string,
): void {
  if (
    expectedToken !== undefined &&
    getSession()?.accessToken !== expectedToken
  ) {
    return
  }

  sessionStorage.removeItem(STORAGE_KEY)
  notifySessionChange()
}

export function subscribeSession(
  listener: () => void,
): () => void {
  window.addEventListener(SESSION_EVENT, listener)

  return () => {
    window.removeEventListener(SESSION_EVENT, listener)
  }
}

export function authorizedHeaders(
  initial?: HeadersInit,
): Headers {
  const headers = new Headers(initial)
  const session = getSession()

  headers.set('Accept', 'application/json')

  if (session) {
    headers.set(
      'Authorization',
      `Bearer ${session.accessToken}`,
    )
  }

  return headers
}

export function handleUnauthorized(
  status: number,
  token?: string,
): void {
  if (status === 401 && token) {
    clearSession(token)
  }
}
