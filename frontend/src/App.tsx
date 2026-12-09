import {
  lazy,
  Suspense,
  useEffect,
  useState,
} from 'react'

import {
  BrowserRouter,
  Routes,
  Route,
  Navigate,
  Link,
  useLocation,
} from 'react-router-dom'

import {
  AudioLines,
  ArrowRight,
  History,
  LoaderCircle,
  LogOut,
} from 'lucide-react'

import HomePage from './pages/HomePage'
import LoginPage from './pages/LoginPage'

import {
  getSession,
  clearSession,
  subscribeSession,
} from './api/session'

import type {
  AuthSession,
} from './api/session'

import {
  api,
  ApiError,
} from './api/client'

const SetupPage = lazy(
  () => import('./pages/SetupPage'),
)

const InterviewPage = lazy(
  () => import('./pages/InterviewPage'),
)

const ReportPage = lazy(
  () => import('./pages/ReportPage'),
)

const HistoryPage = lazy(
  () => import('./pages/HistoryPage'),
)

function PageLoading() {
  return (
    <div
      role="status"
      className="flex min-h-80 flex-col items-center justify-center gap-4 text-slate-400"
    >
      <LoaderCircle
        size={32}
        className="animate-spin text-teal-400"
      />
      Loading page...
    </div>
  )
}

function AppLayout({
  session,
}: {
  session: AuthSession
}) {

  const location = useLocation()

  const isInterviewPage =
    location.pathname.startsWith('/interview/')

  const isHistoryPage =
    location.pathname === '/history'

  const brand = (
    <>
      <div className="rounded-xl bg-teal-500/10 p-2.5 text-teal-400">
        <AudioLines size={25} />
      </div>

      <div>
        <div className="text-lg font-bold text-white">
          HireLens
          <span className="text-teal-400">
            {' '}AI
          </span>
        </div>

        <div className="text-xs text-slate-500">
          Technical interview platform
        </div>
      </div>
    </>
  )

  return (
    <div className="flex min-h-screen flex-col">

      <header className="border-b border-slate-800 bg-slate-950/50">

        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-6 py-5">

          {isInterviewPage ? (
            <div className="flex items-center gap-3">
              {brand}
            </div>
          ) : (
            <Link
              to="/"
              className="flex items-center gap-3"
            >
              {brand}
            </Link>
          )}

          {!isInterviewPage && (

            <nav className="flex flex-wrap items-center gap-3">

              <Link
                to="/history"
                aria-current={
                  isHistoryPage ? 'page' : undefined
                }
                className={`inline-flex items-center gap-2 rounded-xl border px-4 py-2.5 text-sm font-medium transition-colors ${
                  isHistoryPage
                    ? 'border-teal-500/30 bg-teal-500/10 text-teal-400'
                    : 'border-slate-700 text-slate-300 hover:bg-slate-800'
                }`}
              >
                <History size={16} />
                Interview history
              </Link>

              <Link
                to="/setup"
                className="inline-flex items-center gap-2 rounded-xl bg-teal-500 px-5 py-2.5 text-sm font-semibold text-slate-950 transition-colors hover:bg-teal-400"
              >
                Start Interview
                <ArrowRight size={16} />
              </Link>

              <span className="rounded-lg bg-slate-800 px-3 py-2 text-xs font-medium text-slate-300">
                {session.role === 'owner'
                  ? 'Owner'
                  : 'Recruiter demo'}
              </span>

              <button
                type="button"
                onClick={() => clearSession()}
                className="inline-flex items-center gap-2 rounded-xl border border-slate-700 px-4 py-2.5 text-sm text-slate-400 hover:bg-slate-800 hover:text-white"
              >
                <LogOut size={16} />
                Logout
              </button>

            </nav>

          )}

          {isInterviewPage && (
            <div className="flex items-center gap-2 text-xs text-slate-400">

              <span className="h-2 w-2 rounded-full bg-teal-400" />

              Interview room

            </div>
          )}

        </div>

      </header>

      <div className="flex-1">

        <Suspense fallback={<PageLoading />}>

          <Routes>

            <Route
              path="/"
              element={<HomePage />}
            />

            <Route
              path="/setup"
              element={<SetupPage />}
            />

            <Route
              path="/interview/:interviewId"
              element={<InterviewPage />}
            />

            <Route
              path="/report/:interviewId"
              element={<ReportPage />}
            />

            <Route
              path="/history"
              element={<HistoryPage />}
            />

            <Route
              path="*"
              element={<Navigate to="/" replace />}
            />

          </Routes>

        </Suspense>

      </div>

      <footer className="border-t border-slate-800 py-6 text-center text-sm text-slate-500">
        HireLens AI &middot; Evidence-based technical assessment
      </footer>

    </div>
  )
}

function AuthGate() {
  const [session, setSession] =
    useState<AuthSession | null>(getSession)

  const [verifiedToken, setVerifiedToken] =
    useState<string | null>(null)

  const [verificationError, setVerificationError] =
    useState('')

  const [retry, setRetry] = useState(0)

  const token = session?.accessToken

  useEffect(() => {
    const sync = () => setSession(getSession())

    const unsubscribe = subscribeSession(sync)

    sync()

    return unsubscribe
  }, [])

  useEffect(() => {
    if (!session) return

    const timeout = window.setTimeout(
      () => clearSession(),
      Math.max(0, session.expiresAt - Date.now()),
    )

    return () => window.clearTimeout(timeout)
  }, [session])

  useEffect(() => {
    if (!token) return

    let active = true

    async function verify() {
      setVerificationError('')

      try {
        const identity = await api.getSession()

        if (!active) return

        const current = getSession()

        if (
          !current ||
          current.accessToken !== token
        ) {
          return
        }

        if (
          identity.session_id !== current.sessionId ||
          identity.role !== current.role
        ) {
          clearSession(token)
          return
        }

        setVerifiedToken(token)
      } catch (err) {
        if (!active) return

        if (
          err instanceof ApiError &&
          err.status === 401
        ) {
          clearSession(token)
          return
        }

        setVerificationError(
          err instanceof Error
            ? err.message
            : 'Unable to verify session.',
        )
      }
    }

    void verify()

    return () => {
      active = false
    }
  }, [token, retry])

  if (!session) {
    return <LoginPage />
  }

  if (verifiedToken !== token) {
    if (verificationError) {
      return (
        <main className="mx-auto max-w-md px-6 py-24 text-center">

          <h1 className="text-xl font-semibold text-white">
            Session verification unavailable
          </h1>

          <p className="mt-4 text-sm text-red-300">
            {verificationError}
          </p>

          <div className="mt-6 flex justify-center gap-3">

            <button
              type="button"
              onClick={() => {
                setVerificationError('')
                setRetry((value) => value + 1)
              }}
              className="rounded-xl bg-teal-500 px-5 py-3 text-sm font-semibold text-slate-950"
            >
              Retry
            </button>

            <button
              type="button"
              onClick={() => clearSession()}
              className="rounded-xl border border-slate-700 px-5 py-3 text-sm text-slate-300"
            >
              Logout
            </button>

          </div>
        </main>
      )
    }

    return <PageLoading />
  }

  return (
    <AppLayout
      key={session.sessionId}
      session={session}
    />
  )
}

export default function App() {
  return (
    <BrowserRouter>
      <AuthGate />
    </BrowserRouter>
  )
}