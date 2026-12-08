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
} from 'lucide-react'

import HomePage from './pages/HomePage'
import SetupPage from './pages/SetupPage'
import InterviewPage from './pages/InterviewPage'
import ReportPage from './pages/ReportPage'

function AppLayout() {
  const location = useLocation()

  const isInterviewPage =
    location.pathname.startsWith('/interview/')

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
            <Link
              to="/setup"
              className="inline-flex items-center gap-2 rounded-xl bg-teal-500 px-5 py-2.5 text-sm font-semibold text-slate-950 transition-colors hover:bg-teal-400"
            >
              Start Interview
              <ArrowRight size={16} />
            </Link>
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
            path="*"
            element={<Navigate to="/" replace />}
          />

        </Routes>

      </div>

      <footer className="border-t border-slate-800 py-6 text-center text-sm text-slate-500">
        HireLens AI · Evidence-based technical assessment
      </footer>

    </div>
  )
}

export default function App() {
  return (
    <BrowserRouter>
      <AppLayout />
    </BrowserRouter>
  )
}