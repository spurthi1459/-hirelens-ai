import { useState } from 'react'
import type { FormEvent } from 'react'

import {
  AudioLines,
  ArrowRight,
  Brain,
  FileText,
  LockKeyhole,
  Eye,
  EyeOff,
  Mic,
  LoaderCircle,
  AlertCircle,
} from 'lucide-react'

import { api } from '../api/client'
import { saveSession } from '../api/session'

export default function LoginPage() {
  const [accessCode, setAccessCode] = useState('')
  const [showCode, setShowCode] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  async function handleSubmit(
    event: FormEvent<HTMLFormElement>,
  ) {
    event.preventDefault()

    if (loading || !accessCode.trim()) return

    setLoading(true)
    setError('')

    try {
      const response = await api.login(
        accessCode.trim(),
      )

      saveSession(response)
      setAccessCode('')
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Unable to sign in.',
      )
    } finally {
      setLoading(false)
    }
  }

  const features = [
    { icon: Mic, label: 'Live voice' },
    { icon: Brain, label: 'Adaptive AI' },
    { icon: FileText, label: 'Assessment' },
  ]

  return (
    <main className="flex min-h-screen items-center justify-center px-5 py-12">

      <div className="w-full max-w-md">

        <div className="mb-8 text-center">

          <div className="mx-auto mb-5 flex h-16 w-16 items-center justify-center rounded-2xl bg-teal-500/10 text-teal-400">
            <AudioLines size={34} />
          </div>

          <h1 className="text-3xl font-bold text-white">
            HireLens
            <span className="text-teal-400">
              {' '}AI
            </span>
          </h1>

          <p className="mt-2 text-sm text-slate-500">
            Evidence-based technical assessment
          </p>

        </div>

        <section className="rounded-3xl border border-slate-800 bg-slate-900/60 p-7 shadow-xl">

          <h2 className="text-2xl font-semibold text-white">
            Welcome to HireLens
          </h2>

          <p className="mt-3 text-sm leading-relaxed text-slate-400">
            Enter your access code to experience an
            adaptive AI-powered technical interview.
          </p>

          <form
            onSubmit={handleSubmit}
            className="mt-7 space-y-5"
          >

            <div>
              <label
                htmlFor="access-code"
                className="mb-2 block text-sm font-medium text-slate-300"
              >
                Access code
              </label>

              <div className="flex items-center gap-3 rounded-xl border border-slate-700 bg-slate-950/60 px-4 py-3">

                <LockKeyhole
                  size={18}
                  className="shrink-0 text-slate-500"
                />

                <input
                  id="access-code"
                  type={showCode ? 'text' : 'password'}
                  value={accessCode}
                  onChange={(event) =>
                    setAccessCode(event.target.value)
                  }
                  placeholder="Enter your access code"
                  autoComplete="current-password"
                  autoCapitalize="none"
                  spellCheck={false}
                  maxLength={256}
                  required
                  disabled={loading}
                  className="min-w-0 flex-1 bg-transparent text-sm text-white outline-none placeholder:text-slate-600"
                />

                <button
                  type="button"
                  aria-label={
                    showCode
                      ? 'Hide access code'
                      : 'Show access code'
                  }
                  onClick={() =>
                    setShowCode(!showCode)
                  }
                  className="text-slate-500 hover:text-white"
                >
                  {showCode
                    ? <EyeOff size={18} />
                    : <Eye size={18} />}
                </button>

              </div>
            </div>

            {error && (
              <div
                role="alert"
                className="flex items-start gap-3 rounded-xl border border-red-500/30 bg-red-500/10 p-4 text-sm text-red-300"
              >
                <AlertCircle
                  size={18}
                  className="shrink-0"
                />
                {error}
              </div>
            )}

            <button
              type="submit"
              disabled={loading || !accessCode.trim()}
              className="flex w-full items-center justify-center gap-3 rounded-xl bg-teal-500 px-5 py-3.5 font-semibold text-slate-950 transition-colors hover:bg-teal-400 disabled:opacity-50"
            >
              {loading ? (
                <>
                  <LoaderCircle
                    size={18}
                    className="animate-spin"
                  />
                  Signing in...
                </>
              ) : (
                <>
                  Continue to HireLens
                  <ArrowRight size={18} />
                </>
              )}
            </button>

          </form>

          <div className="mt-7 grid grid-cols-3 gap-3 border-t border-slate-800 pt-6">

            {features.map(({ icon: Icon, label }) => (
              <div
                key={label}
                className="flex flex-col items-center gap-2 text-center"
              >
                <Icon
                  size={22}
                  className="text-teal-400"
                />

                <span className="text-xs text-slate-400">
                  {label}
                </span>
              </div>
            ))}

          </div>

        </section>

        <p className="mt-6 text-center text-xs leading-relaxed text-slate-500">
          Access is restricted to authorized users.
          Use sample or redacted resumes when evaluating
          the demo.
        </p>

      </div>

    </main>
  )
}
