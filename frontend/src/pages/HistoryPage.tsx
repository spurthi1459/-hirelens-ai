import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'

import {
  History,
  Plus,
  RefreshCw,
  ChevronLeft,
  ChevronRight,
  FileText,
  Clock,
  AlertCircle,
  LoaderCircle,
  ArrowRight,
} from 'lucide-react'

import {
  getInterviewHistory,
} from '../api/history'

import type {
  HistoryResponse,
  HistoryItem,
} from '../api/history'

import type {
  InterviewStatus,
} from '../api/types'

const PAGE_SIZE = 10

type StatusFilter = InterviewStatus | 'all'

const statusLabels: Record<InterviewStatus, string> = {
  created: 'Created',
  in_progress: 'In progress',
  completed: 'Completed',
  cancelled: 'Cancelled',
  failed: 'Failed',
}

const statusStyles: Record<InterviewStatus, string> = {
  created: 'bg-slate-700/50 text-slate-300',
  in_progress: 'bg-blue-500/10 text-blue-400',
  completed: 'bg-emerald-500/10 text-emerald-400',
  cancelled: 'bg-amber-500/10 text-amber-400',
  failed: 'bg-red-500/10 text-red-400',
}

function formatDuration(
  seconds: number | null,
): string {

  if (
    seconds === null ||
    !Number.isFinite(seconds) ||
    seconds < 0
  ) {
    return 'Not available'
  }

  const total = Math.round(seconds)

  const minutes = Math.floor(total / 60)
  const remaining = total % 60

  return `${minutes} min ${remaining} sec`
}

function formatDate(value: string): string {

  const date = new Date(value)

  if (Number.isNaN(date.getTime())) {
    return 'Unknown date'
  }

  return date.toLocaleString(undefined, {
    dateStyle: 'medium',
    timeStyle: 'short',
  })
}

function HistoryAction({
  item,
}: {
  item: HistoryItem
}) {

  const buttonClass =
    'inline-flex items-center justify-center gap-2 rounded-lg border border-teal-500/30 px-4 py-2 text-sm font-medium text-teal-400 transition-colors hover:bg-teal-500/10'

  if (item.status === 'created') {
    return (
      <Link
        to={`/interview/${item.id}`}
        className={buttonClass}
      >
        Join interview
        <ArrowRight size={16} />
      </Link>
    )
  }

  if (item.status === 'in_progress') {
    return (
      <span className="text-sm text-slate-400">
        Session active
      </span>
    )
  }

  if (item.has_report) {
    return (
      <Link
        to={`/report/${item.id}`}
        className={buttonClass}
      >
        <FileText size={16} />
        View report
      </Link>
    )
  }

  if (item.has_transcript) {
    return (
      <Link
        to={`/interview/${item.id}`}
        className={buttonClass}
      >
        <FileText size={16} />
        Generate report
      </Link>
    )
  }

  return (
    <span className="text-sm text-slate-500">
      Report unavailable
    </span>
  )
}

export default function HistoryPage() {

  const [data, setData] =
    useState<HistoryResponse | null>(null)

  const [status, setStatus] =
    useState<StatusFilter>('all')

  const [page, setPage] = useState(0)

  const [refreshCount, setRefreshCount] =
    useState(0)

  const [loading, setLoading] =
    useState(true)

  const [error, setError] =
    useState('')

  useEffect(() => {

    const controller = new AbortController()

    let active = true

    async function loadHistory() {

      try {
        const result = await getInterviewHistory(
          page * PAGE_SIZE,
          PAGE_SIZE,
          status,
          controller.signal,
        )

        if (!active) return

        setData(result)
        setError('')

      } catch (err) {

        if (!active) return

        setData(null)

        setError(
          err instanceof Error
            ? err.message
            : 'Unable to load interview history.',
        )

      } finally {

        if (active) {
          setLoading(false)
        }
      }
    }

    void loadHistory()

    return () => {
      active = false
      controller.abort()
    }

  }, [page, status, refreshCount])

  function prepareRequest() {
    setLoading(true)
    setError('')
    setData(null)
  }

  function refresh() {
    prepareRequest()
    setRefreshCount((value) => value + 1)
  }

  function changeStatus(value: StatusFilter) {

    if (value === status) return

    prepareRequest()
    setPage(0)
    setStatus(value)
  }

  function changePage(value: number) {

    if (value < 0 || value === page) return

    prepareRequest()
    setPage(value)
  }

  return (
    <main className="mx-auto w-full max-w-6xl px-6 py-12">

      <section className="mb-10 flex flex-wrap items-center justify-between gap-5">

        <div>
          <div className="mb-3 flex items-center gap-2 text-sm text-teal-400">
            <History size={18} />
            Interview management
          </div>

          <h1 className="text-3xl font-bold text-white sm:text-4xl">
            Interview history
          </h1>

          <p className="mt-3 text-slate-400">
            Review previous interviews and access
            evidence-based assessment reports.
          </p>
        </div>

        <Link
          to="/setup"
          className="inline-flex items-center gap-2 rounded-xl bg-teal-500 px-5 py-3 font-semibold text-slate-950 hover:bg-teal-400"
        >
          <Plus size={18} />
          New interview
        </Link>

      </section>

      <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 sm:p-6">

        <div className="mb-6 flex flex-wrap items-end justify-between gap-4">

          <div>
            <label
              htmlFor="status-filter"
              className="mb-2 block text-sm text-slate-400"
            >
              Filter by status
            </label>

            <select
              id="status-filter"
              value={status}
              onChange={(event) =>
                changeStatus(
                  event.target.value as StatusFilter,
                )
              }
              className="rounded-lg border border-slate-700 bg-slate-950 px-4 py-2.5 text-sm text-slate-200"
            >
              <option value="all">
                All statuses
              </option>

              {Object.entries(statusLabels).map(
                ([value, label]) => (
                  <option
                    key={value}
                    value={value}
                  >
                    {label}
                  </option>
                ),
              )}
            </select>
          </div>

          <button
            type="button"
            onClick={refresh}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-700 px-4 py-2.5 text-sm text-slate-300 hover:bg-slate-800 disabled:opacity-50"
          >
            <RefreshCw
              size={16}
              className={loading ? 'animate-spin' : ''}
            />
            Refresh
          </button>

        </div>

        {loading && (
          <div
            role="status"
            className="flex flex-col items-center gap-4 py-20 text-slate-400"
          >
            <LoaderCircle
              size={32}
              className="animate-spin text-teal-400"
            />
            Loading interview history...
          </div>
        )}

        {!loading && error && (
          <div
            role="alert"
            className="rounded-xl border border-red-500/20 bg-red-500/5 p-6"
          >
            <div className="flex items-center gap-2 text-red-400">
              <AlertCircle size={20} />
              Unable to load history
            </div>

            <p className="mt-3 text-sm text-slate-400">
              {error}
            </p>

            <button
              type="button"
              onClick={refresh}
              className="mt-4 text-sm font-medium text-teal-400"
            >
              Try again
            </button>
          </div>
        )}

        {!loading && !error && data && (
          <>
            {data.items.length === 0 ? (
              <div className="py-16 text-center">

                <History
                  size={40}
                  className="mx-auto mb-4 text-slate-600"
                />

                <h2 className="font-semibold text-white">
                  No interviews found
                </h2>

                <p className="mt-2 text-sm text-slate-400">
                  {status === 'all'
                    ? 'Create an interview to get started.'
                    : 'No interviews match the selected status.'}
                </p>

                {status !== 'all' && (
                  <button
                    type="button"
                    onClick={() => changeStatus('all')}
                    className="mt-4 text-sm text-teal-400"
                  >
                    Clear filter
                  </button>
                )}

              </div>
            ) : (
              <div className="space-y-4">

                {data.items.map((item) => (
                  <article
                    key={item.id}
                    className="rounded-xl border border-slate-800 bg-slate-950/50 p-5"
                  >

                    <div className="flex flex-wrap items-start justify-between gap-5">

                      <div className="min-w-0 flex-1">

                        <div className="flex flex-wrap items-center gap-3">

                          <h2 className="break-words font-semibold text-white">
                            {item.job_title}
                          </h2>

                          <span
                            className={`rounded-full px-3 py-1 text-xs ${statusStyles[item.status]}`}
                          >
                            {statusLabels[item.status]}
                          </span>

                        </div>

                        <div className="mt-3 flex flex-wrap gap-x-6 gap-y-2 text-sm text-slate-400">

                          <span>
                            {formatDate(item.created_at)}
                          </span>

                          <span className="flex items-center gap-2">
                            <Clock size={15} />
                            {formatDuration(
                              item.duration_seconds,
                            )}
                          </span>

                        </div>

                        <div className="mt-3 flex flex-wrap gap-4 text-xs">

                          <span
                            className={
                              item.has_transcript
                                ? 'text-emerald-400'
                                : 'text-slate-500'
                            }
                          >
                            {item.has_transcript
                              ? 'Transcript saved'
                              : 'No transcript'}
                          </span>

                          <span
                            className={
                              item.has_report
                                ? 'text-teal-400'
                                : 'text-slate-500'
                            }
                          >
                            {item.has_report
                              ? 'Report available'
                              : 'No report'}
                          </span>

                        </div>

                        <p className="mt-3 break-all text-xs text-slate-600">
                          Session: {item.id}
                        </p>

                      </div>

                      <HistoryAction item={item} />

                    </div>

                  </article>
                ))}

              </div>
            )}

            <div className="mt-6 flex flex-wrap items-center justify-between gap-4 border-t border-slate-800 pt-5">

              <p className="text-sm text-slate-400">
                Page {page + 1}
                {' · '}
                {data.items.length} interviews shown
              </p>

              <div className="flex gap-2">

                <button
                  type="button"
                  onClick={() => changePage(page - 1)}
                  disabled={page === 0}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-700 px-3 py-2 text-sm text-slate-300 hover:bg-slate-800 disabled:opacity-30"
                >
                  <ChevronLeft size={16} />
                  Previous
                </button>

                <button
                  type="button"
                  onClick={() => changePage(page + 1)}
                  disabled={!data.has_more}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-700 px-3 py-2 text-sm text-slate-300 hover:bg-slate-800 disabled:opacity-30"
                >
                  Next
                  <ChevronRight size={16} />
                </button>

              </div>

            </div>

          </>
        )}

      </section>

      <p className="mt-6 text-xs leading-relaxed text-slate-500">
        Interview records contain assessment information.
        Access and share reports only with authorized people.
      </p>

    </main>
  )
}