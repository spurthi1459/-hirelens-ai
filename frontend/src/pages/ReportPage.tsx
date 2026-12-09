import { useEffect, useState, useRef } from 'react'
import { Link, useParams } from 'react-router-dom'

import {
  ArrowLeft,
  ArrowRight,
  FileText,
  LoaderCircle,
  AlertCircle,
  CheckCircle2,
  ShieldCheck,
  Target,
  BrainCircuit,
  RefreshCw,
} from 'lucide-react'

import { api, ApiError } from '../api/client'
import type { ReportResponse } from '../api/types'

type Data = Record<string, unknown>

function object(value: unknown): Data {
  return typeof value === 'object' &&
    value !== null &&
    !Array.isArray(value)
    ? (value as Data)
    : {}
}

function items(value: unknown): unknown[] {
  return Array.isArray(value) ? value : []
}

function text(value: unknown, fallback = ''): string {
  return typeof value === 'string' ? value : fallback
}

function number(value: unknown): number | null {
  return typeof value === 'number' &&
    Number.isFinite(value)
    ? value
    : null
}

function label(value: string): string {
  return value
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (char) => char.toUpperCase())
}

function score(value: unknown): string {
  const result = number(value)

  return result === null
    ? 'Not scored'
    : `${result.toFixed(2)} / 4`
}

function count(value: unknown): string {
  return number(value)?.toString() ?? '—'
}

function ScoreBar({
  value,
  maximum = 4,
}: {
  value: unknown
  maximum?: number
}) {
  const result = number(value)

  if (result === null) {
    return (
      <p className="text-xs text-slate-500">
        No score available
      </p>
    )
  }

  const percentage = Math.max(
    0,
    Math.min(100, (result / maximum) * 100),
  )

  return (
    <div className="h-2 overflow-hidden rounded-full bg-slate-800">
      <div
        className="h-full rounded-full bg-teal-400 transition-all"
        style={{ width: `${percentage}%` }}
      />
    </div>
  )
}

function Metric({
  title,
  value,
  description,
}: {
  title: string
  value: string
  description: string
}) {
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
      <p className="text-sm text-slate-400">
        {title}
      </p>

      <p className="mt-3 text-3xl font-bold text-teal-400">
        {value}
      </p>

      <p className="mt-2 text-xs leading-relaxed text-slate-500">
        {description}
      </p>
    </div>
  )
}

function Findings({
  title,
  values,
  positive,
}: {
  title: string
  values: unknown[]
  positive: boolean
}) {
  return (
    <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6">

      <h2 className="flex items-center gap-2 text-lg font-semibold text-white">
        {positive ? (
          <CheckCircle2
            size={20}
            className="text-teal-400"
          />
        ) : (
          <Target
            size={20}
            className="text-amber-400"
          />
        )}

        {title}
      </h2>

      {values.length === 0 ? (
        <p className="mt-4 text-sm text-slate-400">
          No findings recorded in this category.
        </p>
      ) : (
        <div className="mt-5 space-y-4">

          {values.map((value, index) => {
            const finding = object(value)

            return (
              <div
                key={index}
                className="rounded-xl border border-slate-800 bg-slate-950/50 p-4"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">

                  <p className="font-medium text-white">
                    {text(finding.skill)}
                  </p>

                  <span className="text-sm text-slate-400">
                    {score(finding.score)}
                  </span>

                </div>

                <p className="mt-1 text-xs text-teal-400">
                  {label(text(finding.criterion))}
                </p>

                <p className="mt-3 text-sm leading-relaxed text-slate-300">
                  {text(finding.description)}
                </p>

                {text(finding.quote) && (
                  <blockquote className="mt-4 border-l-2 border-teal-500/40 pl-3 text-sm italic leading-relaxed text-slate-400">
                    “{text(finding.quote)}”
                  </blockquote>
                )}

                <p className="mt-3 text-xs text-slate-500">
                  Question {count(finding.question_number)}
                  {' · '}
                  Turn {count(finding.turn)}
                </p>

              </div>
            )
          })}

        </div>
      )}

    </section>
  )
}

export default function ReportPage() {
  const { interviewId } = useParams<{
    interviewId: string
  }>()

  return (
    <ReportSession
      key={interviewId}
      interviewId={interviewId || ''}
    />
  )
}

function ReportSession({
  interviewId,
}: {
  interviewId: string
}) {
  const [response, setResponse] =
    useState<ReportResponse | null>(null)

  const [loading, setLoading] = useState(true)
  const [generating, setGenerating] = useState(false)
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)

  const generatingRef = useRef(false)

  useEffect(() => {
    let active = true

    async function loadReport() {
      try {
        if (!interviewId) {
          throw new Error('Interview ID is missing.')
        }

        const existing =
          await api.getReport(interviewId)

        if (active) {
          setResponse(existing)
          setError('')
        }
      } catch (err) {
        if (!active) return

        if (
          err instanceof ApiError &&
          err.status === 404
        ) {
          setResponse(null)
          setError('')
        } else {
          setError(
            err instanceof Error
              ? err.message
              : 'Unable to load report.',
          )
        }
      } finally {
        if (active) {
          setLoading(false)
        }
      }
    }

    void loadReport()

    return () => {
      active = false
    }
  }, [interviewId, attempt])

  async function generateReport() {
    if (generatingRef.current || !interviewId) {
      return
    }

    generatingRef.current = true

    setGenerating(true)
    setError('')

    try {
      const result =
        await api.generateReport(interviewId)

      setResponse(result)
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Report generation failed.',
      )
    } finally {
      generatingRef.current = false
      setGenerating(false)
    }
  }

  function refreshReport() {
    setLoading(true)
    setError('')
    setAttempt((previous) => previous + 1)
  }

  if (loading) {
    return (
      <main className="flex min-h-96 items-center justify-center gap-3 text-slate-400">
        <LoaderCircle
          size={24}
          className="animate-spin text-teal-400"
        />

        Loading assessment report...
      </main>
    )
  }

  if (!response) {
    return (
      <main className="mx-auto max-w-2xl px-6 py-16">

        <section className="rounded-3xl border border-slate-800 bg-slate-900/60 p-8 text-center">

          <div className="mx-auto mb-6 flex h-24 w-24 items-center justify-center rounded-full bg-teal-500/10">

            {generating ? (
              <LoaderCircle
                size={40}
                className="animate-spin text-teal-400"
              />
            ) : (
              <FileText
                size={40}
                className="text-teal-400"
              />
            )}

          </div>

          <h1 className="text-3xl font-bold text-white">
            {generating
              ? 'Analyzing your interview'
              : 'Generate assessment report'}
          </h1>

          <p className="mt-4 leading-relaxed text-slate-400">
            HireLens evaluates your technical responses
            using the saved interview evidence.
          </p>

          {generating && (
            <div className="mt-6 rounded-xl border border-teal-500/20 bg-teal-500/5 p-5">

              <p className="font-medium text-teal-400">
                Report generation in progress
              </p>

              <p className="mt-2 text-sm text-slate-400">
                This may take several minutes.
                Please keep this page open.
              </p>

              <div className="mt-4 space-y-2 text-sm text-slate-400">
                <p>Analyzing technical evidence</p>
                <p>Evaluating assessment criteria</p>
                <p>Preparing follow-up questions</p>
              </div>

            </div>
          )}

          {error && (
            <div
              role="alert"
              className="mt-6 rounded-xl border border-red-500/30 bg-red-500/10 p-4 text-left text-sm text-red-300"
            >
              <AlertCircle
                size={20}
                className="mb-2"
              />

              {error}

              <p className="mt-3 text-slate-400">
                If generation was interrupted, check
                for a saved report before retrying.
              </p>
            </div>
          )}

          <button
            type="button"
            disabled={generating}
            onClick={() => void generateReport()}
            className="mt-8 inline-flex w-full items-center justify-center gap-3 rounded-xl bg-teal-500 px-6 py-4 font-semibold text-slate-950 hover:bg-teal-400 disabled:cursor-not-allowed disabled:opacity-40"
          >
            {generating ? (
              <>
                <LoaderCircle
                  size={20}
                  className="animate-spin"
                />
                Generating report...
              </>
            ) : (
              <>
                <BrainCircuit size={20} />
                {error
                  ? 'Retry report generation'
                  : 'Generate report'}
              </>
            )}
          </button>

          <button
            type="button"
            disabled={generating}
            onClick={refreshReport}
            className="mt-4 inline-flex items-center gap-2 text-sm text-slate-400 hover:text-white disabled:opacity-40"
          >
            <RefreshCw size={16} />
            Check for saved report
          </button>

          {!generating && (
            <Link
              to={`/interview/${interviewId}`}
              className="mt-6 flex items-center justify-center gap-2 text-sm text-teal-400"
            >
              <ArrowLeft size={16} />
              Return to interview summary
            </Link>
          )}

        </section>

      </main>
    )
  }

  const report = object(response.report_data)
  const interview = object(report.interview)
  const evaluation = object(report.evaluation)
  const summary = object(report.summary)
  const coverage = object(report.coverage)
  const completeness = object(report.completeness)
  const completenessStatus = text(completeness.status)
  const skills = object(report.skills)
  const criterionSummary =
    object(summary.criterion_summary)

  const assessedPercent =
    number(coverage.skill_assessment_percent)

  const criterionPercent =
    number(coverage.criterion_scoring_percent)

  const observedScore =
    number(summary.overall_score)

  const maximumScore =
    number(summary.maximum_score) ?? 4

  const priorityOrder: Record<string, number> = {
    must: 0,
    should: 1,
    nice: 2,
  }

  const sortedSkills = Object.entries(skills).sort(
    ([nameA, valueA], [nameB, valueB]) =>
      (
        priorityOrder[text(object(valueA).priority)]
        ?? 3
      ) -
        (
          priorityOrder[text(object(valueB).priority)]
          ?? 3
        ) ||
      nameA.localeCompare(nameB),
  )

  return (
    <main className="mx-auto max-w-6xl px-6 py-12">

      <div className="flex flex-wrap items-center justify-between gap-4">

        <div>
          <p className="flex items-center gap-2 text-sm text-teal-400">
            <FileText size={18} />
            Evidence-based assessment
          </p>

          <h1 className="mt-3 text-3xl font-bold text-white">
            Interview assessment report
          </h1>

          <p className="mt-2 text-slate-400">
            {text(interview.job_title, 'Technical interview')}
          </p>
        </div>

        <Link
          to="/setup"
          className="inline-flex items-center gap-2 rounded-xl bg-teal-500 px-5 py-3 text-sm font-semibold text-slate-950 hover:bg-teal-400"
        >
          New interview
          <ArrowRight size={16} />
        </Link>

      </div>

      <section className="mt-8 rounded-2xl border border-amber-500/20 bg-amber-500/5 p-5">

        <h2 className="flex items-center gap-2 font-semibold text-amber-300">
          <ShieldCheck size={20} />
          Assessment interpretation
        </h2>

        {completenessStatus && (
          <div className="mt-4">
            <p className="text-sm text-slate-400">
              Assessment completeness
            </p>

            <p className="mt-1 text-xl font-semibold text-white">
              {label(completenessStatus)}
            </p>

            <p className="mt-2 text-sm leading-relaxed text-slate-300">
              {text(completeness.description)}
            </p>

            <p className="mt-3 text-sm text-slate-400">
              Required skills with broader evidence:
              {' '}
              {count(completeness.broader_required_skills)}
              {' / '}
              {count(completeness.required_skills)}
            </p>
          </div>
        )}

        {!completenessStatus && (
          <p className="mt-3 text-sm text-slate-400">
            Detailed completeness metrics are unavailable
            for this earlier report.
          </p>
        )}

        <p className="mt-3 text-sm leading-relaxed text-slate-300">
          Scores describe demonstrated performance on
          assessed topics only. Overall candidate proficiency
          has not been established by this report.
          Missing evidence must not be interpreted as poor
          technical ability.
        </p>

      </section>

      <div className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">

        <Metric
          title="Observed performance"
          value={
            observedScore === null
              ? 'Not scored'
              : `${observedScore.toFixed(2)} / ${maximumScore}`
          }
          description="Average of scored skill assessments"
        />

        <Metric
          title="Skill coverage"
          value={
            assessedPercent === null
              ? '—'
              : `${assessedPercent}%`
          }
          description={`${count(coverage.assessed_skills)} of ${count(coverage.total_skills)} skills assessed`}
        />

        <Metric
          title="Criterion coverage"
          value={
            criterionPercent === null
              ? '—'
              : `${criterionPercent}%`
          }
          description={`${count(coverage.criteria_scored)} of ${count(coverage.criteria_total)} criteria scored`}
        />

        <Metric
          title="Questions answered"
          value={`${count(interview.questions_answered)} / ${count(interview.questions_asked)}`}
          description="Answered questions recorded in the transcript"
        />

      </div>

      <section className="mt-8 rounded-2xl border border-slate-800 bg-slate-900/60 p-6">

        <h2 className="text-lg font-semibold text-white">
          Assessment coverage
        </h2>

        <div className="mt-6 space-y-5">

          <div>
            <div className="mb-2 flex justify-between text-sm text-slate-300">
              <span>Skills assessed</span>
              <span>{assessedPercent ?? '—'}%</span>
            </div>

            <ScoreBar
              value={assessedPercent}
              maximum={100}
            />
          </div>

          <div>
            <div className="mb-2 flex justify-between text-sm text-slate-300">
              <span>
                {completenessStatus
                  ? 'Required skills assessed (must + should)'
                  : 'Required skills assessed (original report)'}
              </span>

              <span>
                {count(coverage.assessed_required_skills)}
                {' / '}
                {count(coverage.required_skills)}
              </span>
            </div>

            <ScoreBar
              value={coverage.required_skill_coverage_percent}
              maximum={100}
            />
          </div>

          <div>
            <div className="mb-2 flex justify-between text-sm text-slate-300">
              <span>Criteria scored</span>
              <span>{criterionPercent ?? '—'}%</span>
            </div>

            <ScoreBar
              value={criterionPercent}
              maximum={100}
            />
          </div>

        </div>

      </section>

      <section className="mt-8 rounded-2xl border border-slate-800 bg-slate-900/60 p-6">

        <h2 className="text-lg font-semibold text-white">
          Evaluation dimensions
        </h2>

        <div className="mt-6 grid gap-5 sm:grid-cols-2">

          {Object.entries(criterionSummary).map(
            ([name, value]) => {
              const criterion = object(value)

              return (
                <div
                  key={name}
                  className="rounded-xl bg-slate-950/50 p-5"
                >
                  <p className="text-sm font-medium text-slate-300">
                    {label(name)}
                  </p>

                  <p className="my-3 text-xl font-bold text-white">
                    {score(criterion.score)}
                  </p>

                  <ScoreBar value={criterion.score} />

                  <p className="mt-3 text-xs text-slate-500">
                    {count(criterion.skills_scored)}
                    {' of '}
                    {count(criterion.skills_total)}
                    {' skills scored'}
                  </p>

                </div>
              )
            },
          )}

        </div>

      </section>

      <section className="mt-10">

        <h2 className="text-xl font-semibold text-white">
          Individual skill assessments
        </h2>

        <div className="mt-5 space-y-5">

          {sortedSkills.map(([name, value]) => {
            const skill = object(value)

            return (
              <details
                key={name}
                className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6"
              >

                <summary className="cursor-pointer">

                  <div className="inline-flex w-[95%] flex-wrap items-center justify-between gap-3 align-middle">

                    <div>
                      <h3 className="font-semibold text-white">
                        {name}
                      </h3>

                      <p className="mt-1 text-xs text-slate-400">
                        {label(text(skill.priority))}
                        {' · '}
                        {label(text(skill.status))}
                      </p>
                    </div>

                    <span className="font-semibold text-teal-400">
                      {score(skill.score)}
                    </span>

                  </div>

                </summary>

                <div className="mt-5">

                  <ScoreBar value={skill.score} />

                  <p className="mt-3 text-xs text-slate-400">
                    {count(skill.questions_answered)}
                    {' answered questions · '}
                    {count(skill.criteria_scored)}
                    {' / '}
                    {count(skill.criteria_total)}
                    {' criteria scored'}
                  </p>

                </div>

                <div className="mt-5 grid gap-4 md:grid-cols-2">

                  {Object.entries(object(skill.criteria)).map(
                    ([criterionName, result]) => {
                      const criterion = object(result)

                      return (
                        <div
                          key={criterionName}
                          className="rounded-xl border border-slate-800 bg-slate-950/50 p-4"
                        >

                          <div className="flex flex-wrap justify-between gap-2">

                            <h4 className="text-sm font-medium text-white">
                              {label(criterionName)}
                            </h4>

                            <span className="text-sm text-teal-400">
                              {score(criterion.score)}
                            </span>

                          </div>

                          <p className="mt-2 text-xs text-slate-500">
                            {label(text(criterion.status))}
                          </p>

                          <p className="mt-3 text-sm leading-relaxed text-slate-300">
                            {text(
                              criterion.justification,
                              'No assessment explanation available.',
                            )}
                          </p>

                          {text(criterion.quote) && (
                            <blockquote className="mt-4 border-l-2 border-teal-500/40 pl-3 text-sm italic text-slate-400">
                              “{text(criterion.quote)}”
                            </blockquote>
                          )}

                        </div>
                      )
                    },
                  )}

                </div>

              </details>
            )
          })}

        </div>

      </section>

      <div className="mt-8 grid items-start gap-6 lg:grid-cols-2">

        <Findings
          title="Demonstrated strengths"
          values={items(report.strengths)}
          positive
        />

        <Findings
          title="Observed technical gaps"
          values={items(report.technical_gaps)}
          positive={false}
        />

      </div>

      <section className="mt-8 rounded-2xl border border-slate-800 bg-slate-900/60 p-6">

        <h2 className="flex items-center gap-2 text-lg font-semibold text-white">
          <BrainCircuit
            size={20}
            className="text-teal-400"
          />

          Recommended follow-up questions
        </h2>

        <div className="mt-5 space-y-4">

          {items(report.follow_up_topics).length === 0 && (
            <p className="text-sm text-slate-400">
              No follow-up questions available.
            </p>
          )}

          {items(report.follow_up_topics).map(
            (value, index) => {
              const followup = object(value)

              return (
                <div
                  key={index}
                  className="rounded-xl border border-slate-800 bg-slate-950/50 p-5"
                >

                  <div className="flex flex-wrap justify-between gap-2">

                    <p className="font-medium text-teal-400">
                      {index + 1}. {text(followup.skill)}
                    </p>

                    <span className="text-xs text-slate-400">
                      {label(text(followup.priority))}
                    </span>

                  </div>

                  <p className="mt-3 leading-relaxed text-white">
                    {text(
                      followup.question,
                      'Follow-up question unavailable.',
                    )}
                  </p>

                  {text(followup.reason) && (
                    <p className="mt-3 text-sm text-slate-400">
                      {text(followup.reason)}
                    </p>
                  )}

                  {items(followup.objectives).length > 0 && (
                    <div className="mt-4">

                      <p className="text-xs font-semibold text-slate-400">
                        Assessment objectives
                      </p>

                      <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-slate-400">

                        {items(followup.objectives).map(
                          (objective, objectiveIndex) => (
                            <li key={objectiveIndex}>
                              {text(objective)}
                            </li>
                          ),
                        )}

                      </ul>

                    </div>
                  )}

                </div>
              )
            },
          )}

        </div>

      </section>

      <section className="mt-8 rounded-2xl border border-slate-800 bg-slate-900/60 p-6">

        <h2 className="text-lg font-semibold text-white">
          Interview and evaluation details
        </h2>

        <div className="mt-5 grid gap-5 sm:grid-cols-2 lg:grid-cols-3">

          {[
            ['Evaluation status', label(text(evaluation.status))],
            ['Evaluation model', text(evaluation.model)],
            ['Duration', `${count(interview.elapsed_minutes)} min`],
            ['End reason', label(text(interview.end_reason))],
            ['Skipped questions', count(interview.questions_skipped)],
            ['Unanswered questions', count(interview.questions_unanswered)],
          ].map(([name, value]) => (
            <div key={name}>

              <p className="text-xs text-slate-500">
                {name}
              </p>

              <p className="mt-2 break-words text-sm text-slate-300">
                {value || '—'}
              </p>

            </div>
          ))}

        </div>

      </section>

      <section className="mt-8 rounded-2xl border border-slate-800 bg-slate-900/60 p-6">

        <h2 className="flex items-center gap-2 text-lg font-semibold text-white">
          <ShieldCheck
            size={20}
            className="text-amber-400"
          />
          Assessment limitations
        </h2>

        <ul className="mt-4 list-disc space-y-2 pl-5 text-sm leading-relaxed text-slate-400">

          {items(report.limitations).map(
            (limitation, index) => (
              <li key={index}>
                {text(limitation)}
              </li>
            ),
          )}

        </ul>

        <p className="mt-5 border-t border-slate-800 pt-5 text-sm leading-relaxed text-slate-400">
          {text(report.disclaimer)}
        </p>

      </section>

      <div className="mt-8 flex flex-wrap justify-between gap-4">

        <Link
          to={`/interview/${interviewId}`}
          className="inline-flex items-center gap-2 text-sm text-teal-400"
        >
          <ArrowLeft size={16} />
          Interview summary
        </Link>

        <span className="text-xs text-slate-500">
          Report schema: {text(report.schema_version)}
          {' · '}
          Rubric: {text(report.rubric_version)}
        </span>

      </div>

      <p className="mt-6 break-all text-center text-xs text-slate-600">
        Report ID: {response.id}
      </p>

    </main>
  )
}