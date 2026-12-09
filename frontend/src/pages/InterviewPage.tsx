import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'

import {
  Mic,
  MicOff,
  CheckCircle2,
  LoaderCircle,
  AlertCircle,
  ArrowLeft,
  PhoneOff,
  Volume2,
  RefreshCw,
  Clock,
  ShieldCheck,
} from 'lucide-react'

import { api } from '../api/client'
import { getSession } from '../api/session'

import type {
  InterviewResponse,
  JobResponse,
  SkillPriority,
} from '../api/types'

import { useVoiceInterview } from '../hooks/useVoiceInterview'
import VoiceVisualizer from '../components/VoiceVisualizer'

const priorityOrder: Record<SkillPriority, number> = {
  must: 0,
  should: 1,
  nice: 2,
}

const statusLabels = {
  idle: 'Ready to connect',
  connecting: 'Connecting to voice room...',
  waiting_for_agent: 'Waiting for AI interviewer...',
  connected: 'Interview in progress',
  reconnecting: 'Reconnecting...',
  finalizing: 'Finalizing interview...',
  finished: 'Interview ended',
  error: 'Connection error',
}

function formatDuration(seconds: number): string {
  const minutes = Math.floor(seconds / 60)
  const remaining = seconds % 60

  return `${String(minutes).padStart(2, '0')}:${String(
    remaining,
  ).padStart(2, '0')}`
}

function isTerminal(status: string): boolean {
  return ['completed', 'cancelled', 'failed'].includes(status)
}

export default function InterviewPage() {
  const { interviewId } = useParams<{
    interviewId: string
  }>()

  return (
    <InterviewSession
      key={interviewId}
      interviewId={interviewId || ''}
    />
  )
}

function InterviewSession({
  interviewId,
}: {
  interviewId: string
}) {
  const [interview, setInterview] =
    useState<InterviewResponse | null>(null)

  const [job, setJob] =
    useState<JobResponse | null>(null)

  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [consent, setConsent] = useState(false)
  const [confirmLeave, setConfirmLeave] = useState(false)

  const authSession = getSession()

  const isDemo = authSession?.role === 'demo'

  const maxMinutes = isDemo ? 5 : 15
  const maxQuestions = isDemo ? 6 : 12

  const voice = useVoiceInterview(interviewId)

  useEffect(() => {
    let active = true

    async function loadInterview() {
      try {
        if (!interviewId) {
          throw new Error('Interview ID is missing.')
        }

        const session =
          await api.getInterview(interviewId)

        const jobDetails =
          await api.getJob(session.job_id)

        if (!active) return

        setInterview(session)
        setJob(jobDetails)
      } catch (err) {
        if (!active) return

        setError(
          err instanceof Error
            ? err.message
            : 'Unable to load interview.',
        )
      } finally {
        if (active) {
          setLoading(false)
        }
      }
    }

    void loadInterview()

    return () => {
      active = false
    }
  }, [interviewId])

  if (loading) {
    return (
      <main className="flex min-h-96 items-center justify-center gap-3 text-slate-400">
        <LoaderCircle
          size={24}
          className="animate-spin text-teal-400"
        />
        Loading interview...
      </main>
    )
  }

  if (error || !interview || !job) {
    return (
      <main className="mx-auto max-w-3xl px-6 py-16">
        <div className="rounded-xl border border-red-500/30 bg-red-500/10 p-6">
          <AlertCircle
            size={24}
            className="mb-4 text-red-400"
          />

          <p className="text-red-300">
            {error || 'Interview not found.'}
          </p>

          <Link
            to="/setup"
            className="mt-5 inline-flex items-center gap-2 text-sm text-teal-400"
          >
            <ArrowLeft size={16} />
            Return to setup
          </Link>
        </div>
      </main>
    )
  }

  const currentSession = voice.session || interview

  const sortedSkills = Object.entries(job.skills).sort(
    ([skillA, priorityA], [skillB, priorityB]) =>
      priorityOrder[priorityA] -
        priorityOrder[priorityB] ||
      skillA.localeCompare(skillB),
  )

  const finished =
    voice.status === 'finished' ||
    isTerminal(currentSession.status)

  const activeRoom =
    voice.status === 'connected' ||
    voice.status === 'waiting_for_agent' ||
    voice.status === 'reconnecting'

  const canJoin =
    consent &&
    voice.status === 'idle' &&
    currentSession.status === 'created'

  const showLobby =
    voice.status === 'idle' &&
    currentSession.status === 'created'

  // Interview completion screen
  if (finished) {
    return (
      <main className="mx-auto max-w-3xl px-6 py-16">
        <section className="rounded-3xl border border-slate-800 bg-slate-900/60 p-8 text-center">

          <div className="mx-auto mb-6 flex h-24 w-24 items-center justify-center rounded-full bg-teal-500/10">
            <CheckCircle2
              size={44}
              className="text-teal-400"
            />
          </div>

          <h1 className="text-3xl font-bold text-white">
            Interview ended
          </h1>

          <p className="mt-3 text-slate-400">
            Your voice session has ended.
            AI-generated assessments are for demonstration
            and human review, not final hiring decisions.
          </p>

          <div className="mt-8 grid gap-4 sm:grid-cols-2">

            <div className="rounded-xl bg-slate-950/60 p-5">
              <p className="text-2xl font-bold capitalize text-white">
                {currentSession.status}
              </p>

              <p className="mt-2 text-xs text-slate-500">
                Final interview status
              </p>
            </div>

            <div className="rounded-xl bg-slate-950/60 p-5">
              <p className="text-2xl font-bold text-white">
                {formatDuration(
                  Math.floor(
                    currentSession.duration_seconds ??
                      voice.elapsedSeconds,
                  ),
                )}
              </p>

              <p className="mt-2 text-xs text-slate-500">
                Interview duration
              </p>
            </div>

          </div>

          <div className="mt-6 rounded-xl border border-slate-800 bg-slate-950/50 p-5 text-left">

            <p className="text-sm text-slate-400">
              End reason
            </p>

            <p className="mt-2 text-white">
              {currentSession.end_reason || 'Not available'}
            </p>

            <div className="mt-5 border-t border-slate-800 pt-5">

              <p className="text-sm text-slate-400">
                Transcript status
              </p>

              {voice.transcriptReady ? (
                <p className="mt-2 flex items-center gap-2 text-teal-400">
                  <CheckCircle2 size={18} />
                  Transcript saved successfully
                </p>
              ) : (
                <p className="mt-2 text-slate-300">
                  Transcript availability not yet confirmed.
                </p>
              )}

            </div>

          </div>

          {voice.pollWarning && (
            <p className="mt-4 text-sm text-amber-400">
              {voice.pollWarning}
            </p>
          )}

          {voice.error && (
            <p className="mt-4 text-sm text-red-400">
              {voice.error}
            </p>
          )}

          <button
            type="button"
            onClick={() => void voice.refreshStatus()}
            className="mt-6 inline-flex items-center gap-2 rounded-xl border border-slate-700 px-5 py-3 text-sm text-slate-300 hover:bg-slate-800"
          >
            <RefreshCw size={16} />
            Refresh transcript status
          </button>

          {voice.transcriptReady ? (
            <Link
              to={`/report/${interviewId}`}
              className="mt-6 block rounded-xl bg-teal-500 px-6 py-4 font-semibold text-slate-950 hover:bg-teal-400"
            >
              Generate / View Assessment Report
            </Link>
          ) : (
            <p className="mt-6 text-sm text-slate-500">
              Report generation becomes available after
              the interview transcript is saved.
            </p>
          )}

          <Link
            to="/setup"
            className="mt-6 block rounded-xl bg-teal-500 px-6 py-3 font-semibold text-slate-950 hover:bg-teal-400"
          >
            Start another interview
          </Link>

        </section>
      </main>
    )
  }

  // Pre-interview lobby
  if (showLobby) {
    return (
      <main className="mx-auto max-w-3xl px-6 py-12">
        <section className="rounded-3xl border border-slate-800 bg-slate-900/60 p-8 text-center">

          <div className="mx-auto mb-6 flex h-24 w-24 items-center justify-center rounded-full border border-teal-500/30 bg-teal-500/10">
            <Mic
              size={40}
              className="text-teal-400"
            />
          </div>

          <div className="mb-4 inline-flex items-center gap-2 text-sm text-teal-400">
            <CheckCircle2 size={17} />
            Interview session loaded
          </div>

          <h1 className="text-3xl font-bold text-white">
            Ready for your interview?
          </h1>

          <p className="mt-3 text-lg text-slate-300">
            {job.title}
          </p>

          <div className="mt-8 grid gap-4 sm:grid-cols-2">

            <div className="rounded-xl bg-slate-950/60 p-5">
              <p className="text-2xl font-bold text-white">
                Up to {maxMinutes} min
              </p>

              <p className="mt-2 text-xs text-slate-500">
                Assessment duration limit
              </p>
            </div>

            <div className="rounded-xl bg-slate-950/60 p-5">
              <p className="text-2xl font-bold text-white">
                {sortedSkills.length}
              </p>

              <p className="mt-2 text-xs text-slate-500">
                Configured technical skills
              </p>
            </div>

          </div>

          <div className="mt-6 rounded-xl border border-slate-800 bg-slate-950/50 p-5 text-left">

            <h2 className="mb-4 font-medium text-white">
              Assessment scope
            </h2>

            <p className="mb-4 text-sm text-slate-400">
              Up to {maxQuestions} assessment questions.
              The interview may finish earlier.
            </p>

            <div className="space-y-3">
              {sortedSkills.map(([skill, priority]) => (
                <div
                  key={skill}
                  className="flex items-center justify-between gap-3"
                >
                  <span className="text-sm text-slate-300">
                    {skill}
                  </span>

                  <span
                    className={`rounded-full px-3 py-1 text-xs capitalize ${
                      priority === 'must'
                        ? 'bg-teal-500/10 text-teal-400'
                        : priority === 'should'
                          ? 'bg-sky-500/10 text-sky-400'
                          : 'bg-slate-800 text-slate-400'
                    }`}
                  >
                    {priority}
                  </span>
                </div>
              ))}
            </div>

          </div>

          <div className="mt-6 rounded-xl border border-slate-800 bg-slate-950/50 p-5 text-left">

            <h2 className="flex items-center gap-2 font-medium text-white">
              <ShieldCheck
                size={20}
                className="text-teal-400"
              />
              Before you begin
            </h2>

            <ul className="mt-4 list-disc space-y-2 pl-5 text-sm leading-relaxed text-slate-400">
              <li>
                Use a quiet environment and a working microphone.
              </li>
              <li>
                LiveKit handles the voice connection.
                Deepgram processes speech and generates audio.
                Google Gemini processes interview context and
                answers for questioning and assessment.
              </li>
              <li>
                HireLens disables LiveKit session recording.
                External providers still process interview audio
                and may retain data under their own policies.
                Transcripts and assessment reports are stored,
                and automatic deletion is not available.
              </li>
              <li>
                Relevant resume content and job requirements
                may be shared with AI services to personalize
                questions. Avoid sharing sensitive information.
              </li>
              <li>
                You can say "Skip" or "I want to end the interview."
                Ending the interview does not delete previously
                processed information.
              </li>
            </ul>

            <label className="mt-5 flex cursor-pointer items-start gap-3 rounded-xl border border-slate-700 p-4">

              <input
                type="checkbox"
                checked={consent}
                onChange={(event) =>
                  setConsent(event.target.checked)
                }
                className="mt-1 h-4 w-4 shrink-0 accent-teal-500"
              />

              <span className="text-sm leading-relaxed text-slate-300">
                I understand and consent to microphone access,
                external AI and speech processing, and
                interview data storage for this demonstration.
              </span>

            </label>

          </div>

          <button
            type="button"
            disabled={!canJoin}
            onClick={() => {
              if (canJoin) void voice.join()
            }}
            className="mt-8 inline-flex w-full items-center justify-center gap-3 rounded-xl bg-teal-500 px-6 py-4 font-semibold text-slate-950 transition-colors hover:bg-teal-400 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Mic size={20} />
            Join voice interview
          </button>

          <p className="mt-3 text-xs text-slate-500">
            {consent
              ? 'Your browser will request microphone permission.'
              : 'Accept the consent notice to join the interview.'}
          </p>

          <p className="mt-5 break-all text-xs text-slate-600">
            Session ID: {currentSession.id}
          </p>

        </section>
      </main>
    )
  }

  // Live voice interview room
  return (
    <main className="mx-auto max-w-6xl px-6 py-10">

      <div className="flex flex-wrap items-center justify-between gap-4">

        <div>
          <p className="text-sm text-teal-400">
            Live technical interview
          </p>

          <h1 className="mt-2 text-3xl font-bold text-white">
            {job.title}
          </h1>
        </div>

        <div className="flex items-center gap-3 rounded-xl border border-slate-800 bg-slate-900/60 px-5 py-3">

          <Clock
            size={20}
            className="text-teal-400"
          />

          <span className="font-mono text-xl font-semibold text-white">
            {formatDuration(voice.elapsedSeconds)}
          </span>

          <span className="text-sm text-slate-500">
            / {formatDuration(maxMinutes * 60)}
          </span>

        </div>

      </div>

      <div
        role="status"
        className="mt-6 flex items-center justify-center gap-3 rounded-xl border border-slate-800 bg-slate-900/60 p-4"
      >

        {voice.status === 'connected' ? (
          <span className="h-2.5 w-2.5 rounded-full bg-teal-400" />
        ) : voice.status === 'error' ? (
          <AlertCircle
            size={18}
            className="text-red-400"
          />
        ) : voice.status === 'idle' ? (
          <AlertCircle
            size={18}
            className="text-amber-400"
          />
        ) : (
          <LoaderCircle
            size={18}
            className="animate-spin text-teal-400"
          />
        )}

        <span className="text-sm text-slate-300">
          {voice.status === 'idle'
            ? 'This session has already been started.'
            : statusLabels[voice.status]}
        </span>

      </div>

      <div className="mt-8 grid gap-6 md:grid-cols-2">

        <VoiceVisualizer
          name="AI Interviewer"
          speaking={voice.agentSpeaking}
          connected={voice.agentConnected}
          isAgent
        />

        <VoiceVisualizer
          name="You"
          speaking={voice.candidateSpeaking}
          connected={
            voice.status === 'connected' ||
            voice.status === 'waiting_for_agent'
          }
          muted={voice.muted}
        />

      </div>

      {voice.audioBlocked && (
        <div className="mt-6 flex flex-wrap items-center justify-between gap-4 rounded-xl border border-amber-500/30 bg-amber-500/10 p-4">

          <p className="text-sm text-amber-300">
            Browser audio playback is blocked.
          </p>

          <button
            type="button"
            onClick={() => void voice.enableAudio()}
            className="inline-flex items-center gap-2 rounded-lg bg-amber-400 px-4 py-2 text-sm font-medium text-slate-950"
          >
            <Volume2 size={18} />
            Enable audio
          </button>

        </div>
      )}

      {voice.error && (
        <div
          role="alert"
          className="mt-6 rounded-xl border border-red-500/30 bg-red-500/10 p-4 text-sm text-red-300"
        >
          {voice.error}
        </div>
      )}

      {voice.pollWarning && (
        <div className="mt-6 rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 text-sm text-amber-300">
          {voice.pollWarning}
        </div>
      )}

      {activeRoom && (
        <div className="mt-8 rounded-2xl border border-slate-800 bg-slate-900/60 p-6">

          <div className="flex flex-wrap items-center justify-center gap-4">

            <button
              type="button"
              disabled={voice.status === 'reconnecting'}
              onClick={() => void voice.toggleMicrophone()}
              className={`inline-flex items-center gap-2 rounded-xl border px-5 py-3 text-sm font-medium disabled:opacity-40 ${
                voice.muted
                  ? 'border-red-500/30 bg-red-500/10 text-red-400'
                  : 'border-slate-700 bg-slate-800 text-white hover:bg-slate-700'
              }`}
            >
              {voice.muted ? (
                <MicOff size={20} />
              ) : (
                <Mic size={20} />
              )}

              {voice.muted
                ? 'Unmute microphone'
                : 'Mute microphone'}
            </button>

            <button
              type="button"
              onClick={() => setConfirmLeave(true)}
              className="inline-flex items-center gap-2 rounded-xl bg-red-600 px-5 py-3 text-sm font-medium text-white hover:bg-red-500"
            >
              <PhoneOff size={20} />
              Leave interview
            </button>

          </div>

          <p className="mt-5 text-center text-sm text-slate-400">
            To end the interview normally, tell the interviewer:
          </p>

          <p className="mt-2 text-center font-medium text-teal-400">
            "I want to end the interview."
          </p>

        </div>
      )}

      {confirmLeave && activeRoom && (
        <section className="mt-6 rounded-xl border border-red-500/30 bg-slate-900 p-6">

          <h2 className="font-semibold text-white">
            Leave this interview?
          </h2>

          <p className="mt-3 text-sm leading-relaxed text-slate-400">
            Leaving disconnects your microphone and voice room.
            The backend will determine the final interview status.
            This session cannot be restarted automatically.
          </p>

          <div className="mt-5 flex flex-wrap gap-3">

            <button
              type="button"
              onClick={() => setConfirmLeave(false)}
              className="rounded-lg border border-slate-700 px-5 py-2.5 text-sm text-slate-300"
            >
              Continue interview
            </button>

            <button
              type="button"
              onClick={() => {
                setConfirmLeave(false)
                void voice.leave()
              }}
              className="rounded-lg bg-red-600 px-5 py-2.5 text-sm font-medium text-white"
            >
              Disconnect
            </button>

          </div>

        </section>
      )}

      {(voice.status === 'finalizing' ||
        voice.status === 'error' ||
        voice.status === 'idle') && (
        <div className="mt-8 text-center">

          <button
            type="button"
            onClick={() => void voice.refreshStatus()}
            className="inline-flex items-center gap-2 rounded-xl border border-slate-700 px-5 py-3 text-sm text-slate-300 hover:bg-slate-800"
          >
            <RefreshCw size={16} />
            Refresh interview status
          </button>

          {voice.status === 'error' && (
            <Link
              to="/setup"
              className="mt-5 block text-sm text-teal-400"
            >
              Return to setup
            </Link>
          )}

        </div>
      )}

      <div className="mt-8 rounded-xl border border-slate-800 bg-slate-900/40 p-5">

        <h2 className="mb-4 text-sm font-medium text-white">
          Assessment scope
        </h2>

        <div className="flex flex-wrap gap-2">

          {sortedSkills.map(([skill, priority]) => (
            <span
              key={skill}
              className="rounded-full border border-slate-700 bg-slate-800/60 px-3 py-1.5 text-xs text-slate-300"
            >
              {skill} · {priority}
            </span>
          ))}

        </div>

      </div>

      <p className="mt-6 break-all text-center text-xs text-slate-600">
        Session ID: {currentSession.id}
      </p>

    </main>
  )
}