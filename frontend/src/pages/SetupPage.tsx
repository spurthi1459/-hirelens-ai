import { useState } from 'react'
import type { FormEvent } from 'react'
import { Link, useNavigate } from 'react-router-dom'

import {
  ArrowLeft,
  ArrowRight,
  BriefcaseBusiness,
  FileUp,
  FileCheck,
  Plus,
  Trash2,
  LoaderCircle,
  AlertCircle,
  CheckCircle2,
} from 'lucide-react'

import { api } from '../api/client'

import type {
  SkillPriority,
  JobResponse,
  ResumeResponse,
} from '../api/types'

interface SkillRow {
  id: number
  name: string
  priority: SkillPriority
}

const initialSkills: SkillRow[] = [
  { id: 1, name: 'Python', priority: 'must' },
  { id: 2, name: 'LLM tool calling', priority: 'must' },
  { id: 3, name: 'FastAPI', priority: 'should' },
  { id: 4, name: 'RAG / retrieval', priority: 'should' },
  { id: 5, name: 'Docker', priority: 'nice' },
]

const inputClass =
  'w-full rounded-xl border border-slate-700 bg-slate-950/60 px-4 py-3 text-sm text-white placeholder:text-slate-500 focus:border-teal-500 focus:outline-none'

const cardClass =
  'rounded-2xl border border-slate-800 bg-slate-900/60 p-6'

export default function SetupPage() {
  const navigate = useNavigate()

  const [title, setTitle] = useState('')
  const [description, setDescription] = useState('')
  const [skills, setSkills] =
    useState<SkillRow[]>(initialSkills)

  const [nextSkillId, setNextSkillId] = useState(6)

  const [file, setFile] = useState<File | null>(null)

  const [job, setJob] =
    useState<JobResponse | null>(null)

  const [resume, setResume] =
    useState<ResumeResponse | null>(null)

  const [busy, setBusy] = useState<
    'job' | 'resume' | 'interview' | null
  >(null)

  const [error, setError] = useState('')
  const [privacyAccepted, setPrivacyAccepted] = useState(false)

  function addSkill() {
    if (skills.length >= 12) return

    setSkills((current) => [
      ...current,
      {
        id: nextSkillId,
        name: '',
        priority: 'should',
      },
    ])

    setNextSkillId((current) => current + 1)
    setJob(null)
  }

  function removeSkill(id: number) {
    if (skills.length <= 1) return

    setSkills((current) =>
      current.filter((skill) => skill.id !== id),
    )

    setJob(null)
  }

  function updateSkill(
    id: number,
    changes: Partial<SkillRow>,
  ) {
    setSkills((current) =>
      current.map((skill) =>
        skill.id === id
          ? { ...skill, ...changes }
          : skill,
      ),
    )

    setJob(null)
  }

  function validateJob(): Record<string, SkillPriority> {
    if (!title.trim()) {
      throw new Error('Enter a job title.')
    }

    if (title.trim().length > 200) {
      throw new Error(
        'Job title cannot exceed 200 characters.',
      )
    }

    if (description.length > 20000) {
      throw new Error(
        'Job description cannot exceed 20,000 characters.',
      )
    }

    if (skills.length < 1 || skills.length > 12) {
      throw new Error('Provide between 1 and 12 skills.')
    }

    const names = new Set<string>()
    const entries: [string, SkillPriority][] = []

    for (const skill of skills) {
      const name = skill.name.trim()

      if (!name || name.length > 100) {
        throw new Error(
          'Every skill must have a valid name.',
        )
      }

      const normalized = name.toLowerCase()

      if (names.has(normalized)) {
        throw new Error(`Duplicate skill: ${name}`)
      }

      names.add(normalized)
      entries.push([name, skill.priority])
    }

    if (!skills.some((skill) => skill.priority === 'must')) {
      throw new Error(
        'Select at least one must-have skill.',
      )
    }

    return Object.fromEntries(entries)
  }

  async function saveJob(event: FormEvent) {
    event.preventDefault()

    if (!privacyAccepted || busy || job) return

    setError('')
    setBusy('job')

    try {
      const skillMap = validateJob()

      const created = await api.createJob({
        title: title.trim(),
        description: description.trim(),
        skills: skillMap,
      })

      setJob(created)
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Unable to create job.',
      )
    } finally {
      setBusy(null)
    }
  }

  function selectFile(selected: File | null) {
    setError('')
    setResume(null)
    setFile(null)

    if (!selected) return

    const extension =
      selected.name.split('.').pop()?.toLowerCase()

    if (
      !extension ||
      !['pdf', 'txt', 'md'].includes(extension)
    ) {
      setError('Only PDF, TXT and Markdown files are supported.')
      return
    }

    if (selected.size === 0) {
      setError('The selected file is empty.')
      return
    }

    if (selected.size > 10 * 1024 * 1024) {
      setError('Resume must be smaller than or equal to 10 MB.')
      return
    }

    setFile(selected)
  }

  async function uploadResume() {
    if (!privacyAccepted || !file || busy || resume) return

    setError('')
    setBusy('resume')

    try {
      const uploaded = await api.uploadResume(file)
      setResume(uploaded)
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Unable to upload resume.',
      )
    } finally {
      setBusy(null)
    }
  }

  async function createInterview() {
    if (!privacyAccepted || !job || !resume || busy) return

    setError('')
    setBusy('interview')

    try {
      const interview = await api.createInterview({
        job_id: job.id,
        resume_id: resume.id,
      })

      navigate(`/interview/${interview.id}`)
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Unable to create interview.',
      )
    } finally {
      setBusy(null)
    }
  }

  const disabled = busy !== null

  const claimCount =
    resume?.chunks.filter((chunk) => chunk.is_claim)
      .length ?? 0

  return (
    <main className="mx-auto max-w-6xl px-6 py-10">
      <Link
        to="/"
        className="mb-8 inline-flex items-center gap-2 text-sm text-slate-400 hover:text-teal-400"
      >
        <ArrowLeft size={16} />
        Back to homepage
      </Link>

      <div className="mb-10">
        <p className="mb-3 text-sm font-medium text-teal-400">
          Interview preparation
        </p>

        <h1 className="text-4xl font-bold text-white">
          Configure your interview
        </h1>

        <p className="mt-3 text-slate-400">
          Define the role, select technical skills and upload
          the candidate's resume.
        </p>
      </div>

      <section className={`${cardClass} mb-8`}>

        <h2 className="text-lg font-semibold text-white">
          Privacy and data usage
        </h2>

        <p className="mt-3 text-sm leading-relaxed text-slate-400">
          HireLens AI is a technical assessment demonstration.
          Please use sample or redacted resumes and avoid sharing
          confidential or sensitive personal information.
        </p>

        <ul className="mt-4 list-disc space-y-2 pl-5 text-sm leading-relaxed text-slate-400">
          <li>
            Job requirements, resume filenames and extracted resume
            content are stored in a hosted PostgreSQL database.
          </li>

          <li>
            Original resume files are processed using temporary
            storage. Extracted content is retained.
          </li>

          <li>
            Interview sessions use LiveKit, Deepgram and Google
            Gemini to process speech, generate questions and
            produce AI assessments.
          </li>

          <li>
            Interview transcripts and assessment reports are stored.
            Transcript copies may also exist on the interview server.
          </li>

          <li>
            Automatic data deletion and self-service deletion
            are not currently available.
            Logging out does not delete stored information.
          </li>

          <li>
            AI assessments may contain errors or incomplete
            evidence and must not be used as the sole basis
            for hiring decisions.
          </li>
        </ul>

        <label className="mt-5 flex cursor-pointer items-start gap-3 rounded-xl border border-slate-700 p-4">

          <input
            type="checkbox"
            checked={privacyAccepted}
            disabled={disabled}
            onChange={(event) =>
              setPrivacyAccepted(event.target.checked)
            }
            className="mt-1 h-4 w-4 shrink-0 accent-teal-500"
          />

          <span className="text-sm leading-relaxed text-slate-300">
            I have read the privacy notice, have permission
            to use the information I provide, and agree to
            its processing and storage for this demonstration.
          </span>

        </label>

        {!privacyAccepted && (
          <p className="mt-3 text-xs text-slate-500">
            Accept this notice before saving job information
            or uploading a resume.
          </p>
        )}

      </section>

      <div className="mb-8 grid gap-3 sm:grid-cols-3">
        {[
          { name: 'Job configuration', done: !!job },
          { name: 'Resume upload', done: !!resume },
          { name: 'Interview session', done: false },
        ].map((step, index) => (
          <div
            key={step.name}
            className={`flex items-center gap-3 rounded-xl border p-4 ${
              step.done
                ? 'border-teal-500/30 bg-teal-500/10'
                : 'border-slate-800 bg-slate-900/50'
            }`}
          >
            {step.done ? (
              <CheckCircle2
                size={20}
                className="text-teal-400"
              />
            ) : (
              <span className="flex h-7 w-7 items-center justify-center rounded-full bg-slate-800 text-sm">
                {index + 1}
              </span>
            )}

            <span className="text-sm font-medium">
              {step.name}
            </span>
          </div>
        ))}
      </div>

      {error && (
        <div
          role="alert"
          className="mb-6 flex items-start gap-3 rounded-xl border border-red-500/30 bg-red-500/10 p-4 text-sm text-red-300"
        >
          <AlertCircle size={20} className="shrink-0" />
          {error}
        </div>
      )}

      <div className="grid items-start gap-6 lg:grid-cols-2">

        <form onSubmit={saveJob} className={cardClass}>
          <div className="mb-6 flex items-center gap-3">
            <BriefcaseBusiness
              size={24}
              className="text-teal-400"
            />

            <h2 className="text-xl font-semibold text-white">
              Job configuration
            </h2>
          </div>

          <label className="mb-2 block text-sm font-medium">
            Job title
          </label>

          <input
            aria-label="Job title"
            className={inputClass}
            placeholder="e.g. AI Engineer"
            value={title}
            maxLength={200}
            required
            disabled={disabled}
            onChange={(event) => {
              setTitle(event.target.value)
              setJob(null)
            }}
          />

          <label className="mb-2 mt-5 block text-sm font-medium">
            Job description
          </label>

          <textarea
            aria-label="Job description"
            className={`${inputClass} min-h-28 resize-y`}
            placeholder="Describe the role and responsibilities..."
            value={description}
            maxLength={20000}
            disabled={disabled}
            onChange={(event) => {
              setDescription(event.target.value)
              setJob(null)
            }}
          />

          <div className="mb-4 mt-7 flex items-center justify-between">
            <div>
              <h3 className="font-semibold text-white">
                Technical skills
              </h3>

              <p className="mt-1 text-xs text-slate-500">
                {skills.length}/12 skills
              </p>
            </div>

            <button
              type="button"
              onClick={addSkill}
              disabled={disabled || skills.length >= 12}
              className="flex items-center gap-2 rounded-lg border border-teal-500/30 px-3 py-2 text-sm text-teal-400 hover:bg-teal-500/10 disabled:opacity-40"
            >
              <Plus size={16} />
              Add skill
            </button>
          </div>

          <div className="space-y-3">
            {skills.map((skill, index) => (
              <div
                key={skill.id}
                className="flex items-center gap-2"
              >
                <input
                  aria-label={`Skill ${index + 1}`}
                  value={skill.name}
                  maxLength={100}
                  required
                  disabled={disabled}
                  placeholder="Skill name"
                  className={`${inputClass} min-w-0 flex-1`}
                  onChange={(event) =>
                    updateSkill(skill.id, {
                      name: event.target.value,
                    })
                  }
                />

                <select
                  aria-label={`Priority for skill ${index + 1}`}
                  value={skill.priority}
                  disabled={disabled}
                  className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-3 text-sm"
                  onChange={(event) =>
                    updateSkill(skill.id, {
                      priority: event.target.value as SkillPriority,
                    })
                  }
                >
                  <option value="must">Must</option>
                  <option value="should">Should</option>
                  <option value="nice">Nice</option>
                </select>

                <button
                  type="button"
                  aria-label={`Remove skill ${index + 1}`}
                  disabled={disabled || skills.length <= 1}
                  onClick={() => removeSkill(skill.id)}
                  className="rounded-lg p-2 text-slate-500 hover:bg-red-500/10 hover:text-red-400 disabled:opacity-30"
                >
                  <Trash2 size={17} />
                </button>
              </div>
            ))}
          </div>

          <div className="mt-5 space-y-2 rounded-xl bg-slate-950/50 p-4 text-xs text-slate-400">
            <p>
              <strong className="text-teal-400">Must:</strong>
              {' '}Essential skills prioritized during the interview.
            </p>

            <p>
              <strong className="text-sky-400">Should:</strong>
              {' '}Important supporting skills.
            </p>

            <p>
              <strong className="text-slate-300">Nice:</strong>
              {' '}Optional skills assessed when time permits.
            </p>
          </div>

          <button
            type="submit"
            disabled={!privacyAccepted || disabled || !!job}
            className="mt-6 flex w-full items-center justify-center gap-2 rounded-xl bg-teal-500 px-5 py-3 font-semibold text-slate-950 hover:bg-teal-400 disabled:opacity-50"
          >
            {busy === 'job' ? (
              <>
                <LoaderCircle
                  size={18}
                  className="animate-spin"
                />
                Saving job...
              </>
            ) : job ? (
              <>
                <CheckCircle2 size={18} />
                Job saved
              </>
            ) : (
              'Save job configuration'
            )}
          </button>
        </form>

        <div className="space-y-6">
          <section className={cardClass}>
            <div className="mb-6 flex items-center gap-3">
              <FileUp size={24} className="text-teal-400" />

              <h2 className="text-xl font-semibold text-white">
                Candidate resume
              </h2>
            </div>

            <label className="flex cursor-pointer flex-col items-center rounded-2xl border-2 border-dashed border-slate-700 bg-slate-950/40 px-5 py-10 text-center hover:border-teal-500/50">
              <FileUp
                size={36}
                className="mb-4 text-teal-400"
              />

              <span className="font-medium text-white">
                Choose a resume
              </span>

              <span className="mt-2 text-xs text-slate-500">
                PDF, TXT or MD · Maximum 10 MB
              </span>

              <input
                type="file"
                accept=".pdf,.txt,.md"
                disabled={disabled}
                className="sr-only"
                onChange={(event) => {
                  selectFile(
                    event.target.files?.[0] ?? null,
                  )
                  event.target.value = ''
                }}
              />
            </label>

            {file && (
              <div className="mt-4 flex items-center gap-3 rounded-xl border border-slate-800 bg-slate-950/50 p-4">
                <FileCheck
                  size={22}
                  className="shrink-0 text-teal-400"
                />

                <div className="min-w-0 flex-1">
                  <p className="truncate text-sm font-medium">
                    {file.name}
                  </p>

                  <p className="mt-1 text-xs text-slate-500">
                    {(file.size / 1024).toFixed(1)} KB
                  </p>
                </div>

                <button
                  type="button"
                  disabled={disabled}
                  aria-label="Remove resume"
                  onClick={() => selectFile(null)}
                  className="p-2 text-slate-500 hover:text-red-400"
                >
                  <Trash2 size={18} />
                </button>
              </div>
            )}

            <p className="mt-4 text-xs leading-relaxed text-slate-500">
              Resume content will be parsed and stored in the
              HireLens database for interview personalization.
              Upload only resumes you have permission to use.
            </p>

            <button
              type="button"
              disabled={!privacyAccepted || !file || disabled || !!resume}
              onClick={uploadResume}
              className="mt-5 flex w-full items-center justify-center gap-2 rounded-xl bg-teal-500 px-5 py-3 font-semibold text-slate-950 hover:bg-teal-400 disabled:opacity-40"
            >
              {busy === 'resume' ? (
                <>
                  <LoaderCircle
                    size={18}
                    className="animate-spin"
                  />
                  Parsing resume...
                </>
              ) : resume ? (
                <>
                  <CheckCircle2 size={18} />
                  Resume processed
                </>
              ) : (
                'Upload and process resume'
              )}
            </button>
          </section>

          {resume && (
            <section className={cardClass}>
              <h2 className="mb-5 text-lg font-semibold text-white">
                Resume analysis
              </h2>

              <div className="mb-5 grid grid-cols-2 gap-3">
                <div className="rounded-xl bg-slate-950/60 p-4">
                  <p className="text-3xl font-bold text-teal-400">
                    {resume.chunk_count}
                  </p>
                  <p className="mt-1 text-xs text-slate-400">
                    Extracted chunks
                  </p>
                </div>

                <div className="rounded-xl bg-slate-950/60 p-4">
                  <p className="text-3xl font-bold text-sky-400">
                    {claimCount}
                  </p>
                  <p className="mt-1 text-xs text-slate-400">
                    Claim-containing chunks
                  </p>
                </div>
              </div>

              <h3 className="mb-3 text-sm font-medium">
                Extracted content
              </h3>

              <div className="max-h-72 space-y-3 overflow-y-auto pr-2">
                {resume.chunks.map((chunk) => (
                  <article
                    key={chunk.id}
                    className="rounded-lg border border-slate-800 bg-slate-950/50 p-3"
                  >
                    <div className="mb-2 flex flex-wrap items-center gap-2">
                      <span className="text-xs font-medium text-teal-400">
                        {chunk.section}
                      </span>

                      {chunk.is_claim && (
                        <span className="rounded-full bg-sky-500/10 px-2 py-1 text-xs text-sky-400">
                          Resume claim
                        </span>
                      )}
                    </div>

                    <p className="whitespace-pre-wrap text-sm leading-relaxed text-slate-400">
                      {chunk.text}
                    </p>
                  </article>
                ))}
              </div>

              <p className="mt-4 text-xs text-slate-500">
                Resume claims are candidate-provided information,
                not independently verified achievements.
              </p>
            </section>
          )}
        </div>
      </div>

      <section className={`${cardClass} mt-6`}>
        <div className="flex flex-col justify-between gap-5 sm:flex-row sm:items-center">
          <div>
            <h2 className="text-lg font-semibold text-white">
              Ready to begin?
            </h2>

            <p className="mt-2 text-sm text-slate-400">
              {job && resume
                ? 'Job and resume are ready. Create your interview session.'
                : 'Save the job configuration and process a resume first.'}
            </p>
          </div>

          <button
            type="button"
            disabled={!privacyAccepted || !job || !resume || disabled}
            onClick={createInterview}
            className="flex items-center justify-center gap-3 rounded-xl bg-teal-500 px-6 py-3 font-semibold text-slate-950 hover:bg-teal-400 disabled:opacity-40"
          >
            {busy === 'interview' ? (
              <>
                <LoaderCircle
                  size={18}
                  className="animate-spin"
                />
                Creating session...
              </>
            ) : (
              <>
                Create interview
                <ArrowRight size={18} />
              </>
            )}
          </button>
        </div>
      </section>
    </main>
  )
}