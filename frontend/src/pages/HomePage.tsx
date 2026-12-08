import { useEffect, useState } from 'react'

import {
  AudioLines,
  BrainCircuit,
  Database,
  FileSearch,
  ShieldCheck,
  Server,
  RefreshCw,
  CheckCircle2,
  AlertCircle,
  LoaderCircle,
} from 'lucide-react'

import { api } from '../api/client'

type ConnectionStatus =
  | 'checking'
  | 'connected'
  | 'unavailable'

const features = [
  {
    icon: AudioLines,
    title: 'Real-time voice interviews',
    description:
      'Natural technical conversations powered by real-time AI voice interaction.',
  },
  {
    icon: BrainCircuit,
    title: 'Adaptive questioning',
    description:
      'Questions adapt to candidate responses, skill priorities and technical depth.',
  },
  {
    icon: FileSearch,
    title: 'Resume-grounded assessment',
    description:
      'Technical questions informed by candidate projects, experience and resume claims.',
  },
  {
    icon: ShieldCheck,
    title: 'Evidence-based evaluation',
    description:
      'Structured assessment supported by actual interview responses and verified evidence.',
  },
]

function StatusIndicator({
  label,
  status,
}: {
  label: string
  status: ConnectionStatus
}) {
  return (
    <div className="flex items-center justify-between gap-4">
      <span className="text-sm text-slate-300">
        {label}
      </span>

      {status === 'checking' && (
        <span className="flex items-center gap-2 text-sm text-slate-400">
          <LoaderCircle
            size={16}
            className="animate-spin"
          />
          Checking
        </span>
      )}

      {status === 'connected' && (
        <span className="flex items-center gap-2 text-sm text-emerald-400">
          <CheckCircle2 size={16} />
          Connected
        </span>
      )}

      {status === 'unavailable' && (
        <span className="flex items-center gap-2 text-sm text-red-400">
          <AlertCircle size={16} />
          Unavailable
        </span>
      )}
    </div>
  )
}

export default function HomePage() {
  const [backend, setBackend] =
    useState<ConnectionStatus>('checking')

  const [database, setDatabase] =
    useState<ConnectionStatus>('checking')

  const [version, setVersion] = useState('')
  const [checkCount, setCheckCount] = useState(0)

  useEffect(() => {
    let active = true

    async function checkServices() {
      const [health, readiness] =
        await Promise.allSettled([
          api.health(),
          api.readiness(),
        ])

      if (!active) return

      if (
        health.status === 'fulfilled' &&
        health.value.status === 'ok'
      ) {
        setBackend('connected')
        setVersion(health.value.version)
      } else {
        setBackend('unavailable')
        setVersion('')
      }

      if (
        readiness.status === 'fulfilled' &&
        readiness.value.database === 'connected'
      ) {
        setDatabase('connected')
      } else {
        setDatabase('unavailable')
      }
    }

    void checkServices()

    return () => {
      active = false
    }
  }, [checkCount])

  function refreshServices() {
    setBackend('checking')
    setDatabase('checking')
    setCheckCount((count) => count + 1)
  }

  const checking =
    backend === 'checking' ||
    database === 'checking'

  return (
    <main className="mx-auto w-full max-w-6xl px-6 py-16">

      <section className="mb-14">
        <div className="mb-6 inline-flex items-center gap-2 rounded-full border border-teal-500/20 bg-teal-500/10 px-4 py-2 text-xs font-medium text-teal-300">
          <BrainCircuit size={16} />
          AI-powered technical assessment
        </div>

        <h1 className="max-w-4xl text-4xl font-bold tracking-tight text-white sm:text-6xl">
          Technical interviews,
          <span className="block text-teal-400">
            backed by evidence.
          </span>
        </h1>

        <p className="mt-6 max-w-2xl text-lg leading-relaxed text-slate-400">
          HireLens combines real-time voice interviews,
          adaptive technical questioning and resume-grounded
          evaluation to deliver structured candidate assessments.
        </p>
      </section>

      <section className="mb-12 grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
        {features.map((feature) => {
          const Icon = feature.icon

          return (
            <article
              key={feature.title}
              className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 transition-colors hover:border-teal-500/40"
            >
              <div className="mb-5 inline-flex rounded-xl bg-teal-500/10 p-3 text-teal-400">
                <Icon size={24} />
              </div>

              <h2 className="mb-3 font-semibold text-white">
                {feature.title}
              </h2>

              <p className="text-sm leading-relaxed text-slate-400">
                {feature.description}
              </p>
            </article>
          )
        })}
      </section>

      <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6">

        <div className="mb-6 flex items-center justify-between gap-4">
          <div>
            <h2 className="text-lg font-semibold text-white">
              System status
            </h2>

            <p className="mt-1 text-sm text-slate-400">
              Backend infrastructure connectivity
            </p>
          </div>

          <button
            type="button"
            onClick={refreshServices}
            disabled={checking}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-700 px-4 py-2 text-sm text-slate-300 hover:bg-slate-800 disabled:opacity-50"
          >
            <RefreshCw
              size={16}
              className={checking ? 'animate-spin' : ''}
            />
            Refresh
          </button>
        </div>

        <div className="grid gap-4 md:grid-cols-2">

          <div className="rounded-xl border border-slate-800 bg-slate-950/50 p-4">
            <Server
              size={20}
              className="mb-4 text-teal-400"
            />

            <StatusIndicator
              label="FastAPI backend"
              status={backend}
            />

            {version && (
              <p className="mt-2 text-xs text-slate-500">
                Version {version}
              </p>
            )}
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-950/50 p-4">
            <Database
              size={20}
              className="mb-4 text-teal-400"
            />

            <StatusIndicator
              label="Neon PostgreSQL"
              status={database}
            />

            <p className="mt-2 text-xs text-slate-500">
              Cloud database
            </p>
          </div>

        </div>
      </section>

    </main>
  )
}