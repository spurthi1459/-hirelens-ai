import {
  AudioLines,
  Mic,
  MicOff,
} from 'lucide-react'

interface VoiceVisualizerProps {
  name: string
  speaking: boolean
  connected: boolean
  isAgent?: boolean
  muted?: boolean
}

const barHeights = [
  12, 22, 36, 25, 46, 32, 54,
  38, 24, 42, 30, 18, 10,
]

export default function VoiceVisualizer({
  name,
  speaking,
  connected,
  isAgent = false,
  muted = false,
}: VoiceVisualizerProps) {
  const Icon = isAgent
    ? AudioLines
    : muted
      ? MicOff
      : Mic

  const active =
    speaking && connected && !muted

  const status = !connected
    ? 'Not connected'
    : muted
      ? 'Microphone muted'
      : active
        ? 'Speaking'
        : 'Listening'

  return (
    <section
      className={`flex min-h-72 flex-col items-center justify-center rounded-3xl border p-6 transition-colors ${
        active
          ? 'border-teal-500/50 bg-teal-500/5'
          : 'border-slate-800 bg-slate-900/60'
      }`}
    >
      <div
        className={`flex h-24 w-24 items-center justify-center rounded-full border transition-all ${
          active
            ? 'border-teal-400 bg-teal-500/20 shadow-[0_0_40px_rgba(20,184,166,0.15)]'
            : 'border-slate-700 bg-slate-800/60'
        }`}
      >
        <Icon
          size={38}
          className={
            active
              ? 'text-teal-400'
              : 'text-slate-400'
          }
        />
      </div>

      <h2 className="mt-5 text-lg font-semibold text-white">
        {name}
      </h2>

      <p
        className={`mt-2 text-sm ${
          active
            ? 'text-teal-400'
            : 'text-slate-500'
        }`}
      >
        {status}
      </p>

      <div
        aria-hidden="true"
        className="mt-5 flex h-16 items-center justify-center gap-1"
      >
        {barHeights.map((height, index) => (
          <div
            key={index}
            className={`w-1.5 rounded-full transition-all duration-300 ${
              active
                ? 'animate-pulse bg-teal-400'
                : 'bg-slate-700'
            }`}
            style={{
              height: active
                ? `${height}px`
                : '6px',

              animationDelay:
                `${index * 75}ms`,

              animationDuration:
                `${600 + (index % 4) * 180}ms`,
            }}
          />
        ))}
      </div>
    </section>
  )
}