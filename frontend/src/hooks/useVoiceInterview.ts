import {
  useCallback,
  useEffect,
  useRef,
  useState,
} from 'react'

import {
  Room,
  RoomEvent,
  Track,
  ParticipantKind,
} from 'livekit-client'

import { api } from '../api/client'

import type {
  InterviewResponse,
} from '../api/types'

export type VoiceStatus =
  | 'idle'
  | 'connecting'
  | 'waiting_for_agent'
  | 'connected'
  | 'reconnecting'
  | 'finalizing'
  | 'finished'
  | 'error'

function isTerminal(status: string): boolean {
  return [
    'completed',
    'cancelled',
    'failed',
  ].includes(status)
}

function getErrorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : 'An unexpected voice connection error occurred.'
}

export function useVoiceInterview(interviewId: string) {
  const roomRef = useRef<Room | null>(null)

  const mountedRef = useRef(false)
  const joiningRef = useRef(false)
  const attemptedRef = useRef(false)
  const terminalRef = useRef(false)

  const audioElementsRef =
    useRef<Set<HTMLMediaElement>>(new Set())

  const [status, setStatus] =
    useState<VoiceStatus>('idle')

  const [error, setError] = useState('')
  const [muted, setMuted] = useState(false)
  const [agentConnected, setAgentConnected] = useState(false)
  const [agentSpeaking, setAgentSpeaking] = useState(false)
  const [candidateSpeaking, setCandidateSpeaking] = useState(false)
  const [audioBlocked, setAudioBlocked] = useState(false)

  const [elapsedSeconds, setElapsedSeconds] = useState(0)
  const [startedAt, setStartedAt] = useState<number | null>(null)

  const [session, setSession] =
    useState<InterviewResponse | null>(null)

  const [transcriptReady, setTranscriptReady] =
    useState(false)

  const [polling, setPolling] = useState(false)
  const [pollWarning, setPollWarning] = useState('')

  const removeAudioElements = useCallback(() => {
    for (const element of audioElementsRef.current) {
      element.remove()
    }

    audioElementsRef.current.clear()
  }, [])

  const disconnectRoom = useCallback(async () => {
    const room = roomRef.current
    roomRef.current = null

    if (room) {
      room.removeAllListeners()

      try {
        await room.disconnect()
      } catch {
        // Continue local cleanup even if disconnect fails.
      }
    }

    removeAudioElements()
  }, [removeAudioElements])

  useEffect(() => {
    mountedRef.current = true

    return () => {
      mountedRef.current = false
      void disconnectRoom()
    }
  }, [disconnectRoom])

  useEffect(() => {
    if (startedAt === null || status === 'finished') {
      return
    }

    function updateTimer() {
      if (startedAt === null) return

      setElapsedSeconds(
        Math.max(
          0,
          Math.floor((Date.now() - startedAt) / 1000),
        ),
      )
    }

    updateTimer()

    const timer = window.setInterval(updateTimer, 1000)

    return () => window.clearInterval(timer)
  }, [startedAt, status])

  useEffect(() => {
    if (!polling || !interviewId) return

    let active = true
    let timer: number | undefined

    const pollingStarted = Date.now()

    async function pollSession() {
      try {
        const current =
          await api.getInterview(interviewId)

        if (!active) return

        setSession(current)
        setPollWarning('')

        if (isTerminal(current.status)) {
          terminalRef.current = true

          setStatus('finished')
          setAgentSpeaking(false)
          setCandidateSpeaking(false)
          setAgentConnected(false)

          if (current.duration_seconds !== null) {
            setElapsedSeconds(
              Math.floor(current.duration_seconds),
            )
          }

          await disconnectRoom()

          if (!active) return

          try {
            await api.getTranscript(interviewId)

            if (!active) return

            setTranscriptReady(true)
            setPolling(false)
            return
          } catch {
            if (!active) return

            setPollWarning(
              'Interview ended, but the transcript is not available yet.',
            )
          }
        }
      } catch {
        if (!active) return

        setPollWarning(
          'Unable to refresh interview status. Retrying...',
        )
      }

      if (!active) return

      if (Date.now() - pollingStarted > 20 * 60 * 1000) {
        setPolling(false)

        setPollWarning(
          'Automatic status monitoring stopped. Refresh the status manually.',
        )

        return
      }

      timer = window.setTimeout(pollSession, 2500)
    }

    void pollSession()

    return () => {
      active = false

      if (timer !== undefined) {
        window.clearTimeout(timer)
      }
    }
  }, [polling, interviewId, disconnectRoom])

  const join = useCallback(async () => {
    if (
      !interviewId ||
      joiningRef.current ||
      attemptedRef.current ||
      roomRef.current
    ) {
      return
    }

    joiningRef.current = true

    setStatus('connecting')
    setError('')
    setPollWarning('')
    setTranscriptReady(false)

    let permissionStream: MediaStream | null = null

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error(
          'Microphone access requires localhost or HTTPS.',
        )
      }

      permissionStream =
        await navigator.mediaDevices.getUserMedia({
          audio: true,
        })

      permissionStream.getTracks().forEach(
        (track) => track.stop(),
      )

      permissionStream = null

      if (!mountedRef.current) return

      const current =
        await api.getInterview(interviewId)

      if (!mountedRef.current) return

      setSession(current)

      if (current.status !== 'created') {
        throw new Error(
          'This interview is not available for a new connection.',
        )
      }

      const tokenResponse =
        await api.createToken(interviewId)

      if (!mountedRef.current) return

      const room = new Room({
        adaptiveStream: true,
        dynacast: true,
      })

      roomRef.current = room

      function updateAgentPresence() {
        if (
          !mountedRef.current ||
          roomRef.current !== room
        ) {
          return
        }

        const agent = Array.from(
          room.remoteParticipants.values(),
        ).find(
          (participant) =>
            participant.kind === ParticipantKind.AGENT,
        )

        setAgentConnected(Boolean(agent))

        if (agent) {
          setStatus((previous) =>
            previous === 'finished' ||
            previous === 'finalizing'
              ? previous
              : 'connected',
          )
        }
      }

      room.on(
        RoomEvent.TrackSubscribed,
        (track) => {
          if (
            !mountedRef.current ||
            roomRef.current !== room
          ) {
            return
          }

          if (track.kind !== Track.Kind.Audio) {
            return
          }

          const element = track.attach()

          element.autoplay = true
          element.style.display = 'none'

          document.body.appendChild(element)

          audioElementsRef.current.add(element)

          void element.play().catch(() => {
            if (mountedRef.current) {
              setAudioBlocked(true)
            }
          })
        },
      )

      room.on(
        RoomEvent.TrackUnsubscribed,
        (track) => {
          for (const element of track.detach()) {
            element.remove()

            audioElementsRef.current.delete(element)
          }
        },
      )

      room.on(
        RoomEvent.ParticipantConnected,
        () => {
          updateAgentPresence()
        },
      )

      room.on(
        RoomEvent.ParticipantDisconnected,
        (participant) => {
          if (
            !mountedRef.current ||
            roomRef.current !== room
          ) {
            return
          }

          if (participant.kind === ParticipantKind.AGENT) {
            setAgentConnected(false)
            setAgentSpeaking(false)
            setCandidateSpeaking(false)

            if (!terminalRef.current) {
              setStatus('finalizing')
              setPolling(true)
            }
          }
        },
      )

      room.on(
        RoomEvent.ActiveSpeakersChanged,
        (speakers) => {
          if (
            !mountedRef.current ||
            roomRef.current !== room
          ) {
            return
          }

          setCandidateSpeaking(
            speakers.some(
              (speaker) =>
                speaker.identity ===
                room.localParticipant.identity,
            ),
          )

          setAgentSpeaking(
            speakers.some(
              (speaker) =>
                speaker.kind === ParticipantKind.AGENT,
            ),
          )
        },
      )

      room.on(RoomEvent.Reconnecting, () => {
        if (
          !mountedRef.current ||
          roomRef.current !== room
        ) {
          return
        }

        setStatus('reconnecting')
        setAgentSpeaking(false)
        setCandidateSpeaking(false)
      })

      room.on(RoomEvent.Reconnected, () => {
        if (
          !mountedRef.current ||
          roomRef.current !== room
        ) {
          return
        }

        setStatus('waiting_for_agent')
        updateAgentPresence()
      })

      room.on(RoomEvent.Disconnected, () => {
        if (
          !mountedRef.current ||
          roomRef.current !== room
        ) {
          return
        }

        setAgentConnected(false)
        setAgentSpeaking(false)
        setCandidateSpeaking(false)

        removeAudioElements()

        if (!terminalRef.current) {
          setStatus('finalizing')
          setPolling(true)

          setPollWarning(
            'Voice connection closed. Waiting for backend finalization.',
          )
        }
      })

      room.on(
        RoomEvent.AudioPlaybackStatusChanged,
        () => {
          if (
            mountedRef.current &&
            roomRef.current === room
          ) {
            setAudioBlocked(!room.canPlaybackAudio)
          }
        },
      )

      // Once a room connection is attempted, do not
      // automatically reuse this interview session.
      attemptedRef.current = true

      await room.connect(
        tokenResponse.server_url,
        tokenResponse.token,
      )

      if (
        !mountedRef.current ||
        roomRef.current !== room
      ) {
        await room.disconnect()
        return
      }

      try {
        await room.startAudio()
      } catch {
        setAudioBlocked(true)
      }

      await room.localParticipant.setMicrophoneEnabled(true)

      if (
        !mountedRef.current ||
        roomRef.current !== room
      ) {
        await room.disconnect()
        return
      }

      setMuted(false)
      setStartedAt(Date.now())
      setStatus('waiting_for_agent')
      setPolling(true)

      updateAgentPresence()

    } catch (err) {
      if (mountedRef.current) {
        setError(getErrorMessage(err))
        setStatus('error')

        if (attemptedRef.current) {
          setPolling(true)
        }
      }

      await disconnectRoom()

    } finally {
      permissionStream?.getTracks().forEach(
        (track) => track.stop(),
      )

      joiningRef.current = false
    }
  }, [
    interviewId,
    disconnectRoom,
    removeAudioElements,
  ])

  const toggleMicrophone = useCallback(async () => {
    const room = roomRef.current

    if (!room) return

    try {
      const enabled =
        !room.localParticipant.isMicrophoneEnabled

      await room.localParticipant
        .setMicrophoneEnabled(enabled)

      if (!mountedRef.current) return

      setMuted(!enabled)

      if (!enabled) {
        setCandidateSpeaking(false)
      }
    } catch (err) {
      setError(getErrorMessage(err))
    }
  }, [])

  const enableAudio = useCallback(async () => {
    const room = roomRef.current

    if (!room) return

    try {
      await room.startAudio()

      for (const element of audioElementsRef.current) {
        await element.play()
      }

      setAudioBlocked(!room.canPlaybackAudio)
    } catch (err) {
      setError(getErrorMessage(err))
    }
  }, [])

  const leave = useCallback(async () => {
    setStatus('finalizing')
    setAgentSpeaking(false)
    setCandidateSpeaking(false)
    setAgentConnected(false)

    setPollWarning(
      'You disconnected from the voice room. Waiting for the backend to determine the final interview status.',
    )

    await disconnectRoom()

    setPolling(true)
  }, [disconnectRoom])

  const refreshStatus = useCallback(async () => {
    try {
      const current =
        await api.getInterview(interviewId)

      if (!mountedRef.current) return

      setSession(current)

      if (isTerminal(current.status)) {
        terminalRef.current = true

        setStatus('finished')
        setAgentConnected(false)
        setAgentSpeaking(false)
        setCandidateSpeaking(false)

        if (current.duration_seconds !== null) {
          setElapsedSeconds(
            Math.floor(current.duration_seconds),
          )
        }

        await disconnectRoom()
      }

      setPolling(true)

    } catch (err) {
      setError(getErrorMessage(err))
    }
  }, [interviewId, disconnectRoom])

  return {
    status,
    error,
    muted,
    agentConnected,
    agentSpeaking,
    candidateSpeaking,
    audioBlocked,
    elapsedSeconds,
    session,
    transcriptReady,
    pollWarning,
    join,
    leave,
    toggleMicrophone,
    enableAudio,
    refreshStatus,
  }
}
