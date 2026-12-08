export type SkillPriority = 'must' | 'should' | 'nice'

export type InterviewStatus =
  | 'created'
  | 'in_progress'
  | 'completed'
  | 'cancelled'
  | 'failed'

export interface HealthResponse {
  status: string
  service: string
  version: string
}

export interface ReadinessResponse {
  status: string
  database: string
}

export interface JobCreate {
  title: string
  description: string
  skills: Record<string, SkillPriority>
}

export interface JobResponse extends JobCreate {
  id: string
  created_at: string
}

export interface ResumeChunk {
  id: string
  section: string
  text: string
  is_claim: boolean
}

export interface ResumeResponse {
  id: string
  filename: string
  chunk_count: number
  chunks: ResumeChunk[]
  created_at: string
}

export interface InterviewCreate {
  job_id: string
  resume_id: string
}

export interface InterviewResponse {
  id: string
  job_id: string
  resume_id: string
  status: InterviewStatus
  room_name: string | null
  end_reason: string | null
  duration_seconds: number | null
  created_at: string
  started_at: string | null
  ended_at: string | null
}

export interface InterviewTokenResponse {
  interview_id: string
  server_url: string
  room_name: string
  participant_identity: string
  token: string
  expires_in: number
}

export interface TranscriptResponse {
  id: string
  interview_id: string
  transcript_data: Record<string, unknown>
  created_at: string
  updated_at: string
}

export interface ReportResponse {
  id: string
  interview_id: string
  report_data: Record<string, unknown>
  created_at: string
  updated_at: string
}