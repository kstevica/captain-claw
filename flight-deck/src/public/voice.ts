// Voice on the visitor's page (public_voice on Flight Deck), when its owner
// turned it on: the agent's answers read aloud as they stream, and voice
// messages.
//
// Reading aloud: Flight Deck sends each answer's speech on the chat socket
// as it is made (fd_speech: base64 16-bit PCM, mono), sentence by sentence
// while the agent still writes. Each piece is scheduled right after the one
// before with Web Audio, so the first sentence plays at once. Browsers only
// let sound start from a tap or a key press: unlock() runs in one (the
// switch, Send).
//
// A voice message is recorded here (MediaRecorder) and sent whole; Flight
// Deck turns it into the text the page then sends as the visitor's message.

import { create } from 'zustand'

interface VoiceState {
  /** The visitor wants answers read aloud (kept per page on this device). */
  reading: boolean
  /** Sound playing now. */
  speaking: boolean
  /** Recording a voice message since (ms), or 0. */
  recordingSince: number
  /** The recording is being turned into text. */
  transcribing: boolean
}

export const useVoice = create<VoiceState>(() => ({
  reading: false, speaking: false, recordingSince: 0, transcribing: false,
}))

const readKey = (slug: string) => `pub-voice-read:${slug}`

export function savedReading(slug: string): boolean {
  try { return localStorage.getItem(readKey(slug)) === '1' } catch { return false }
}

export function saveReading(slug: string, on: boolean): void {
  try {
    if (on) localStorage.setItem(readKey(slug), '1')
    else localStorage.removeItem(readKey(slug))
  } catch { /* private mode: for this visit only */ }
}

// ── Playback ──

type AudioCtor = typeof AudioContext
let ctx: AudioContext | null = null
let nextAt = 0
const playing = new Set<AudioBufferSourceNode>()
/** Answers up to this one aren't played (stopped); ids start again on each socket. */
let dropUpTo = 0
let lastId = 0
/** A byte of a sample split between two pieces. */
let carry: { id: number; byte: number } | null = null

/** In a tap or a key press: the sound may start from now on. */
export function unlock(): void {
  try {
    // iPhone: play like a media app, even with the ring switch off.
    const nav = navigator as Navigator & { audioSession?: { type: string } }
    if (nav.audioSession) nav.audioSession.type = 'playback'
    if (!ctx) {
      const Ctor = (window.AudioContext || (window as unknown as { webkitAudioContext?: AudioCtor }).webkitAudioContext)
      if (!Ctor) return
      ctx = new Ctor()
    }
    if (ctx.state === 'suspended') void ctx.resume()
  } catch { /* no sound on this browser */ }
}

/** A new chat socket: its answers count from 1 again. */
export function newSocket(): void {
  dropUpTo = 0
  lastId = 0
  carry = null
}

/** One piece of an answer's speech: played right after the piece before. */
export function play(id: number, b64: string, rate: number): void {
  if (!ctx || id <= dropUpTo || !b64) return
  lastId = Math.max(lastId, id)
  let bytes: Uint8Array
  try {
    const raw = atob(b64)
    const lead = carry && carry.id === id ? 1 : 0
    bytes = new Uint8Array(raw.length + lead)
    if (lead) bytes[0] = carry!.byte
    for (let i = 0; i < raw.length; i++) bytes[i + lead] = raw.charCodeAt(i)
  } catch {
    return
  }
  carry = bytes.length % 2 ? { id, byte: bytes[bytes.length - 1] } : null
  const n = Math.floor(bytes.length / 2)
  if (!n) return
  const view = new DataView(bytes.buffer, 0, n * 2)
  const buffer = ctx.createBuffer(1, n, rate || 24000)
  const out = buffer.getChannelData(0)
  for (let i = 0; i < n; i++) out[i] = view.getInt16(i * 2, true) / 32768
  const src = ctx.createBufferSource()
  src.buffer = buffer
  src.connect(ctx.destination)
  const at = Math.max(nextAt, ctx.currentTime + 0.05)
  src.start(at)
  nextAt = at + buffer.duration
  playing.add(src)
  src.onended = () => {
    playing.delete(src)
    if (!playing.size) useVoice.setState({ speaking: false })
  }
  if (!useVoice.getState().speaking) useVoice.setState({ speaking: true })
}

/** Quiet now: what is playing stops, and the rest of those answers isn't played. */
export function silence(): void {
  dropUpTo = Math.max(dropUpTo, lastId)
  carry = null
  for (const src of playing) {
    try { src.stop() } catch { /* already over */ }
  }
  playing.clear()
  nextAt = 0
  useVoice.setState({ speaking: false })
}

// ── Recording a voice message ──

/** Flight Deck's limit for one voice message. */
export const RECORD_MAX_S = 120
const TYPES = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/mp4', 'audio/aac']

let recorder: MediaRecorder | null = null
let stream: MediaStream | null = null
let chunks: Blob[] = []

export function canRecord(): boolean {
  return typeof navigator !== 'undefined' && !!navigator.mediaDevices?.getUserMedia && typeof MediaRecorder !== 'undefined'
}

function release(): void {
  stream?.getTracks().forEach((t) => t.stop())
  stream = null
  recorder = null
  useVoice.setState({ recordingSince: 0 })
}

/** Start recording: '' when it started, else why not (for the visitor). */
export async function startRecording(): Promise<string> {
  if (recorder) return ''
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } })
  } catch (e) {
    const name = (e as { name?: string }).name
    return name === 'NotAllowedError' || name === 'SecurityError'
      ? 'Allow the microphone in your browser to send voice messages.'
      : 'No microphone found.'
  }
  const type = TYPES.find((t) => MediaRecorder.isTypeSupported?.(t)) || ''
  try {
    recorder = new MediaRecorder(stream, type ? { mimeType: type } : undefined)
  } catch {
    release()
    return 'This browser can’t record voice messages.'
  }
  chunks = []
  recorder.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data) }
  recorder.start(250)
  useVoice.setState({ recordingSince: Date.now() })
  return ''
}

/** Stop and keep the recording (null when there was none). */
export function stopRecording(): Promise<Blob | null> {
  const rec = recorder
  if (!rec) return Promise.resolve(null)
  return new Promise((resolve) => {
    rec.onstop = () => {
      const type = (rec.mimeType || chunks[0]?.type || 'audio/webm').split(';')[0]
      const blob = chunks.length ? new Blob(chunks, { type }) : null
      chunks = []
      release()
      resolve(blob)
    }
    try { rec.stop() } catch { release(); resolve(null) }
  })
}

/** Stop and throw the recording away. */
export function cancelRecording(): void {
  const rec = recorder
  if (!rec) return
  rec.onstop = () => { chunks = []; release() }
  try { rec.stop() } catch { release() }
}
