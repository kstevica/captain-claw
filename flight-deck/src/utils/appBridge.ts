// Agent apps (captain_claw/flight_deck/agent_apps.py): the page side of an
// app's bridge. The app runs in a sandboxed frame (opaque origin, no network);
// its window.captain posts requests here, and the handlers answer through
// Flight Deck as the person using it — or, in the owner's preview, from
// memory. Used by the visitor page, the owner's console and a member's panel.
//
// A request counts only when it comes from THIS frame's window and carries
// the nonce put in the frame's address (#cc=…) when it was opened: a document
// the frame navigated to has neither.

export const FRAME_SANDBOX =
  'allow-scripts allow-forms allow-popups allow-popups-to-escape-sandbox allow-modals allow-downloads'
/** An app of a creator the deck doesn't trust: a window it opens stays sandboxed
 *  too (the frame's own CSP says the same: agent_apps.CONTAINED_SANDBOX). */
export const CONTAINED_SANDBOX = FRAME_SANDBOX.replace(' allow-popups-to-escape-sandbox', '')

export interface AppField { name: string; type: string }

export interface AppRecord { _id: number; [field: string]: unknown }

export interface ListOptions { limit?: number; offset?: number; order?: 'newest' | 'oldest' }

export interface AppHandlers {
  me(): Promise<{ name: string; kind: 'visitor' | 'member' | 'owner' | 'preview' }>
  list(o: ListOptions): Promise<{ rows: AppRecord[]; total: number }>
  save(rows: unknown[]): Promise<AppRecord[]>
  update(id: number, values: unknown): Promise<AppRecord>
  remove(id: number): Promise<boolean>
  /** Put text in the person's chat as their message (rejects when not allowed). */
  send(text: string): Promise<boolean>
  close(): void
}

export function newNonce(): string {
  const a = new Uint8Array(16)
  crypto.getRandomValues(a)
  return Array.from(a, (b) => b.toString(16).padStart(2, '0')).join('')
}

/** The frame's address: Flight Deck's signed one, with the nonce after #. */
export function frameSrc(url: string, nonce: string): string {
  return `${url.split('#')[0]}#cc=${nonce}`
}

const MAX_TEXT = 4000

function message(e: unknown): string {
  const m = (e as { message?: unknown })?.message
  return typeof m === 'string' && m ? m.slice(0, 300) : 'That didn’t work'
}

/** Answer the frame's requests until the returned function is called. */
export function attachBridge(frame: HTMLIFrameElement, nonce: string, h: AppHandlers): () => void {
  const reply = (re: unknown, ok: boolean, payload: unknown) => {
    const msg = ok ? { cc: 'captain-app', n: nonce, re, ok, data: payload }
      : { cc: 'captain-app', n: nonce, re, ok, error: payload }
    frame.contentWindow?.postMessage(msg, '*')
  }
  const onMessage = (e: MessageEvent) => {
    if (!frame.contentWindow || e.source !== frame.contentWindow) return
    const d = e.data as { cc?: unknown; n?: unknown; id?: unknown; op?: unknown; args?: unknown } | null
    if (!d || d.cc !== 'captain-app' || d.n !== nonce || typeof d.id !== 'number') return
    const args = (d.args && typeof d.args === 'object' ? d.args : {}) as Record<string, unknown>
    const id = d.id
    const run = async (): Promise<unknown> => {
      switch (d.op) {
        case 'ready': return true
        case 'me': return h.me()
        case 'list': {
          const order = args.order === 'oldest' ? 'oldest' : 'newest'
          const limit = Math.max(1, Math.min(500, Number(args.limit) || 100))
          const offset = Math.max(0, Number(args.offset) || 0)
          return h.list({ limit, offset, order })
        }
        case 'save': {
          const rows = Array.isArray(args.rows) ? args.rows : []
          if (!rows.length || rows.length > 50) throw new Error('Save 1 to 50 records at a time')
          return h.save(rows)
        }
        case 'update': {
          const rid = Number(args.id)
          if (!Number.isInteger(rid) || rid < 1) throw new Error('No such record')
          return h.update(rid, args.values)
        }
        case 'remove': {
          const rid = Number(args.id)
          if (!Number.isInteger(rid) || rid < 1) throw new Error('No such record')
          return h.remove(rid)
        }
        case 'send': {
          const text = String(args.text ?? '').trim()
          if (!text) throw new Error('Nothing to send')
          if (text.length > MAX_TEXT) throw new Error(`${MAX_TEXT.toLocaleString()} characters at most`)
          return h.send(text)
        }
        case 'close': h.close(); return true
        default: throw new Error('Unknown request')
      }
    }
    run().then((data) => reply(id, true, data ?? null), (err) => reply(id, false, message(err)))
  }
  window.addEventListener('message', onMessage)
  return () => window.removeEventListener('message', onMessage)
}

/** The owner's preview: records kept in memory, nothing reaches the agent. */
export function previewHandlers(fields: AppField[], close: () => void, onSend: (text: string) => void): AppHandlers {
  let rows: AppRecord[] = []
  let next = 1
  const known = new Set(fields.map((f) => f.name))
  const clean = (raw: unknown): Record<string, unknown> => {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) throw new Error('A record is an object of field names and plain values')
    const out: Record<string, unknown> = {}
    for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
      if (k === 'saved_at') continue
      if (!known.has(k)) throw new Error(`Unknown field: ${k}`)
      out[k] = v && typeof v === 'object' ? JSON.stringify(v) : v
    }
    return out
  }
  return {
    me: async () => ({ name: 'Preview', kind: 'preview' }),
    list: async ({ limit = 100, offset = 0, order = 'newest' }) => {
      const sorted = order === 'oldest' ? rows : [...rows].reverse()
      return { rows: sorted.slice(offset, offset + limit), total: rows.length }
    },
    save: async (items) => {
      const saved = items.map((r) => ({ ...clean(r), _id: next++, saved_at: new Date().toISOString().slice(0, 19) + '+00:00' }) as AppRecord)
      rows = [...rows, ...saved]
      return saved
    },
    update: async (id, values) => {
      const at = rows.findIndex((r) => r._id === id)
      if (at < 0) throw new Error('No such record')
      rows = rows.map((r, i) => (i === at ? { ...r, ...clean(values) } : r))
      return rows[at]
    },
    remove: async (id) => {
      if (!rows.some((r) => r._id === id)) throw new Error('No such record')
      rows = rows.filter((r) => r._id !== id)
      return true
    },
    send: async (text) => { onSend(text); return true },
    close,
  }
}
