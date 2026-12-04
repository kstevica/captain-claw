import { useCallback, useEffect, useState } from 'react'
import {
  Bot, Check, ChevronDown, ChevronRight, Download, GraduationCap, Hand, Lightbulb, Pencil, Pin, RefreshCw, ScrollText,
  Undo2, X, type LucideIcon,
} from 'lucide-react'
import type { LessonKind } from '../../services/agentLessons'
import {
  approveProposal, dismissProposal, exportLessons, lessonsOverview, undoProposal,
  type LessonsOverview, type Proposal, type ServedAgentLessons,
} from '../../services/serving'
import { Page, PageHeader, Card, Button, Notice, Pill, Dialog, Segmented, EmptyState, Switch, Field, inputCls, type Tone } from './parts'
import { unixAgo } from './format'

// Lessons from users, on a serving deck (serving_lessons.py): what users taught
// their agents, drafted as lessons by the agents themselves, waiting for the
// agent's manager. Approved, a lesson reaches every user's agent from its next
// message; the file Export makes takes them to the dev deck, so the next
// release carries them. The manager is no admin here: this is their page.

const KIND: Record<LessonKind, { label: string; icon: LucideIcon; tone: Tone }> = {
  rule: { label: 'Rule', icon: ScrollText, tone: 'violet' },
  ask_first: { label: 'Ask first', icon: Hand, tone: 'amber' },
  fact: { label: 'Fact', icon: Lightbulb, tone: 'sky' },
}

const message = (e: unknown) => (e instanceof Error ? e.message : String(e))

function KindPill({ kind }: { kind: LessonKind }) {
  const k = KIND[kind] ?? KIND.rule
  return <Pill tone={k.tone} icon={k.icon}>{k.label}</Pill>
}

export function LessonsConsole({ onWaiting }: { onWaiting?: (n: number) => void }) {
  const [data, setData] = useState<LessonsOverview | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState('')            // the proposal being acted on
  const [editing, setEditing] = useState<{ agent: string; proposal: Proposal } | null>(null)
  const [done, setDone] = useState('')

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const got = await lessonsOverview()
      setData(got)
      setError('')
      onWaiting?.(got.waiting)
    } catch (e) {
      setError(message(e))
    } finally {
      setLoading(false)
    }
  }, [onWaiting])

  useEffect(() => { void load() }, [load])

  const act = async (id: string, run: () => Promise<unknown>, said: string) => {
    setBusy(id)
    setError('')
    setDone('')
    try {
      await run()
      setDone(said)
      await load()
      return true
    } catch (e) {
      setError(message(e))
      return false
    } finally {
      setBusy('')
    }
  }

  const agents = data?.agents ?? []
  return (
    <Page>
      <PageHeader
        icon={GraduationCap}
        title="Lessons from users"
        description={<>
          When a user teaches one of your agents something worth keeping, the agent drafts it as a lesson and it
          waits here. Approve it and every user's agent has it from their next message. Drafts leave out personal
          details: you see how many users taught it, never who.
        </>}
        actions={<Button icon={RefreshCw} busy={loading && !!data} onClick={() => void load()}>Refresh</Button>}
      />

      {error && <Notice tone="red">{error}</Notice>}
      {done && !error && <Notice tone="emerald">{done}</Notice>}

      {!data && loading && <p className="text-sm text-zinc-500">Loading…</p>}

      {data && agents.length === 0 && (
        <EmptyState icon={GraduationCap} title="No served agents of yours">
          An agent is yours here when one of your links serves it. What its users teach it waits on this page for you.
        </EmptyState>
      )}

      {agents.map((a) => (
        <AgentLessons
          key={a.agent}
          entry={a}
          busy={busy}
          onApprove={(p) => void act(p.id, () => approveProposal(a.agent, p.id),
            `Approved: every user of ${a.agent} has it from their next message.`)}
          onEdit={(p) => setEditing({ agent: a.agent, proposal: p })}
          onDismiss={(p) => void act(p.id, () => dismissProposal(a.agent, p.id),
            'Dismissed. One like it won\'t wait here again.')}
          onUndo={(p) => void act(p.id, () => undoProposal(a.agent, p.id),
            `Taken back: it left every user's agent, and it waits here again.`)}
          onError={setError}
        />
      ))}

      {editing && (
        <EditDialog
          proposal={editing.proposal}
          busy={busy === editing.proposal.id}
          onClose={() => setEditing(null)}
          onApprove={async (edit) => {
            const ok = await act(editing.proposal.id, () => approveProposal(editing.agent, editing.proposal.id, edit),
              `Approved as you wrote it: every user of ${editing.agent} has it from their next message.`)
            if (ok) setEditing(null)
          }}
        />
      )}
    </Page>
  )
}

function AgentLessons({ entry, busy, onApprove, onEdit, onDismiss, onUndo, onError }: {
  entry: ServedAgentLessons
  busy: string
  onApprove: (p: Proposal) => void
  onEdit: (p: Proposal) => void
  onDismiss: (p: Proposal) => void
  onUndo: (p: Proposal) => void
  onError: (msg: string) => void
}) {
  const [all, setAll] = useState(false)
  const [exporting, setExporting] = useState(false)
  const { agent, waiting, learned, lessons } = entry

  const download = async () => {
    setExporting(true)
    try {
      await exportLessons(agent)
    } catch (e) {
      onError(message(e))
    } finally {
      setExporting(false)
    }
  }

  return (
    <Card
      icon={Bot}
      title={agent}
      hint={`${waiting.length ? `${waiting.length} waiting` : 'Nothing waiting'} · ${lessons.length} lesson${lessons.length === 1 ? '' : 's'} its users' agents have`}
      action={
        <Button icon={Download} busy={exporting} disabled={!lessons.length} onClick={() => void download()}
          title="A file of its approved lessons. Import it on the dev deck (the agent's Onboarding → Lessons), so its next release carries them.">
          Export for the dev deck
        </Button>
      }
      bodyClassName="p-5 space-y-5"
    >
      {waiting.length > 0 ? (
        <ul className="space-y-3">
          {waiting.map((p) => (
            <li key={p.id} className="rounded-xl border border-zinc-800 bg-zinc-950/40 p-4">
              <div className="flex flex-wrap items-center gap-2">
                <KindPill kind={p.kind} />
                {p.always && <Pill tone="violet" icon={Pin} title="In every conversation, not only when it bears on one">Always in mind</Pill>}
                <span className="text-[11px] text-zinc-500">
                  {p.users > 1 ? `${p.users} users taught it` : 'One user taught it'}{p.created ? ` · ${unixAgo(p.created)}` : ''}
                </span>
              </div>
              <p className="mt-2 whitespace-pre-wrap break-words text-sm leading-relaxed text-zinc-100">{p.text}</p>
              {p.quote && (
                <blockquote className="mt-2 border-l-2 border-zinc-700 pl-3 text-xs italic leading-relaxed text-zinc-500">
                  “{p.quote}”
                </blockquote>
              )}
              <div className="mt-3 flex flex-wrap justify-end gap-2">
                <Button variant="ghost" icon={X} disabled={!!busy} onClick={() => onDismiss(p)}
                  title="Not a lesson. One like it isn't kept again.">Dismiss</Button>
                <Button icon={Pencil} disabled={!!busy} onClick={() => onEdit(p)}>Edit</Button>
                <Button variant="primary" icon={Check} busy={busy === p.id} disabled={!!busy && busy !== p.id}
                  onClick={() => onApprove(p)}>Approve</Button>
              </div>
            </li>
          ))}
        </ul>
      ) : (
        <p className="flex items-center gap-2 text-sm text-zinc-500">
          <Check className="h-4 w-4 text-emerald-500" /> Nothing waiting. New ones show here, with a count beside Lessons.
        </p>
      )}

      {learned.length > 0 && (
        <div>
          <h3 className="mb-2 text-xs font-semibold text-zinc-400">Approved lately</h3>
          <ul className="divide-y divide-zinc-800/80 rounded-xl border border-zinc-800">
            {learned.map((p) => (
              <li key={p.id} className="flex flex-wrap items-start gap-3 px-4 py-3">
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <KindPill kind={p.kind} />
                    {p.always && <Pill tone="violet" icon={Pin}>Always in mind</Pill>}
                    <span className="text-[11px] text-zinc-500">approved {unixAgo(p.settled)}</span>
                  </div>
                  <p className="mt-1.5 break-words text-sm text-zinc-300">{p.text}</p>
                </div>
                <Button variant="ghost" icon={Undo2} busy={busy === p.id} disabled={!!busy && busy !== p.id}
                  onClick={() => onUndo(p)} title="Take it back: it leaves every user's agent, and waits here again.">
                  Undo
                </Button>
              </li>
            ))}
          </ul>
        </div>
      )}

      {lessons.length > 0 && (
        <div>
          <button onClick={() => setAll((v) => !v)} aria-expanded={all}
            className="flex items-center gap-1.5 text-xs font-semibold text-zinc-400 hover:text-zinc-200">
            {all ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
            Every lesson its users taught it ({lessons.length})
          </button>
          {all && (
            <ul className="mt-2 space-y-2">
              {lessons.map((l) => (
                <li key={l.id} className="flex items-start gap-2 text-sm text-zinc-300">
                  <KindPill kind={l.kind} />
                  <span className="min-w-0 flex-1 break-words">{l.text}</span>
                  {l.always && <span title="Always in mind"><Pin className="mt-0.5 h-3.5 w-3.5 shrink-0 text-violet-600 dark:text-violet-400" /></span>}
                  {l.added ? <span className="shrink-0 text-[11px] text-zinc-500">{unixAgo(l.added)}</span> : null}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </Card>
  )
}

function EditDialog({ proposal, busy, onClose, onApprove }: {
  proposal: Proposal
  busy: boolean
  onClose: () => void
  onApprove: (edit: { kind: LessonKind; text: string; always: boolean }) => void
}) {
  const [kind, setKind] = useState<LessonKind>(proposal.kind in KIND ? proposal.kind : 'rule')
  const [text, setText] = useState(proposal.text)
  const [always, setAlways] = useState(proposal.always)
  return (
    <Dialog
      title="Edit the lesson"
      icon={GraduationCap}
      onClose={onClose}
      keepOpen
      wide
      footer={<>
        <Button variant="ghost" onClick={onClose}>Cancel</Button>
        <Button variant="primary" icon={Check} busy={busy} disabled={!text.trim()}
          onClick={() => onApprove({ kind, text: text.trim(), always: kind !== 'fact' && always })}>
          Approve
        </Button>
      </>}
    >
      <div className="space-y-4">
        <Segmented
          label="Kind of lesson"
          value={kind}
          onChange={setKind}
          options={(Object.keys(KIND) as LessonKind[]).map((k) => ({ value: k, label: KIND[k].label }))}
        />
        <Field label="The lesson" hint="Every user's agent follows it as written here, from their next message.">
          <textarea value={text} onChange={(e) => setText(e.target.value)} rows={4} maxLength={2000} autoFocus
            className={`${inputCls} resize-y`} placeholder="The lesson, as the agent should follow it" />
        </Field>
        {kind !== 'fact' && (
          <div className="flex items-start justify-between gap-4">
            <div>
              <div className="text-sm text-zinc-200">Always in mind</div>
              <p className="text-xs text-zinc-500">In every conversation, not only in those it bears on.</p>
            </div>
            <Switch on={always} label="Always in mind" onChange={setAlways} />
          </div>
        )}
        {proposal.quote && (
          <div>
            <div className="mb-1 text-xs font-medium text-zinc-400">What the user said</div>
            <blockquote className="border-l-2 border-zinc-700 pl-3 text-xs italic leading-relaxed text-zinc-500">“{proposal.quote}”</blockquote>
          </div>
        )}
      </div>
    </Dialog>
  )
}
