// What a running command is printing, for the chat's busy line.
//
// The agent streams a shell command's output line by line (`tool_stream`).
// The chat shows the latest line under "Captain is running a quick task…", so
// a script that reports its progress can be followed while it runs. A command
// that stays silent sends a heartbeat instead ("[still running · 6 min · no
// output yet]", captain_claw/tools/shell.py): that becomes the note beside the
// last line, never the line itself.

export interface LiveOutput {
  /** The latest line the command printed; '' before the first one. */
  line: string
  /** How long it has run and been quiet, from the agent's heartbeat; '' while
   *  output keeps coming. */
  note: string
}

/** How the agent's heartbeat line opens (shell.py HEARTBEAT_MARK). */
export const HEARTBEAT_MARK = '[still running'
const MAX_LINE = 200
// Colour and cursor codes a command writes for a terminal.
// eslint-disable-next-line no-control-regex
const ANSI = /\u001b\[[0-9;?]*[ -/]*[@-~]/g

/** The last thing a chunk shows: its last non-empty line, and of a line
 *  redrawn in place (a progress bar's carriage returns) the last drawing. */
function lastLine(chunk: string): string {
  const lines = chunk.replace(ANSI, '').split('\n')
  for (let i = lines.length - 1; i >= 0; i--) {
    const drawn = lines[i].split('\r').map((p) => p.trim()).filter(Boolean)
    if (drawn.length) return drawn[drawn.length - 1]
  }
  return ''
}

/** Fold one streamed chunk into what the chat shows. A chunk with nothing to
 *  show leaves it as it was. */
export function foldLiveOutput(prev: LiveOutput | null | undefined, chunk: string): LiveOutput | null {
  const last = lastLine(String(chunk ?? ''))
  if (!last) return prev ?? null
  if (last.startsWith(HEARTBEAT_MARK)) {
    const note = last.slice(HEARTBEAT_MARK.length).replace(/\]$/, '').replace(/^[\s·]+/, '').trim()
    return { line: prev?.line ?? '', note }
  }
  return { line: last.length > MAX_LINE ? `${last.slice(0, MAX_LINE - 1)}…` : last, note: '' }
}

/** The line under the busy indicator, or '' when there is nothing to show. */
export function liveOutputText(live: LiveOutput | null | undefined): string {
  if (!live) return ''
  if (live.line && live.note) return `${live.line} · ${live.note}`
  if (live.line) return live.line
  return live.note ? `Still running · ${live.note}` : ''
}
