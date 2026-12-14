// The chat's live line under "… is running a quick task…": what it shows for
// colour codes, a redrawn progress bar, a long line and the agent's
// "still running" heartbeat. Node ≥ 22.18 runs the .ts file directly:
// `node flight-deck/scripts/live-output-check.mjs`.
import { foldLiveOutput, liveOutputText } from '../src/stores/liveOutput.ts'

let failed = 0
const eq = (name, got, want) => {
  const ok = JSON.stringify(got) === JSON.stringify(want)
  if (!ok) failed++
  console.log((ok ? 'PASS ' : 'FAIL ') + name + (ok ? '' : `  got ${JSON.stringify(got)}`))
}
let s = foldLiveOutput(null, '\u001b[32mdone 5/9\u001b[0m\n')
eq('colour codes go', s, { line: 'done 5/9', note: '' })
s = foldLiveOutput(s, ' 10%|#  |\r 20%|## |\r 30%|###|')
eq('a redrawn bar shows its last drawing', s.line, '30%|###|')
eq('an empty chunk changes nothing', foldLiveOutput(s, '\n\n') === s, true)
s = foldLiveOutput(s, '[still running · 2 min · no new output for 1 min]\n')
eq('heartbeat keeps the line', s, { line: '30%|###|', note: '2 min · no new output for 1 min' })
eq('text', liveOutputText(s), '30%|###| · 2 min · no new output for 1 min')
s = foldLiveOutput(s, 'done 6/9\n')
eq('new output clears the note', s, { line: 'done 6/9', note: '' })
eq('[stderr] prefix kept', foldLiveOutput(null, '[stderr] Traceback\n').line, '[stderr] Traceback')
eq('long line is cut', foldLiveOutput(null, 'x'.repeat(500)).line.length, 200)
eq('nothing', liveOutputText(null), '')
process.exit(failed ? 1 : 0)
