import { useChatStore } from '../../stores/chatStore'
import { useProcessStore } from '../../stores/processStore'
import { stripOwnerBlock } from '../layout/agentSetup'

/** An agent's instructions after Flight Deck changed its owner's block (a knowledge base's suggestions given
 *  to it, its knowledge moved into one): what was stored — or, without accounts, this browser's copy with the
 *  new block — mirrored, and sent to its chat again. */
export function mirrorInstructions(slug: string, res: { stored: boolean; instructions: string; block: string }): void {
  const procs = useProcessStore.getState()
  const had = procs.getFleetInstructions(slug)
  const next = res.stored ? res.instructions : [stripOwnerBlock(had), res.block].filter(Boolean).join('\n\n')
  if (next !== had) {
    void procs.setFleetInstructions(slug, next)
      .then(() => useChatStore.getState().resendFleetIdentity(`proc-${slug}`))
  }
}
