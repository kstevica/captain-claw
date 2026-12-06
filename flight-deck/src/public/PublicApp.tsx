// The public page: one screen per phase — arrival (the code), the visitor's
// name, a short welcome, the chat, or a screen saying why it can't go on.

import { Leaving, PickStep } from './Agents'
import { BrowserConnect } from './browsers'
import { Chat } from './Chat'
import { FileViewer } from './files'
import { Arrival, BootScreen, NameStep, Welcome } from './Gate'
import { StateScreen } from './StateScreen'
import { useStore } from './store'
import { TableViewer } from './tables'
import { Toast } from './ui'

export function PublicApp() {
  const phase = useStore((s) => s.phase)
  return (
    <>
      {phase === 'boot' && <BootScreen />}
      {phase === 'gate' && <Arrival />}
      {phase === 'name' && <NameStep />}
      {phase === 'pick' && <PickStep />}
      {phase === 'welcome' && <Welcome />}
      {phase === 'chat' && <Chat />}
      {phase === 'chat' && <BrowserConnect />}
      {phase === 'blocked' && <StateScreen />}
      <FileViewer />
      <TableViewer />
      <Leaving />
      <Toast />
    </>
  )
}
