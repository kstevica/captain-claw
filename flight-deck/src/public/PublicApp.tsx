// The public page: one screen per phase — arrival (the code), the visitor's
// name, a short welcome, the chat, or a screen saying why it can't go on.
// Over the chat, the deck's update notice (UpdateNotice).

import { Leaving, PickStep } from './Agents'
import { BrowserConnect } from './browsers'
import { Chat } from './Chat'
import { FileViewer } from './files'
import { Arrival, BootScreen, NameStep, Welcome } from './Gate'
import { StateScreen } from './StateScreen'
import { useStore } from './store'
import { TableViewer } from './tables'
import { AppRunner } from './apps'
import { Toast } from './ui'
import { UpdateNotice } from './UpdateNotice'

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
      {phase === 'chat' && <UpdateNotice />}
      {phase === 'blocked' && <StateScreen />}
      <FileViewer />
      <TableViewer />
      <AppRunner />
      <Leaving />
      <Toast />
    </>
  )
}
