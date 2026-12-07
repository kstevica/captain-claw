// Captain for Chrome — the service worker.
//
// It opens the side panel (toolbar button, Alt+Shift+C, right-click menu)
// and tells it what a right-click pointed at; the panel does the reading,
// fetching and sending. With "Agents can use this browser" on, it also lends
// the browser to the person's agents (hands.js). And it keeps the list of
// what the person does while they record a process (recorder.js).
//
// In Firefox this is the background script, and the panel is a sidebar
// (sidebarAction): the toolbar button and the right-click menu open it, and
// Alt+Shift+C is Firefox's own _execute_sidebar_action.

import { startHands } from './hands.js'
import { startRecorder } from './recorder.js'

const MENU = [
  { id: 'captain-page', title: 'Send this page to Captain', contexts: ['page'] },
  { id: 'captain-selection', title: 'Send selection to Captain', contexts: ['selection'] },
  { id: 'captain-link', title: 'Send link to Captain', contexts: ['link'] },
  { id: 'captain-image', title: 'Send image to Captain', contexts: ['image'] },
  { id: 'captain-anonymize', title: 'Anonymize with Captain', contexts: ['page', 'selection'] },
]

// Firefox's sidebar (Chrome has chrome.sidePanel instead).
const sidebar = chrome.sidePanel ? null : globalThis.browser?.sidebarAction

function setUp() {
  chrome.sidePanel?.setPanelBehavior({ openPanelOnActionClick: true }).catch(() => {})
  chrome.contextMenus.removeAll(() => {
    for (const item of MENU) chrome.contextMenus.create(item, () => void chrome.runtime.lastError)
  })
}

chrome.runtime.onInstalled.addListener(setUp)
chrome.runtime.onStartup.addListener(setUp)

// Firefox: the toolbar button opens and closes the sidebar (it must be the
// click itself that does — nothing is awaited before it).
if (sidebar) chrome.action.onClicked.addListener(() => { sidebar.toggle().catch(() => {}) })

chrome.contextMenus.onClicked.addListener((info, tab) => {
  if (!tab || tab.id === undefined) return
  // Opening the panel must happen in the click itself (a user gesture).
  if (sidebar) sidebar.open().catch(() => {})
  else chrome.sidePanel.open({ tabId: tab.id }).catch(() => chrome.sidePanel.open({ windowId: tab.windowId }).catch(() => {}))
  const focus = { kind: info.menuItemId.replace('captain-', ''), tabId: tab.id, at: Date.now() }
  if (info.selectionText) focus.selection = String(info.selectionText).slice(0, 20000)
  if (info.linkUrl) focus.link = info.linkUrl
  if (info.srcUrl) focus.src = info.srcUrl
  chrome.storage.session.set({ focus }).catch(() => {})
})

startHands()
startRecorder()
