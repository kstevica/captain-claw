// More of Maya's team, made off camera for the scenes that need it (Chapter 12):
// extra agents of hers on the scripted model, and Jonas Berg, a second member,
// whose agent he shares with her. Needs FD_AGENT_SHARING=true on the deck.

const lib = require('./lib.cjs')

const MODEL = { provider: 'openai', model: 'demo-model', base_url: `http://127.0.0.1:${process.env.MODEL_PORT || 26990}/v1`,
  provider_api_key: 'sk-demo-local', max_context: 160000 }

const list = async (api) => { const p = await api('GET', '/fd/processes'); return Array.isArray(p) ? p : (p.processes || []) }

/** Agents of the caller's on the scripted model, unless they have them: [[name, description], …]. */
async function agents(api, wanted) {
  const have = new Set((await list(api)).map((p) => p.name))
  for (const [name, description] of wanted) {
    if (!have.has(name)) await api('POST', '/fd/spawn-process', { name, description, ...MODEL })
  }
}

/** Jonas Berg, with his agent shared with Maya. */
async function jonasShares(agent = ['Partner Desk', 'Steering notes and sign-off questions']) {
  const admin = await lib.apiAs('admin')
  const users = await admin('GET', '/fd/admin/users')
  const all = Array.isArray(users) ? users : (users.users || [])
  if (!all.some((u) => u.email === lib.PEOPLE.jonas.email)) {
    const made = await admin('POST', '/fd/admin/users', { email: lib.PEOPLE.jonas.email, password: lib.PEOPLE.jonas.password,
      display_name: lib.PEOPLE.jonas.name, role: 'user', kiosk: true, must_change_password: false })
    await admin('PUT', `/fd/admin/users/${made.user.id}`, { plan: 'premium' })
  }
  const jonas = await lib.apiAs('jonas')
  await agents(jonas, [agent])
  let mine
  for (let i = 0; i < 60; i++) {
    mine = (await list(jonas)).find((p) => p.name === agent[0])
    if (mine && mine.agent_ref && mine.status === 'running') break
    await lib.sleep(1000)
  }
  if (!mine || !mine.agent_ref) throw new Error('no agent_ref for ' + agent[0] + ': is FD_AGENT_SHARING on?')
  const roster = await jonas('GET', '/fd/shares/users')
  const maya = (Array.isArray(roster) ? roster : (roster.users || [])).find((u) => u.email === lib.PEOPLE.maya.email)
  await jonas('POST', '/fd/shares', { resource_type: 'agent', resource_id: mine.agent_ref, grantee_id: maya.id, permission: 'view' })
}

module.exports = { agents, jonasShares }
