# Admin B1 · Connecting decks with BotPort

**Length:** about 3 minutes · **Bonus**

## Synopsis

BotPort connects Flight Decks, so an agent on one deck can hand work to an agent on another, addressed as `Agent@deck`. Each deck dials out to a BotPort hub and keeps one link open; only the hub needs to be reachable.

On **BotPort**:
- **Status:** Off, Connecting…, Connected, Retrying or Error, with this deck's name on the network, the hub, its version, and since when. **Test hub** and **Reconnect**.
- **Connection:** paste the **Join code** the hub's admin made (the hub's dashboard: Decks → Add Flight Deck). The hub address, deck name, key and secret fill in. **Connect to BotPort**, then **Save**: no restart. **Let this deck's agents consult other decks**, and whether **Every user's agents too** may, or only admins'.
- **Exposed agents:** nothing is exposed until you pick it. **Expose every agent**, or tick the ones other decks may use; **Let users share their own agents**. **Accept requests from** any deck on the hub or **Only these decks**. **Remote tasks at once**, **Longest remote task**, and **Tools remote requests may not use**.
- **Network:** the other decks on the hub and the agents each one shares.
- **Activity:** work done for others, work asked of them, what's running now and recently.

## By the end, you can

- Put your deck on a BotPort hub with a join code.
- Choose exactly what other decks may ask of your agents.

## Before you watch

Chapter 3 (the admin console). Setting up a hub is in `docs/botport-deployment.md`.

## Good to know

- A remote request always runs in a separate lane of the agent, never its owner's main chat. It can never write email, and it can't reach back into the network.
- On a hub reachable from the internet, list the decks you trust instead of accepting any deck, and reach the hub over `wss://` or a VPN.
- `FD_BOTPORT_*` environment variables can pin these fields; the page then shows them as locked.

## Demo state (for the recording)

`partner.sh`, beside `run.sh`, starts this repository's own BotPort hub at `ws://botport.northwind.localhost:23181/ws`, with auth on. It adds two decks the way the hub's dashboard does: `northwind` and `lindqvist`. It also starts Lindqvist Logistics' deck (Northwind's client) on :25292, with one agent on the scripted model, Route Planner, connected and shared. Northwind's join code is written to `.run/botport/northwind.join`. The scene's setup takes Northwind off the hub, with nothing exposed.
