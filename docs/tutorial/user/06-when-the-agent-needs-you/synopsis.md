# 6 · When the agent needs you

**Length:** about 3 minutes · **Part 2: Working with an agent** · Essentials ★

## Synopsis

What happens when an agent can't simply carry on:

- **It asks you something:** a question window opens. You answer, pick an option, or decline.
- **You write while it's busy:** the message waits under the chat and goes when the agent is free. You can also hand it to the running turn now, or take it back.
- **It's asleep:** an idle agent takes a nap to save resources. Write to it, or press **Wake up now**.
- **Your daily allowance:** the bar above the chat says what's left today, when it resets, and what to do when it runs out.

## By the end, you can

- Answer or decline an agent's question.
- Send a message to a busy agent without losing it.
- Wake an agent.
- Read your daily allowance and use a free reset or your own keys.

## Before you watch

Chapter 5.

## If you don't see it

- **No allowance bar:** your deck has no daily limits for you.
- **No "Use a free reset":** your admin hasn't given you any resets.
- **No "Use my own keys":** your admin hasn't allowed your own AI keys.

## Demo state (for the recording)

- The Inbox Assistant asks a multiple-choice question through `ask_user`.
- A slow turn to write into while the agent is busy.
- A deck started with a short idle time, so one agent is asleep:
  - `FD_AGENT_IDLE_STOP_S=60`, `FD_AGENT_IDLE_TICK_S=5`.
- Maya's allowance set low for the last beats:
  - a per-user `messages_per_day` of 20, with most of it used;
  - one free reset granted;
  - own keys allowed.

**Moved:** the reasoning-effort picker appears only for models Captain knows. It moves to Chapter 11, which is recorded on the real model.
