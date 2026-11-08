# Admin 6 · Bringing in your team: script

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | **Users**: **Users / Invitations / Waitlist** | — | People come in three ways, and Users shows each: accounts, invitations and the waitlist. | 6 | The three lists |
| 2 | **Invitations** → **Invite by email**: address, name, personal note; **Email from Gmail** → **Send invitation** → "Invitation emailed to … from …" | Click; type; click | Invite someone by email: their address, a role, kiosk mode, a note. It goes from your own Gmail or Outlook. | 12 | Email from Gmail; the result |
| 3 | Another invitation → **Don't email — I'll copy the link** → **Create invitation link** → **Copy link** | Click; type; click | Or make a link and send it yourself. It works once, for seven days. | 7 | Copy link |
| 4 | **Expired 1** → **New link**; back to **Pending** | Click | Expired ones wait here. A new link brings one back. | 5 | Expired; New link |
| 5 | **Users** → **Add user**: email, password, name; **They choose their own password at first sign-in** → **Create user** | Click; type; click | You can also make an account yourself. They choose their own password when they first sign in. | 8 | They choose their own password |
| 6 | **Waitlist**: "When I approve someone, email them" → don't email; **Approve them into kiosk mode**; Freja Nielsen → **Approve**; Lars Petersen → **Reject** | Choose; click | When sign-up is closed, people apply, and say who sent them. You approve, or reject. | 9 | The email choice; kiosk; Freja |
| 7 | The waitlist, empty | — | Next: looking after accounts. | 2 | — |

**Total:** about 50 seconds of narration.

## Notes for the build and the edit

- The localhost warning under the invitation link is real (the demo deck has no `FD_PUBLIC_URL`). The narration can mention it, or the edit can crop it.
- **Product note:** after an approval made with "don't email", the email choice jumps back to Gmail. Approving someone else right after would email them. To fix.

## Recorded

Recorded on 8 November 2026 (`.out/a06-bringing-in-your-team/clip.mp4`, 1:21): beats 1 0:00, 2 0:05, 3 0:26, 4 0:37, 5 0:45, 6 1:00, 7 1:16.
