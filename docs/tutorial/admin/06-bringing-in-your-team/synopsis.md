# Admin 6 · Bringing in your team

**Length:** about 5 minutes · **Part 2: People** · Essentials ★

## Synopsis

Get people onto the deck in the way that suits you. Everything is on **Users**, in three lists: **Users**, **Invitations** and **Waitlist**.

- **Invite by email:** their address and name, a role, kiosk mode, and a personal note. Send it from your own **Gmail** or **Outlook**, or **Don't email — I'll copy the link** and pass the link on yourself. The link works once and lasts 7 days.
- **The invitation list:** **Pending**, **Expired** and **Accepted**. **Resend** an invitation, or make a **New link** (the old one stops working).
- **Add user:** make the account yourself, with a password you pass on. **They choose their own password at first sign-in** makes them replace it. No email goes out.
- **The waitlist:** when sign-up is closed, people can apply, naming who recommended them. Choose whether approving emails them, and whether they start in kiosk mode. Then **Approve** or **Reject**; a rejected applicant can apply again later.

## By the end, you can

- Invite people by email or by link.
- Make an account yourself.
- Run a waitlist.

## Before you watch

Chapter 3 (the admin console). For emailed invitations, your own Google or Microsoft account connected (Chapter 12, and the user video's Chapter 17).

## Good to know

- **Email** goes from your own mailbox. There's no mail server to set up, and replies come to you.
- **Set `FD_PUBLIC_URL`** to your deck's public address, or invitation links point at the machine itself. The page warns you.
- **Sign-up modes:** sign-up is closed with a waitlist by default. Switch the waitlist off in Settings → Sign-up, and the sign-in page says an administrator creates accounts. Open sign-up (anyone can make an account) is the environment setting `FD_REGISTRATION_OPEN`, which needs a restart.

## Demo state (for the recording)

The admin deck after Chapter 12, with Lena's Google connected (Maya's demo account, decision A7):
- **Invitations:** the emailed one really goes out, to a +address of that demo inbox. One invitation from the seed has expired.
- **Waitlist:** two applications. Approval is set not to email, because the applicants are made up.
