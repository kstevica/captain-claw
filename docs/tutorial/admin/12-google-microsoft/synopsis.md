# Admin 12 · Google and Microsoft for the team

**Length:** about 4 minutes · **Part 4: Connections for everyone** · Essentials ★

## Synopsis

Set up the deck's Google or Microsoft sign-in once. After that, everyone connects their own account with one click.

- **Google** (Connections): your OAuth client's **Client ID** and **Client Secret**, from Google Cloud Console, and the **Redirect URI** to add to that client. Under **Requested scopes**, choose what agents may do. Each scope is badged **sensitive** or **restricted**. **Save credentials**.
- **What members see:** "Your admin already set up Google for everyone…" and a **Connect Google** button.
- **Microsoft 365:** the same with an app registration: **Application (client) ID**, **Client secret (Value)** and **Tenant**.

## By the end, you can

- Set up Google sign-in for everyone on the deck.
- Choose what agents may do in Gmail, Calendar and Drive.
- Do the same for Microsoft 365.

## Before you watch

Chapter 3 (the admin console). The members' side is the user video's Chapter 17.

## Good to know

- **In Google Cloud Console** (shown as a card in the video):
  - make a project;
  - enable the Gmail, Calendar and Drive APIs;
  - set up the consent screen;
  - make an OAuth client of type **Web application**;
  - add the redirect URI shown here.
- **Unverified apps:** while your app is in **Testing**, only the accounts you list as test users can connect, and Google ends their connection after 7 days. Publish the app to keep it.
- **Changing the client or the scopes disconnects everyone.** Each person has to connect again.
- **Kill switches:** `FD_GMAIL_SEND=off` and `FD_IMAP_SEND=off` stop every agent from sending mail on this deck, whatever people choose. Drafts still work.

## Demo state (for the recording)

The admin deck after Chapter 5. Setup removes run.sh's placeholder client. The rig fills in your existing OAuth client (decision A6); the secret shows as dots, and the client ID is visible, so blur it in the edit.
