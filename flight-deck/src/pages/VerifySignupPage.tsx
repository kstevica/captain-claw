import { useEffect, useRef, useState } from 'react'
import { ArrowRight, Loader2, LogOut, MailCheck } from 'lucide-react'
import { logoutUser, useAuthStore, verifySignUp } from '../stores/authStore'
import { AuthCard, AuthError, AuthShell } from '../components/auth/AuthShell'

// <deck>/verify#<token>: the link in the email sent at sign-up when the deck
// asks new accounts to confirm their address (Settings → Sign-up). Opening it
// makes the account and signs them in. The token rides in the fragment, so it
// never reaches a server log, and only this page's request spends it: a mail
// scanner that fetches the link opens nothing.

export const VERIFY_PATH = '/verify'

function verifyToken(): string {
  try { return decodeURIComponent(window.location.hash.replace(/^#/, '')).trim() } catch { return '' }
}

function leaveVerifyPage() {
  window.history.replaceState(null, '', '/')
}

export function VerifySignupPage({ onLeave }: { onLeave: () => void }) {
  const currentUser = useAuthStore((s) => s.user)
  const signingOut = useAuthStore((s) => s.signingOut)
  const instanceName = useAuthStore((s) => s.branding.name)
  const [token] = useState(verifyToken)
  const [error, setError] = useState(token ? '' : 'This link is missing its code. Open the link from your email again.')
  // Someone was already signed in in this browser when the link opened:
  // confirming would swap their session, so they sign out first.
  const [someoneSignedIn, setSomeoneSignedIn] = useState(() => useAuthStore.getState().isAuthenticated)
  // The link works once: never send it twice (React runs effects twice in development).
  const sent = useRef(false)

  const goToApp = () => { leaveVerifyPage(); onLeave() }

  useEffect(() => {
    if (!token || someoneSignedIn || sent.current) return
    sent.current = true
    // Off /verify first: once signed in, App renders the app at "/".
    leaveVerifyPage()
    verifySignUp(token)
      .then(() => onLeave())
      .catch((e) => {
        window.history.replaceState(null, '', `${VERIFY_PATH}#${token}`)
        setError(e instanceof Error ? e.message : String(e))
      })
  }, [token, someoneSignedIn, onLeave])

  const heading = (
    <div className="mb-6">
      <div className="mb-5 flex h-11 w-11 items-center justify-center rounded-xl bg-violet-500/15 ring-1 ring-violet-300/25">
        <MailCheck className="h-5 w-5 text-violet-200" />
      </div>
      <h2 className="text-2xl font-semibold tracking-tight text-white">Confirm your email</h2>
      <p className="mt-1.5 text-sm leading-relaxed text-white/55">Your account on {instanceName}.</p>
    </div>
  )

  if (someoneSignedIn) {
    return (
      <AuthShell>
        <AuthCard>
          {heading}
          <p className="text-sm leading-relaxed text-white/60">
            You're signed in as <span className="text-white/85">{currentUser?.email}</span>. To open the new
            account, sign out first — then open the link again if it doesn't come back on its own.
          </p>
          <div className="mt-6 space-y-3">
            <button
              type="button"
              onClick={() => { void logoutUser().then((out) => { if (out) setSomeoneSignedIn(false) }) }}
              disabled={signingOut}
              className="fd-auth-primary flex h-11 w-full items-center justify-center gap-2 rounded-xl text-sm font-medium text-white"
            >
              {signingOut ? <Loader2 className="h-4 w-4 animate-spin" /> : <LogOut className="h-4 w-4" />}
              {signingOut ? 'Signing out…' : 'Sign out'}
            </button>
            <button
              type="button"
              onClick={goToApp}
              className="mx-auto flex items-center gap-1.5 text-xs text-white/45 transition-colors hover:text-white/80"
            >
              Continue as {currentUser?.display_name || currentUser?.email}
            </button>
          </div>
        </AuthCard>
      </AuthShell>
    )
  }

  return (
    <AuthShell>
      <AuthCard>
        {heading}
        {error ? (
          <div className="space-y-5">
            <AuthError>{error}</AuthError>
            <button
              type="button"
              onClick={goToApp}
              className="fd-auth-primary flex h-11 w-full items-center justify-center gap-2 rounded-xl text-sm font-medium text-white"
            >
              Go to sign in <ArrowRight className="h-4 w-4" />
            </button>
          </div>
        ) : (
          <div className="flex items-center justify-center gap-2 py-6 text-sm text-white/50">
            <Loader2 className="h-5 w-5 animate-spin text-white/40" /> Opening your account…
          </div>
        )}
      </AuthCard>
    </AuthShell>
  )
}
