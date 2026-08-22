"use client";

import React, { useState, useEffect } from "react";
import { supabase } from "@/lib/supabase";
import styles from "./LoginGate.module.css";

// Sign-in modal. Rendered as a dismissible overlay; pass onClose to handle
// dismissal.
//
// 2026-06-18 (SECURITY_AUDIT_AND_PROMPT.md P0 #5): password policy mirrored
// client-side from the Supabase Auth settings (min 10 chars + at least one
// letter and one number) so users get immediate inline feedback instead of only
// a post-submit rejection. The server stays the source of truth — including the
// HaveIBeenPwned leaked-password check — and any server error (e.g. "password is
// known to be compromised") is surfaced verbatim in `msg` below.
const PW_MIN = 10;
function passwordIssues(pw: string): string[] {
  const out: string[] = [];
  if (pw.length < PW_MIN) out.push(`at least ${PW_MIN} characters`);
  if (!/[A-Za-z]/.test(pw)) out.push("a letter");
  if (!/[0-9]/.test(pw)) out.push("a number");
  return out;
}

export default function LoginGate({ onClose }: { onClose: () => void }) {
  const [mode, setMode] = useState<"signin" | "signup">("signin");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  const redirectTo =
    typeof window !== "undefined" ? `${window.location.origin}/app` : undefined;

  // Close on Escape.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const oauth = async (provider: "google" | "github") => {
    setBusy(true);
    setMsg(null);
    const { error } = await supabase.auth.signInWithOAuth({
      provider,
      options: { redirectTo },
    });
    if (error) {
      setMsg(error.message);
      setBusy(false);
    }
  };

  const submitEmail = async (e: React.FormEvent) => {
    e.preventDefault();
    setMsg(null);
    // Enforce the password policy before hitting the network on signup so the
    // user gets instant feedback. (Server re-checks + runs the leaked-password
    // test regardless.)
    if (mode === "signup") {
      const issues = passwordIssues(password);
      if (issues.length) {
        setMsg(`Password needs ${issues.join(", ")}.`);
        return;
      }
    }
    setBusy(true);
    if (mode === "signup") {
      const { error } = await supabase.auth.signUp({
        email,
        password,
        options: { data: { full_name: name }, emailRedirectTo: redirectTo },
      });
      setMsg(error ? error.message : "Check your email to confirm your account.");
    } else {
      const { error } = await supabase.auth.signInWithPassword({ email, password });
      if (error) setMsg(error.message);
    }
    setBusy(false);
  };

  return (
    <div className={styles.backdrop} onMouseDown={onClose}>
      <div className={styles.card} onMouseDown={(e) => e.stopPropagation()}>
        <button className={styles.close} onClick={onClose} aria-label="Close">×</button>

        {/* 2026-06-18: wordmark casing aligned with the header + new home
            sidebar ("Humboldt", serif, light tracking) so the brand reads the
            same everywhere. Was spaced-out uppercase "HUMBOLDT". */}
        <div className={styles.wordmark}>Humboldt</div>
        <p className={styles.sub}>Sign in to save your history</p>

        <div className={styles.providers}>
          <button className={styles.oauth} disabled={busy} onClick={() => oauth("google")}>
            <GoogleIcon /> Continue with Google
          </button>
          <button className={styles.oauth} disabled={busy} onClick={() => oauth("github")}>
            <GitHubIcon /> Continue with GitHub
          </button>
        </div>

        <div className={styles.divider}>
          <span className={styles.dividerText}>or</span>
        </div>

        <form onSubmit={submitEmail}>
          {mode === "signup" && (
            <input
              className={styles.field}
              type="text"
              placeholder="Full name"
              value={name}
              onChange={(e) => setName(e.target.value)}
              required
            />
          )}
          <input
            className={styles.field}
            type="email"
            placeholder="Email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            autoComplete="email"
            required
          />
          <input
            className={styles.field}
            type="password"
            placeholder="Password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            autoComplete={mode === "signup" ? "new-password" : "current-password"}
            required
            minLength={mode === "signup" ? PW_MIN : undefined}
          />
          {/* Live password-policy checklist (signup only). Mirrors the Supabase
              Auth policy; turns each rule green as it's met. */}
          {mode === "signup" && password.length > 0 && (
            <ul className={styles.pwHints}>
              <li className={password.length >= PW_MIN ? styles.pwOk : styles.pwBad}>
                {password.length >= PW_MIN ? "✓" : "•"} At least {PW_MIN} characters
              </li>
              <li className={/[A-Za-z]/.test(password) ? styles.pwOk : styles.pwBad}>
                {/[A-Za-z]/.test(password) ? "✓" : "•"} A letter
              </li>
              <li className={/[0-9]/.test(password) ? styles.pwOk : styles.pwBad}>
                {/[0-9]/.test(password) ? "✓" : "•"} A number
              </li>
            </ul>
          )}
          <button className={styles.submit} type="submit" disabled={busy}>
            {busy ? "…" : mode === "signin" ? "Sign in" : "Create account"}
          </button>
        </form>

        {msg && <p className={styles.msg}>{msg}</p>}

        <button
          className={styles.toggle}
          onClick={() => {
            setMode(mode === "signin" ? "signup" : "signin");
            setMsg(null);
          }}
        >
          {mode === "signin"
            ? "No account? Sign up"
            : "Already have an account? Sign in"}
        </button>
      </div>
    </div>
  );
}

function GoogleIcon() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true">
      <path fill="#4285F4" d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92a5.06 5.06 0 0 1-2.2 3.32v2.77h3.57c2.08-1.92 3.27-4.74 3.27-8.1Z"/>
      <path fill="#34A853" d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84A11 11 0 0 0 12 23Z"/>
      <path fill="#FBBC05" d="M5.84 14.1a6.6 6.6 0 0 1 0-4.2V7.06H2.18a11 11 0 0 0 0 9.88l3.66-2.84Z"/>
      <path fill="#EA4335" d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1A11 11 0 0 0 2.18 7.06l3.66 2.84C6.71 7.31 9.14 5.38 12 5.38Z"/>
    </svg>
  );
}

function GitHubIcon() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true">
      <path fill="#f7f3ee" d="M12 1A11 11 0 0 0 8.52 22.45c.55.1.75-.24.75-.53v-1.85c-3.06.67-3.71-1.48-3.71-1.48-.5-1.28-1.22-1.61-1.22-1.61-1-.69.08-.67.08-.67 1.1.08 1.69 1.14 1.69 1.14.98 1.69 2.58 1.2 3.21.92.1-.71.39-1.2.7-1.48-2.44-.28-5.01-1.22-5.01-5.45 0-1.2.43-2.19 1.14-2.96-.11-.28-.5-1.4.11-2.92 0 0 .93-.3 3.05 1.13a10.5 10.5 0 0 1 5.56 0c2.12-1.43 3.05-1.13 3.05-1.13.61 1.52.22 2.64.11 2.92.71.77 1.14 1.76 1.14 2.96 0 4.24-2.58 5.17-5.03 5.44.4.34.75 1.01.75 2.04v3.03c0 .29.2.64.76.53A11 11 0 0 0 12 1Z"/>
    </svg>
  );
}
