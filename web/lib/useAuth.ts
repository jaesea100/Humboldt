"use client";

import { useEffect, useState } from "react";
import type { Session, User } from "@supabase/supabase-js";
import { supabase } from "./supabase";
import { DEV_BYPASS, mockSession } from "./devMock";

// Tracks the current auth session in the browser. `loading` is true until the
// initial session check resolves, so the page can avoid flashing the login gate.
export function useAuth() {
  // LOCAL-ONLY dev bypass (see lib/devMock.ts): start signed-in with a mock
  // session so the auth-gated UI can be verified without a real login. Provably
  // stripped from production builds (NODE_ENV guard); flag lives only in the
  // git-ignored .env.local.
  const [session, setSession] = useState<Session | null>(DEV_BYPASS ? mockSession : null);
  const [loading, setLoading] = useState(!DEV_BYPASS);

  useEffect(() => {
    if (DEV_BYPASS) {
      console.warn("[dev] AUTH BYPASS ACTIVE — using a mock session (local only).");
      return;
    }
    supabase.auth.getSession().then(({ data }) => {
      setSession(data.session);
      setLoading(false);
    });
    const { data: sub } = supabase.auth.onAuthStateChange((_event, s) => {
      setSession(s);
    });
    return () => sub.subscription.unsubscribe();
  }, []);

  const user: User | null = session?.user ?? null;
  return { session, user, loading };
}

// Best-effort first name for the greeting. OAuth (Google/GitHub) populates
// user_metadata.full_name / name; email signups carry the name we collect at
// signup. Falls back to "" so the UI can show a plain "Welcome".
export function firstNameOf(user: User | null): string {
  if (!user) return "";
  const meta = (user.user_metadata ?? {}) as Record<string, unknown>;
  const full = (meta.full_name || meta.name || "").toString().trim();
  return full ? full.split(/\s+/)[0] : "";
}
