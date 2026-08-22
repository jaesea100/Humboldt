import { createClient } from "@supabase/supabase-js";

// Browser Supabase client for auth + per-user history.
// Uses the PUBLIC (publishable/anon) key — safe to ship to the browser.
// Set these in web/.env.local and in the Cloudflare Pages env vars:
//   NEXT_PUBLIC_SUPABASE_URL
//   NEXT_PUBLIC_SUPABASE_ANON_KEY
// These are PUBLIC client values (project URL + publishable/anon key). They ship
// to the browser by design and are safe to expose — row-level security, not
// secrecy, protects the data. The only true secret (the service key) lives on
// the backend and is never sent to the browser.
//
// v1.1 (2026-08-22, repo cleanup): the literal project URL and publishable key
// used to be inlined here as fallbacks. They were safe, but an inlined key
// cannot be rotated without a code change and reads like a leak to anyone
// skimming the repo. Both now come from the environment only. Set them in
// web/.env.local for local dev and in the hosting provider's env vars for
// production (see web/.env.local.example).
const url = process.env.NEXT_PUBLIC_SUPABASE_URL ?? "";
const key = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY ?? "";
const configured = Boolean(url && key);

if (!configured) {
  // Warn rather than throw, so an unconfigured build still renders. createClient
  // itself throws on an empty URL, hence the inert placeholders below: the client
  // constructs, every call against it fails, and nothing real is reachable.
  console.warn(
    "[supabase] NEXT_PUBLIC_SUPABASE_URL / NEXT_PUBLIC_SUPABASE_ANON_KEY are not set — sign-in and search history are disabled."
  );
}

export const supabase = createClient(
  configured ? url : "https://unconfigured.invalid",
  configured ? key : "unconfigured",
  {
    auth: {
      persistSession: true,
      autoRefreshToken: true,
      detectSessionInUrl: true, // completes the OAuth redirect back to /app
      flowType: "pkce",
    },
  }
);
