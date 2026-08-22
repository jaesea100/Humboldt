"use client";

// ---------------------------------------------------------------------------
// Self-serve result feedback (2026-06-16).
//
// The rubric in PRODUCT/§6 only scales past a researcher sitting in every
// session if the user can flag a bad match THEMSELVES, in the product. This
// module captures that: a low-friction "wrong mechanism" / "not useful" /
// "good match" flag per result.
//
// Persistence: best-effort insert into the Supabase `result_feedback` table
// (see migrations/004_result_feedback.sql), ALWAYS mirrored to localStorage so
//   (a) a signed-out user (or an RLS/network failure) never loses their flag, and
//   (b) the UI can show the flag's state immediately on re-open.
// Nothing here throws — feedback must never break a search session.
// ---------------------------------------------------------------------------

import { supabase } from "./supabase";

export type FeedbackKind = "wrong_mechanism" | "not_useful" | "good";

const LS_KEY = "humboldt_result_feedback";

// localStorage shape: { [resultId]: { kind, query, family, ts } }
interface LocalFeedbackEntry {
  kind: FeedbackKind;
  query: string;
  family: string | null;
  ts: number;
}
type LocalFeedbackMap = Record<string, LocalFeedbackEntry>;

function readLocal(): LocalFeedbackMap {
  try {
    const raw = localStorage.getItem(LS_KEY);
    return raw ? (JSON.parse(raw) as LocalFeedbackMap) : {};
  } catch {
    return {};
  }
}

function writeLocal(map: LocalFeedbackMap): void {
  try {
    localStorage.setItem(LS_KEY, JSON.stringify(map));
  } catch {
    /* quota / disabled storage — ignore, the Supabase insert may still land */
  }
}

// The user's currently-recorded flag for a result, or null. Keyed by result id
// scoped to the query so the same paper can be judged differently per query.
export function getFeedback(resultId: number, query: string): FeedbackKind | null {
  const map = readLocal();
  return map[localKey(resultId, query)]?.kind ?? null;
}

function localKey(resultId: number, query: string): string {
  return `${query.trim().toLowerCase()}::${resultId}`;
}

// Record (or toggle off) a flag. Returns the new state for this result so the
// caller can update the UI without a re-read. Passing the same kind again
// clears it (a misclick is one tap to undo).
export async function submitFeedback(args: {
  resultId: number;
  query: string;
  family: string | null;
  kind: FeedbackKind;
  forced: boolean;
}): Promise<FeedbackKind | null> {
  const { resultId, query, family, kind, forced } = args;
  const map = readLocal();
  const key = localKey(resultId, query);
  const existing = map[key]?.kind ?? null;
  const next: FeedbackKind | null = existing === kind ? null : kind;

  // Update local mirror first (synchronous, can't fail the user).
  if (next) map[key] = { kind: next, query, family, ts: Date.now() };
  else delete map[key];
  writeLocal(map);

  // Best-effort durable write. Only record positive flags (not the toggle-off);
  // a clear is reflected locally and left for a later dedupe if needed.
  if (next) {
    try {
      const { data: auth } = await supabase.auth.getUser();
      await supabase.from("result_feedback").insert({
        user_id: auth?.user?.id ?? null,
        paper_id: resultId,
        query: query.trim(),
        family,
        forced,
        kind: next,
      });
    } catch {
      /* offline / no table / RLS — the localStorage mirror is the fallback */
    }
  }

  return next;
}
