"use client";

import { supabase } from "./supabase";

export interface HistoryEntry {
  id: string;
  query: string;
  timestamp: number;
}

// Load the signed-in user's recent searches. RLS scopes this to their own rows,
// so no user_id filter is needed here.
export async function loadHistory(): Promise<HistoryEntry[]> {
  const { data, error } = await supabase
    .from("search_history")
    .select("id, query, created_at")
    .order("created_at", { ascending: false })
    .limit(20);

  if (error || !data) return [];
  return data.map((r) => ({
    id: r.id as string,
    query: r.query as string,
    timestamp: new Date(r.created_at as string).getTime(),
  }));
}

// Record a search. De-dupes by removing any prior identical query first so the
// most recent instance bubbles to the top.
export async function addHistory(userId: string, query: string): Promise<void> {
  const q = query.trim();
  if (!q) return;
  await supabase.from("search_history").delete().eq("user_id", userId).eq("query", q);
  await supabase.from("search_history").insert({ user_id: userId, query: q });
}
