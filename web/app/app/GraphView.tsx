"use client";

// ---------------------------------------------------------------------------
// GraphView — an Obsidian-style force-directed map of the current result set.
// (2026-06-16)
//
// Canvas-rendered for smoothness. The simulation lives in refs (not React
// state) so it never triggers re-renders; only the surrounding chrome (legend,
// zoom controls) is React. The sim is alpha-cooled: it settles and then STOPS
// the animation frame loop entirely, reheating only on interaction — so an idle
// graph costs nothing. prefers-reduced-motion settles synchronously and renders
// a static layout.
//
// Nodes  : the query (slate, center) + one per paper (domain color, size by
//          match strength). Links: every paper→query (loose) and each paper→its
//          mechanism-family representative (tight) → papers cluster by shared
//          mechanism, the Obsidian "tag cluster" look. Domain color + mechanism
//          clustering are the two pieces of visual language PRODUCT.md calls for.
// ---------------------------------------------------------------------------

import React, { useRef, useEffect, useCallback, useState } from "react";
import type { Result } from "@/lib/api";
import { domainColor, domainLabel } from "@/lib/domains";
import { strengthOf } from "@/lib/mechanisms";
import styles from "./GraphView.module.css";

interface GNode {
  id: string;
  kind: "query" | "paper";
  label: string;
  r: number;
  color: string;
  x: number; y: number;
  vx: number; vy: number;
  fx: number | null; fy: number | null; // pinned target while dragging
  result?: Result;
}
interface GLink { a: string; b: string; strong: boolean; }

const SLATE = "#2A3F6F";

// Force tuning (calibrated for the <= 51 nodes a query returns).
const REPULSION   = 2600;   // node-node Coulomb repulsion
const SPRING      = 0.045;  // link stiffness
const REST_QUERY  = 165;    // rest length, paper↔query
const REST_FAMILY = 78;     // rest length, paper↔family-representative
const CENTER_PULL = 0.018;  // gentle pull toward world origin
const VELOCITY_DECAY = 0.6;
const ALPHA_DECAY = 0.985;
const ALPHA_MIN   = 0.012;

interface GraphViewProps {
  query: string;
  results: Result[];
  activeId: number | null;
  onSelect: (r: Result) => void;
}

export default function GraphView({ query, results, activeId, onSelect }: GraphViewProps) {
  const wrapRef   = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const nodesRef = useRef<GNode[]>([]);
  const linksRef = useRef<GLink[]>([]);
  const sizeRef  = useRef({ w: 0, h: 0, dpr: 1 });
  const tfRef    = useRef({ x: 0, y: 0, k: 1 });        // screen = world*k + (x,y)
  const alphaRef = useRef(1);
  const rafRef   = useRef<number | null>(null);
  const hoverRef = useRef<string | null>(null);
  const activeRef = useRef<number | null>(activeId);
  const didFitRef = useRef(false);

  // Pointer interaction state.
  const dragRef = useRef<{ id: string; moved: boolean } | null>(null);
  const panRef  = useRef<{ x: number; y: number; tx: number; ty: number } | null>(null);
  const downRef = useRef<{ x: number; y: number } | null>(null);

  const [legend, setLegend] = useState<{ domain: string; color: string }[]>([]);
  const reduceMotion = useRef(false);

  useEffect(() => { activeRef.current = activeId; render(); }, [activeId]); // eslint-disable-line

  // ── helpers ──────────────────────────────────────────────────────────────
  const worldFromScreen = (sx: number, sy: number): [number, number] => {
    const { x, y, k } = tfRef.current;
    return [(sx - x) / k, (sy - y) / k];
  };

  const nodeAt = (sx: number, sy: number): GNode | null => {
    const [wx, wy] = worldFromScreen(sx, sy);
    const nodes = nodesRef.current;
    // iterate top-most last drawn first
    for (let i = nodes.length - 1; i >= 0; i--) {
      const n = nodes[i];
      const dx = wx - n.x, dy = wy - n.y;
      const hit = n.r + 4;
      if (dx * dx + dy * dy <= hit * hit) return n;
    }
    return null;
  };

  // ── build graph from results (preserve positions across rebuilds) ─────────
  const build = useCallback(() => {
    const prev = new Map(nodesRef.current.map(n => [n.id, n]));
    const nodes: GNode[] = [];
    const links: GLink[] = [];

    const q: GNode = prev.get("q")
      ? { ...prev.get("q")!, label: query }
      : { id: "q", kind: "query", label: query, r: 13, color: SLATE, x: 0, y: 0, vx: 0, vy: 0, fx: null, fy: null };
    q.r = 13;
    nodes.push(q);

    // Family representative = first paper carrying that primary mechanism.
    const repByFamily = new Map<string, string>();
    const n = results.length;
    results.forEach((r, i) => {
      const id = `p-${r.id}`;
      const s = strengthOf(r.score);
      const radius = 5 + s.filled * 1.9;
      let node = prev.get(id);
      if (node) {
        node = { ...node, label: r.title, r: radius, color: domainColor(r.field), result: r };
      } else {
        const a = (i / Math.max(1, n)) * 2 * Math.PI - Math.PI / 2;
        const rad = 120 + (i % 5) * 18;
        node = {
          id, kind: "paper", label: r.title, r: radius, color: domainColor(r.field),
          x: Math.cos(a) * rad, y: Math.sin(a) * rad, vx: 0, vy: 0, fx: null, fy: null, result: r,
        };
      }
      nodes.push(node);
      links.push({ a: "q", b: id, strong: false });

      const fam = r.mechanism[0] || "";
      if (fam) {
        if (!repByFamily.has(fam)) repByFamily.set(fam, id);
        else links.push({ a: repByFamily.get(fam)!, b: id, strong: true });
      }
    });

    nodesRef.current = nodes;
    linksRef.current = links;
    alphaRef.current = 1;
    didFitRef.current = false;

    // legend: distinct domains present.
    const seen = new Map<string, string>();
    results.forEach(r => { if (r.field && !seen.has(r.field)) seen.set(r.field, domainColor(r.field)); });
    setLegend(Array.from(seen.entries()).map(([domain, color]) => ({ domain, color })));

    if (reduceMotion.current) {
      for (let i = 0; i < 320; i++) { alphaRef.current = 1; step(); }
      fit();
      render();
    } else {
      ensureRunning();
    }
  }, [results, query]);

  // ── one simulation tick ───────────────────────────────────────────────────
  const step = () => {
    const nodes = nodesRef.current;
    const links = linksRef.current;
    const a = alphaRef.current;
    const N = nodes.length;

    // repulsion + soft collision (O(n^2), n<=51)
    for (let i = 0; i < N; i++) {
      const ni = nodes[i];
      for (let j = i + 1; j < N; j++) {
        const nj = nodes[j];
        let dx = ni.x - nj.x, dy = ni.y - nj.y;
        let d2 = dx * dx + dy * dy;
        if (d2 < 0.01) { dx = (Math.random() - 0.5) * 0.5; dy = (Math.random() - 0.5) * 0.5; d2 = dx * dx + dy * dy + 0.01; }
        const d = Math.sqrt(d2);
        const f = (REPULSION * a) / d2;
        const fx = (dx / d) * f, fy = (dy / d) * f;
        ni.vx += fx; ni.vy += fy;
        nj.vx -= fx; nj.vy -= fy;
        // collision: hard-ish separation when circles overlap
        const minD = ni.r + nj.r + 6;
        if (d < minD) {
          const push = ((minD - d) / d) * 0.5;
          ni.x += dx * push; ni.y += dy * push;
          nj.x -= dx * push; nj.y -= dy * push;
        }
      }
    }

    // links (springs)
    const byId = new Map(nodes.map(nn => [nn.id, nn]));
    for (const l of links) {
      const a1 = byId.get(l.a), b1 = byId.get(l.b);
      if (!a1 || !b1) continue;
      const dx = b1.x - a1.x, dy = b1.y - a1.y;
      const d = Math.sqrt(dx * dx + dy * dy) || 0.01;
      const rest = l.strong ? REST_FAMILY : REST_QUERY;
      const k = (l.strong ? SPRING * 1.6 : SPRING) * a;
      const disp = (d - rest) / d * k;
      const fx = dx * disp, fy = dy * disp;
      a1.vx += fx; a1.vy += fy;
      b1.vx -= fx; b1.vy -= fy;
    }

    // centering + integrate
    for (const nd of nodes) {
      if (nd.fx != null) { nd.x = nd.fx; nd.y = nd.fy as number; nd.vx = 0; nd.vy = 0; continue; }
      nd.vx += (-nd.x) * CENTER_PULL * a;
      nd.vy += (-nd.y) * CENTER_PULL * a;
      nd.x += nd.vx; nd.y += nd.vy;
      nd.vx *= VELOCITY_DECAY; nd.vy *= VELOCITY_DECAY;
    }

    alphaRef.current = a * ALPHA_DECAY;
  };

  // ── fit graph to viewport ─────────────────────────────────────────────────
  const fit = () => {
    const nodes = nodesRef.current;
    const { w, h } = sizeRef.current;
    if (!nodes.length || !w || !h) return;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const n of nodes) {
      minX = Math.min(minX, n.x - n.r); maxX = Math.max(maxX, n.x + n.r);
      minY = Math.min(minY, n.y - n.r); maxY = Math.max(maxY, n.y + n.r);
    }
    const pad = 70;
    const gw = Math.max(1, maxX - minX), gh = Math.max(1, maxY - minY);
    const k = Math.min(2.2, Math.max(0.25, Math.min((w - pad * 2) / gw, (h - pad * 2) / gh)));
    const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
    tfRef.current = { k, x: w / 2 - cx * k, y: h / 2 - cy * k };
  };

  // ── render ────────────────────────────────────────────────────────────────
  const render = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const { w, h, dpr } = sizeRef.current;
    const { x, y, k } = tfRef.current;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const nodes = nodesRef.current;
    const links = linksRef.current;
    const byId = new Map(nodes.map(n => [n.id, n]));
    const hover = hoverRef.current;
    const active = activeRef.current != null ? `p-${activeRef.current}` : null;
    const focus = hover || active;

    // neighbor set of the focused node (for highlight)
    const neighbors = new Set<string>();
    if (focus) {
      neighbors.add(focus);
      for (const l of links) {
        if (l.a === focus) neighbors.add(l.b);
        if (l.b === focus) neighbors.add(l.a);
      }
    }

    const sx = (wx: number) => wx * k + x;
    const sy = (wy: number) => wy * k + y;

    // edges
    ctx.lineWidth = 1;
    for (const l of links) {
      const a = byId.get(l.a), b = byId.get(l.b);
      if (!a || !b) continue;
      const lit = focus ? (neighbors.has(l.a) && neighbors.has(l.b)) : true;
      ctx.strokeStyle = lit
        ? (l.strong ? "rgba(42,63,111,0.34)" : "rgba(0,0,0,0.14)")
        : "rgba(0,0,0,0.045)";
      ctx.beginPath();
      ctx.moveTo(sx(a.x), sy(a.y));
      ctx.lineTo(sx(b.x), sy(b.y));
      ctx.stroke();
    }

    // nodes
    const showAllLabels = k > 1.35;
    for (const n of nodes) {
      const lit = !focus || neighbors.has(n.id);
      const px = sx(n.x), py = sy(n.y), pr = n.r * Math.max(0.7, Math.min(k, 1.6));
      ctx.globalAlpha = lit ? 1 : 0.28;

      if (n.kind === "query") {
        ctx.beginPath(); ctx.arc(px, py, pr, 0, Math.PI * 2);
        ctx.fillStyle = SLATE; ctx.fill();
        ctx.lineWidth = 2; ctx.strokeStyle = "rgba(255,255,255,0.85)"; ctx.stroke();
      } else {
        const isActive = n.id === active;
        ctx.beginPath(); ctx.arc(px, py, pr, 0, Math.PI * 2);
        ctx.fillStyle = n.color; ctx.fill();
        ctx.lineWidth = isActive ? 2.5 : 1;
        ctx.strokeStyle = isActive ? SLATE : "rgba(255,255,255,0.9)";
        ctx.stroke();
      }

      // labels: query always; others on hover-neighborhood or when zoomed in
      const labelThis = n.kind === "query" || n.id === hover || (focus ? neighbors.has(n.id) : showAllLabels);
      if (labelThis && lit) {
        const t = n.label.length > 46 ? n.label.slice(0, 46) + "…" : n.label;
        ctx.font = n.kind === "query"
          ? "600 12px Inter, system-ui, sans-serif"
          : "500 11px Inter, system-ui, sans-serif";
        ctx.textAlign = "center"; ctx.textBaseline = "top";
        const ty = py + pr + 3;
        ctx.globalAlpha = lit ? 0.92 : 0.28;
        ctx.fillStyle = "rgba(255,255,255,0.92)";
        const tw = ctx.measureText(t).width;
        ctx.fillRect(px - tw / 2 - 3, ty - 1, tw + 6, 15);
        ctx.fillStyle = n.kind === "query" ? SLATE : "rgba(0,0,0,0.72)";
        ctx.fillText(t, px, ty);
      }
      ctx.globalAlpha = 1;
    }
    ctx.restore();
  };

  // ── RAF loop ──────────────────────────────────────────────────────────────
  const tick = () => {
    const interacting = dragRef.current != null || panRef.current != null;
    if (alphaRef.current > ALPHA_MIN || interacting) {
      if (alphaRef.current > ALPHA_MIN) step();
      if (!didFitRef.current && alphaRef.current <= 0.22) { fit(); didFitRef.current = true; }
      render();
      rafRef.current = requestAnimationFrame(tick);
    } else {
      render();
      rafRef.current = null; // settle: stop the loop entirely (idle = 0 CPU)
    }
  };
  const ensureRunning = () => {
    if (rafRef.current == null && !reduceMotion.current) rafRef.current = requestAnimationFrame(tick);
  };
  const reheat = (a = 0.5) => { alphaRef.current = Math.max(alphaRef.current, a); ensureRunning(); };

  // ── sizing ────────────────────────────────────────────────────────────────
  useEffect(() => {
    reduceMotion.current = typeof window !== "undefined"
      && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    const wrap = wrapRef.current, canvas = canvasRef.current;
    if (!wrap || !canvas) return;
    const ro = new ResizeObserver(() => {
      const r = wrap.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      sizeRef.current = { w: r.width, h: r.height, dpr };
      canvas.width = Math.round(r.width * dpr);
      canvas.height = Math.round(r.height * dpr);
      canvas.style.width = `${r.width}px`;
      canvas.style.height = `${r.height}px`;
      if (!didFitRef.current) fit();
      render();
    });
    ro.observe(wrap);
    return () => { ro.disconnect(); if (rafRef.current) cancelAnimationFrame(rafRef.current); };
  }, []); // eslint-disable-line

  // rebuild when data changes
  useEffect(() => { build(); }, [build]);

  // ── pointer handlers ──────────────────────────────────────────────────────
  const localXY = (e: React.PointerEvent | React.MouseEvent): [number, number] => {
    const r = canvasRef.current!.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  };

  const onPointerDown = (e: React.PointerEvent) => {
    (e.currentTarget as Element).setPointerCapture(e.pointerId);
    const [lx, ly] = localXY(e);
    downRef.current = { x: lx, y: ly };
    const hit = nodeAt(lx, ly);
    if (hit && hit.kind === "paper") {
      dragRef.current = { id: hit.id, moved: false };
      const [wx, wy] = worldFromScreen(lx, ly);
      hit.fx = wx; hit.fy = wy;
      reheat(0.4);
    } else {
      panRef.current = { x: lx, y: ly, tx: tfRef.current.x, ty: tfRef.current.y };
      ensureRunning();
    }
  };

  const onPointerMove = (e: React.PointerEvent) => {
    const [lx, ly] = localXY(e);
    if (dragRef.current) {
      const n = nodesRef.current.find(nn => nn.id === dragRef.current!.id);
      if (n) { const [wx, wy] = worldFromScreen(lx, ly); n.fx = wx; n.fy = wy; dragRef.current.moved = true; reheat(0.3); }
      return;
    }
    if (panRef.current) {
      tfRef.current.x = panRef.current.tx + (lx - panRef.current.x);
      tfRef.current.y = panRef.current.ty + (ly - panRef.current.y);
      render();
      return;
    }
    // hover
    const hit = nodeAt(lx, ly);
    const id = hit ? hit.id : null;
    if (id !== hoverRef.current) {
      hoverRef.current = id;
      if (canvasRef.current) canvasRef.current.style.cursor = hit ? "pointer" : "grab";
      if (rafRef.current == null) render();
    }
  };

  const onPointerUp = (e: React.PointerEvent) => {
    const [lx, ly] = localXY(e);
    const down = downRef.current;
    const moved = down ? Math.hypot(lx - down.x, ly - down.y) > 4 : false;
    if (dragRef.current) {
      const n = nodesRef.current.find(nn => nn.id === dragRef.current!.id);
      const wasClick = !dragRef.current.moved && !moved;
      if (n) { n.fx = null; n.fy = null; if (wasClick && n.result) onSelect(n.result); }
    }
    dragRef.current = null;
    panRef.current = null;
    downRef.current = null;
  };

  const onWheel = (e: React.WheelEvent) => {
    const [lx, ly] = localXY(e);
    const { k } = tfRef.current;
    const factor = e.deltaY > 0 ? 0.9 : 1.11;
    const nk = Math.min(2.6, Math.max(0.2, k * factor));
    const [wx, wy] = worldFromScreen(lx, ly);
    tfRef.current.k = nk;
    tfRef.current.x = lx - wx * nk;
    tfRef.current.y = ly - wy * nk;
    render();
  };

  const zoomBy = (factor: number) => {
    const { w, h } = sizeRef.current;
    const { k } = tfRef.current;
    const nk = Math.min(2.6, Math.max(0.2, k * factor));
    const [wx, wy] = worldFromScreen(w / 2, h / 2);
    tfRef.current.k = nk;
    tfRef.current.x = w / 2 - wx * nk;
    tfRef.current.y = h / 2 - wy * nk;
    render();
  };

  const doFit = () => { fit(); render(); };

  if (!results.length) {
    return (
      <div className={styles.empty}>
        <p className={styles.emptyText}>No results to map yet.</p>
        <p className={styles.emptySub}>Run a search to see how the papers connect.</p>
      </div>
    );
  }

  return (
    <div className={styles.wrap} ref={wrapRef}>
      <canvas
        ref={canvasRef}
        className={styles.canvas}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onWheel={onWheel}
        onDoubleClick={doFit}
      />

      {/* zoom + fit controls */}
      <div className={styles.controls}>
        <button className={styles.ctrlBtn} onClick={() => zoomBy(1.25)} title="Zoom in" aria-label="Zoom in">+</button>
        <button className={styles.ctrlBtn} onClick={() => zoomBy(0.8)} title="Zoom out" aria-label="Zoom out">−</button>
        <button className={styles.ctrlBtn} onClick={doFit} title="Fit to view" aria-label="Fit to view">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <polyline points="15 3 21 3 21 9" /><polyline points="9 21 3 21 3 15" />
            <line x1="21" y1="3" x2="14" y2="10" /><line x1="3" y1="21" x2="10" y2="14" />
          </svg>
        </button>
      </div>

      {/* domain legend */}
      {legend.length > 0 && (
        <div className={styles.legend}>
          <div className={styles.legendTitle}>Fields</div>
          {legend.map(l => (
            <div key={l.domain} className={styles.legendRow}>
              <span className={styles.legendDot} style={{ background: l.color }} />
              <span className={styles.legendLabel}>{domainLabel(l.domain)}</span>
            </div>
          ))}
        </div>
      )}

      <div className={styles.hint}>Drag to pan · scroll to zoom · click a node to open</div>
    </div>
  );
}
