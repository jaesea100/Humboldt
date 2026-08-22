"use client";

import React, {
  useState, useRef, useCallback, useLayoutEffect, useEffect,
} from "react";
import styles from "./MindmapCanvas.module.css";

// ── Constants ────────────────────────────────────────────────────────────────
const W = 4000, H = 4000, CX = W / 2, CY = H / 2;
const GRID = 72;

// ── Helpers ──────────────────────────────────────────────────────────────────
const STOP = new Set(["the","a","an","in","of","and","or","to","for","with","by",
  "that","this","is","are","was","were","from","as","it","its","on","not"]);

function related(a: string, b: string) {
  const w = (s: string) =>
    new Set(s.toLowerCase().split(/\W+/).filter(t => t.length > 3 && !STOP.has(t)));
  const wa = w(a);
  return Array.from(w(b)).some(t => wa.has(t));
}

function pts2path(pts: [number, number][]) {
  if (pts.length < 2) return "";
  return "M" + pts[0].join(",") + pts.slice(1).map(p => "L" + p.join(",")).join("");
}

// ── Types ────────────────────────────────────────────────────────────────────
type Tool = "select" | "pan" | "draw" | "note";

interface CNode {
  id: string;
  type: "query" | "paper" | "note";
  label: string;
  x: number;
  y: number;
}

interface Stroke {
  id: string;
  pts: [number, number][];
  color: string;
}

interface Edge {
  a: string;
  b: string;
  related: boolean;
}

// ── Icons ────────────────────────────────────────────────────────────────────
const IcoSelect = () => (
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
    <path d="M4 3l16 9-8 2-3 8-5-19z" strokeLinejoin="round"/>
  </svg>
);
const IcoPan = () => (
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
    <path d="M18 11V8a2 2 0 0 0-4 0v1M14 9V6a2 2 0 0 0-4 0v3M10 9V5a2 2 0 0 0-4 0v8l-2-3a2 2 0 0 0-3 3l3 6h9l2-4 1-6a2 2 0 0 0-2-2z"/>
  </svg>
);
const IcoDraw = () => (
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
    <path d="M17 3a2.85 2.83 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z"/>
  </svg>
);
const IcoNote = () => (
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
    <rect x="3" y="3" width="18" height="18" rx="2"/>
    <line x1="7" y1="8" x2="17" y2="8"/>
    <line x1="7" y1="12" x2="17" y2="12"/>
    <line x1="7" y1="16" x2="12" y2="16"/>
  </svg>
);
const IcoExpand = () => (
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
    <polyline points="15 3 21 3 21 9"/><polyline points="9 21 3 21 3 15"/>
    <line x1="21" y1="3" x2="14" y2="10"/><line x1="3" y1="21" x2="10" y2="14"/>
  </svg>
);
const IcoShrink = () => (
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
    <polyline points="4 14 10 14 10 20"/><polyline points="20 10 14 10 14 4"/>
    <line x1="10" y1="14" x2="3" y2="21"/><line x1="21" y1="3" x2="14" y2="10"/>
  </svg>
);
const IcoHome = () => (
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
    <path d="M3 12L12 3l9 9"/><path d="M9 21V12h6v9"/>
  </svg>
);
const IcoTrash = () => (
  <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
    <polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14H6L5 6"/>
    <path d="M10 11v6M14 11v6M9 6V4h6v2"/>
  </svg>
);
const IcoX = () => (
  <svg width="9" height="9" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.8">
    <line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>
  </svg>
);
const IcoDrop = () => (
  <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6">
    <path d="M12 2L2 7l10 5 10-5-10-5z"/>
    <path d="M2 17l10 5 10-5"/>
    <path d="M2 12l10 5 10-5"/>
  </svg>
);
const IcoFloat = () => (
  <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
    <rect x="3" y="7" width="18" height="14" rx="2"/>
    <line x1="3" y1="11" x2="21" y2="11"/>
    <line x1="8" y1="7" x2="8" y2="3"/><line x1="16" y1="7" x2="16" y2="3"/>
  </svg>
);
const IcoDock = () => (
  <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
    <path d="M8 3H5a2 2 0 0 0-2 2v3m18 0V5a2 2 0 0 0-2-2h-3m0 18h3a2 2 0 0 0 2-2v-3M3 16v3a2 2 0 0 0 2 2h3"/>
  </svg>
);

// ── Component ────────────────────────────────────────────────────────────────

export interface NodeDetail {
  field: string;
  year: number;
  score: number;
  crossDomain: boolean;
  mechanism: string[];
  whyMatched: string;
}

export interface MindmapCanvasProps {
  query: string;
  nodeLabels: string[];
  onAddNode: (label: string) => void;
  onRemoveNode: (label: string) => void;
  isExternalDragging?: boolean;
  nodeDetails?: Record<string, NodeDetail>;
}

export default function MindmapCanvas({
  query, nodeLabels, onAddNode, onRemoveNode,
  isExternalDragging = false, nodeDetails = {},
}: MindmapCanvasProps) {
  const vpRef  = useRef<HTMLDivElement>(null);
  const [pan,  setPan]  = useState({ x: 0, y: 0 });
  const [zoom, setZoom] = useState(0.52);
  const [tool, setTool] = useState<Tool>("select");
  const [fs,   setFs]   = useState(false);
  const [dropHover, setDropHover] = useState(false);

  const [nodes,   setNodes]   = useState<CNode[]>([]);
  const [strokes, setStrokes] = useState<Stroke[]>([]);
  const [live,    setLive]    = useState<[number,number][] | null>(null);

  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [floating,  setFloating]  = useState(false);
  const [floatPos,  setFloatPos]  = useState({ x: 0, y: 0 });
  const headerDrag = useRef<{ mx: number; my: number; fx: number; fy: number } | null>(null);

  const panning    = useRef(false);
  const panOrigin  = useRef({ mx: 0, my: 0, px: 0, py: 0 });
  const dragging   = useRef<{ id: string; ox: number; oy: number } | null>(null);
  const nodeMoved  = useRef(false);
  const pendingPos = useRef<Map<string, { x: number; y: number }>>(new Map());

  // Centre the view on mount
  useLayoutEffect(() => {
    const vp = vpRef.current;
    if (!vp) return;
    const { width, height } = vp.getBoundingClientRect();
    setPan({ x: width / 2 - CX * zoom, y: height / 2 - CY * zoom });
  }, []); // eslint-disable-line

  // Window-level pointer listeners drive the floating panel drag
  useEffect(() => {
    if (!floating) return;
    const onMove = (e: PointerEvent) => {
      if (!headerDrag.current) return;
      setFloatPos({
        x: headerDrag.current.fx + e.clientX - headerDrag.current.mx,
        y: headerDrag.current.fy + e.clientY - headerDrag.current.my,
      });
    };
    const onUp = () => { headerDrag.current = null; };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup",   onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup",   onUp);
    };
  }, [floating]);

  // Sync external labels → canvas nodes
  useEffect(() => {
    setNodes(prev => {
      const byLabel = new Map(prev.map(n => [n.label, n]));
      const queryNode: CNode = byLabel.get(query) ?? {
        id: "q", type: "query", label: query, x: CX, y: CY,
      };
      const r = Math.max(200, Math.min(340, 80 + nodeLabels.length * 45));
      const paperNodes: CNode[] = nodeLabels.map((label, i) => {
        if (byLabel.has(label)) return byLabel.get(label)!;
        const pending = pendingPos.current.get(label);
        if (pending) { pendingPos.current.delete(label); return { id: `p-${label}`, type: "paper", label, ...pending }; }
        const angle = (i / nodeLabels.length) * 2 * Math.PI - Math.PI / 2;
        return { id: `p-${label}`, type: "paper", label, x: CX + r * Math.cos(angle), y: CY + r * Math.sin(angle) };
      });
      const noteNodes = prev.filter(n => n.type === "note");
      return [queryNode, ...paperNodes, ...noteNodes];
    });
  }, [query, nodeLabels]);

  // Build edges
  const paperNodes = nodes.filter(n => n.type === "paper");
  const qNode      = nodes.find(n => n.type === "query");
  const edges: Edge[] = [];
  if (qNode) {
    for (const p of paperNodes) edges.push({ a: qNode.id, b: p.id, related: false });
    for (let i = 0; i < paperNodes.length; i++)
      for (let j = i + 1; j < paperNodes.length; j++)
        if (related(paperNodes[i].label, paperNodes[j].label))
          edges.push({ a: paperNodes[i].id, b: paperNodes[j].id, related: true });
  }

  const getNode = (id: string) => nodes.find(n => n.id === id);

  // Canvas → viewport coordinate helpers
  const toCanvas = useCallback((cx: number, cy: number): [number,number] => {
    const r = vpRef.current!.getBoundingClientRect();
    return [(cx - r.left - pan.x) / zoom, (cy - r.top - pan.y) / zoom];
  }, [pan, zoom]);

  const resetView = () => {
    const vp = vpRef.current;
    if (!vp) return;
    const { width, height } = vp.getBoundingClientRect();
    setZoom(0.52);
    setPan({ x: width / 2 - CX * 0.52, y: height / 2 - CY * 0.52 });
  };

  // ── Wheel zoom ────────────────────────────────────────────────────────────
  const onWheel = useCallback((e: React.WheelEvent) => {
    e.preventDefault();
    const factor = e.deltaY > 0 ? 0.92 : 1.09;
    const newZoom = Math.min(3, Math.max(0.15, zoom * factor));
    // Zoom toward cursor
    const r = vpRef.current!.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    setPan(p => ({
      x: mx - (mx - p.x) * (newZoom / zoom),
      y: my - (my - p.y) * (newZoom / zoom),
    }));
    setZoom(newZoom);
  }, [zoom]);

  // ── Background pointer events ─────────────────────────────────────────────
  const onBgDown = (e: React.PointerEvent) => {
    if (e.button !== 0) return;
    if (tool === "note") {
      const [cx, cy] = toCanvas(e.clientX, e.clientY);
      setNodes(prev => [...prev, { id: `note-${Date.now()}`, type: "note", label: "", x: cx, y: cy }]);
      setTool("select");
      return;
    }
    if (tool === "draw") {
      setLive([toCanvas(e.clientX, e.clientY)]);
      (e.currentTarget as Element).setPointerCapture(e.pointerId);
      return;
    }
    panning.current = true;
    panOrigin.current = { mx: e.clientX, my: e.clientY, px: pan.x, py: pan.y };
    (e.currentTarget as Element).setPointerCapture(e.pointerId);
  };

  const onBgMove = (e: React.PointerEvent) => {
    if (panning.current)
      setPan({ x: panOrigin.current.px + e.clientX - panOrigin.current.mx,
               y: panOrigin.current.py + e.clientY - panOrigin.current.my });
    if (tool === "draw" && live)
      setLive(prev => prev ? [...prev, toCanvas(e.clientX, e.clientY)] : null);
    if (dragging.current) {
      nodeMoved.current = true;
      const [cx, cy] = toCanvas(e.clientX, e.clientY);
      setNodes(prev => prev.map(n =>
        n.id === dragging.current!.id
          ? { ...n, x: cx - dragging.current!.ox, y: cy - dragging.current!.oy }
          : n,
      ));
    }
  };

  const onBgUp = () => {
    panning.current = false;
    if (tool === "draw" && live && live.length > 2)
      setStrokes(prev => [...prev, { id: `s-${Date.now()}`, pts: live as [number,number][], color: "#2C2C2C" }]);
    setLive(null);
    if (dragging.current && !nodeMoved.current) {
      const n = nodes.find(x => x.id === dragging.current!.id);
      if (n?.type === "paper")
        setSelectedNodeId(prev => prev === n.id ? null : n.id);
    }
    nodeMoved.current = false;
    dragging.current = null;
  };

  // ── Node drag ─────────────────────────────────────────────────────────────
  const onNodeDown = (e: React.PointerEvent, id: string) => {
    if (tool !== "select") return;
    e.stopPropagation();
    const n = nodes.find(x => x.id === id);
    if (!n) return;
    const [cx, cy] = toCanvas(e.clientX, e.clientY);
    dragging.current = { id, ox: cx - n.x, oy: cy - n.y };
    (e.currentTarget as Element).setPointerCapture(e.pointerId);
  };

  // ── External drop ─────────────────────────────────────────────────────────
  const onDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
    setDropHover(true);
  };
  const onDragLeave = (e: React.DragEvent) => {
    if (!vpRef.current?.contains(e.relatedTarget as Node)) setDropHover(false);
  };
  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDropHover(false);
    const label = e.dataTransfer.getData("text/plain");
    if (!label || nodeLabels.includes(label)) return;
    const [cx, cy] = toCanvas(e.clientX, e.clientY);
    pendingPos.current.set(label, { x: cx, y: cy });
    onAddNode(label);
  };

  const clearDrawings = () => setStrokes([]);
  const deleteNote = (id: string) => setNodes(prev => prev.filter(n => n.id !== id));

  const toggleFloat = () => {
    if (!floating) {
      const vw = window.innerWidth, vh = window.innerHeight;
      setFloatPos({ x: vw / 2 - 180, y: vh / 2 - 160 });
    }
    setFloating(v => !v);
  };

  const onHeaderPtrDown = (e: React.PointerEvent) => {
    if (!floating) return;
    // Ignore clicks on buttons inside the header
    if ((e.target as HTMLElement).closest("button")) return;
    headerDrag.current = { mx: e.clientX, my: e.clientY, fx: floatPos.x, fy: floatPos.y };
  };

  // Hard cap at 110px; grows only slightly after 7 nodes
  const vpHeight = (fs || floating) ? undefined : Math.min(
    110,
    Math.max(80, nodeLabels.length > 7 ? 80 + (nodeLabels.length - 7) * 4 : 80),
  );

  const bgStyle: React.CSSProperties = {
    backgroundSize: `${GRID * zoom}px ${GRID * zoom}px`,
    backgroundPosition: `${((pan.x % (GRID * zoom)) + GRID * zoom) % (GRID * zoom)}px `
      + `${((pan.y % (GRID * zoom)) + GRID * zoom) % (GRID * zoom)}px`,
    ...(vpHeight !== undefined ? { height: vpHeight } : {}),
  };

  return (
    <div
      className={[styles.root, fs ? styles.rootFs : "", floating ? styles.rootFloat : ""].filter(Boolean).join(" ")}
      style={floating ? { left: floatPos.x, top: floatPos.y } : {}}
    >

      {/* ── Header ───────────────────────────────────────────────────── */}
      <div
        className={`${styles.header} ${floating ? styles.headerFloat : ""}`}
        onPointerDown={onHeaderPtrDown}
      >
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" style={{ flexShrink: 0 }}>
          <circle cx="12" cy="5" r="2"/><circle cx="5" cy="19" r="2"/><circle cx="19" cy="19" r="2"/>
          <line x1="12" y1="7" x2="5.5" y2="17"/><line x1="12" y1="7" x2="18.5" y2="17"/>
          <line x1="7" y1="19" x2="17" y2="19"/>
        </svg>
        <span className={styles.headerTitle}>Connections</span>
        <div className={styles.headerActions}>
          <button className={styles.iconBtn} onClick={toggleFloat} title={floating ? "Dock" : "Float"}>
            {floating ? <IcoDock /> : <IcoFloat />}
          </button>
          {!floating && (
            <button className={styles.iconBtn} onClick={() => setFs(v => !v)} title={fs ? "Exit fullscreen" : "Expand"}>
              {fs ? <IcoShrink /> : <IcoExpand />}
            </button>
          )}
          {floating && (
            <button className={styles.iconBtn} onClick={() => setFloating(false)} title="Close">
              <IcoX />
            </button>
          )}
        </div>
      </div>

      {/* ── Canvas viewport ───────────────────────────────────────────── */}
      <div
        ref={vpRef}
        className={[
          styles.viewport,
          tool === "pan"    ? styles.vpPan    : "",
          tool === "draw"   ? styles.vpDraw   : "",
          tool === "note"   ? styles.vpNote   : "",
          dropHover         ? styles.vpDrop   : "",
        ].filter(Boolean).join(" ")}
        style={bgStyle}
        onWheel={onWheel}
        onPointerDown={onBgDown}
        onPointerMove={onBgMove}
        onPointerUp={onBgUp}
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
        onDrop={onDrop}
      >
        {/* ── World (transformed) ─────────────────────────────────────── */}
        <div
          className={styles.world}
          style={{
            width: W, height: H,
            transform: `translate(${pan.x}px,${pan.y}px) scale(${zoom})`,
            transformOrigin: "0 0",
          }}
        >
          {/* SVG layer: edges + drawings */}
          <svg width={W} height={H} style={{ position: "absolute", top: 0, left: 0, pointerEvents: "none", overflow: "visible" }}>
            {edges.map((edge, i) => {
              const a = getNode(edge.a), b = getNode(edge.b);
              if (!a || !b) return null;
              const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2 - 50;
              return (
                <path key={i}
                  d={`M${a.x},${a.y} Q${mx},${my} ${b.x},${b.y}`}
                  fill="none"
                  stroke={edge.related ? "#B8924A" : "#C4A87A"}
                  strokeWidth={edge.related ? 1.6 : 1.2}
                  strokeDasharray={edge.related ? "7,5" : undefined}
                  opacity={edge.related ? 0.75 : 0.55}
                />
              );
            })}
            {strokes.map(s => (
              <path key={s.id} d={pts2path(s.pts)} fill="none"
                stroke={s.color} strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
            ))}
            {live && (
              <path d={pts2path(live)} fill="none" stroke="#2C2C2C"
                strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" opacity="0.5" />
            )}
          </svg>

          {/* Nodes */}
          {nodes.map(n => (
            <div
              key={n.id}
              className={[
                styles.node,
                n.type === "query"  ? styles.nodeQuery  : "",
                n.type === "paper"  ? styles.nodePaper  : "",
                n.type === "note"   ? styles.nodeNote   : "",
                dragging.current?.id === n.id ? styles.nodeDragging : "",
              ].filter(Boolean).join(" ")}
              style={{ left: n.x, top: n.y, zIndex: selectedNodeId === n.id ? 50 : undefined }}
              onPointerDown={e => onNodeDown(e, n.id)}
            >
              {n.type === "query" && (
                <div className={styles.queryInner}>
                  <div className={styles.queryLabel}>
                    {n.label.length > 50 ? n.label.slice(0, 50) + "…" : n.label}
                  </div>
                </div>
              )}
              {n.type === "paper" && (() => {
                const isSelected = selectedNodeId === n.id;
                const detail = nodeDetails[n.label];
                return (
                  <div className={`${styles.paperInner} ${isSelected ? styles.paperInnerSelected : ""}`}>
                    <p className={styles.paperTitle}>{n.label}</p>
                    {isSelected && (
                      <div className={styles.paperExpanded}>
                        <div className={styles.paperExpandedMeta}>
                          <span className={styles.paperFieldBadge}>{detail?.field ?? "—"}</span>
                          <span className={styles.paperYearBadge}>{detail?.year ?? "—"}</span>
                          {detail?.crossDomain && <span className={styles.paperCrossTag}>cross-domain</span>}
                        </div>
                        {detail?.mechanism && (
                          <div className={styles.paperMechs}>
                            {detail.mechanism.slice(0, 2).map(m => (
                              <span key={m} className={styles.paperMechChip}>{m}</span>
                            ))}
                          </div>
                        )}
                        {detail?.whyMatched && (
                          <p className={styles.paperWhyText}>{detail.whyMatched}</p>
                        )}
                        {detail?.score !== undefined && (
                          <div className={styles.paperScoreRow}>
                            <span className={styles.paperScoreLabel}>sim</span>
                            <span className={styles.paperScoreNum}>{detail.score.toFixed(2)}</span>
                          </div>
                        )}
                      </div>
                    )}
                    <button
                      className={styles.paperRemove}
                      onPointerDown={e => e.stopPropagation()}
                      onClick={() => onRemoveNode(n.label)}
                      title="Remove"
                    ><IcoTrash /></button>
                  </div>
                );
              })()}
              {n.type === "note" && (
                <div className={styles.noteCard}>
                  <div className={styles.noteStrip}>
                    <div className={styles.noteGrip}>
                      <span /><span /><span />
                    </div>
                    <button
                      className={styles.noteDeleteBtn}
                      onPointerDown={e => e.stopPropagation()}
                      onClick={() => deleteNote(n.id)}
                      title="Delete note"
                    ><IcoX /></button>
                  </div>
                  <textarea
                    className={styles.noteBody}
                    defaultValue={n.label}
                    placeholder="Write a note…"
                    onPointerDown={e => e.stopPropagation()}
                    onBlur={e => setNodes(prev => prev.map(x =>
                      x.id === n.id ? { ...x, label: e.target.value } : x,
                    ))}
                    autoFocus
                  />
                  <div className={styles.noteCornerFold} aria-hidden="true" />
                </div>
              )}
            </div>
          ))}
        </div>

        {/* Drop zone — only visible while dragging a result from the list */}
        {(isExternalDragging || dropHover) && (
          <div className={`${styles.dropZone} ${dropHover ? styles.dropZoneActive : ""}`}>
            <div className={styles.dropZoneContent}>
              <div className={styles.dropZoneRing}>
                <IcoDrop />
              </div>
              <div className={styles.dropZoneText}>
                {dropHover ? "Release to add" : "Drop paper here"}
              </div>
              <div className={styles.dropZoneSub}>to add to map</div>
            </div>
          </div>
        )}
      </div>

      {/* ── Bottom toolbar ─────────────────────────────────────────────── */}
      <div className={styles.toolbar}>
        <div className={styles.toolGroup}>
          {(["select","pan","draw","note"] as Tool[]).map(t => (
            <button key={t}
              className={`${styles.toolBtn} ${tool === t ? styles.toolActive : ""}`}
              onClick={() => setTool(t)}
              title={{ select: "Select", pan: "Pan", draw: "Draw", note: "Add note" }[t]}
            >
              {t === "select" && <IcoSelect />}
              {t === "pan"    && <IcoPan />}
              {t === "draw"   && <IcoDraw />}
              {t === "note"   && <IcoNote />}
            </button>
          ))}
        </div>

        <div className={styles.toolSep} />

        <button className={styles.toolBtn} onClick={resetView} title="Reset view">
          <IcoHome />
        </button>

        {strokes.length > 0 && (
          <button className={styles.toolBtn} onClick={clearDrawings} title="Clear drawings">
            <IcoTrash />
          </button>
        )}

        <div className={styles.toolSep} />

        <div className={styles.toolGroup}>
          <button className={styles.toolBtn} onClick={() => setZoom(z => Math.max(0.15, z * 0.8))} title="Zoom out">−</button>
          <span className={styles.zoomLabel}>{Math.round(zoom * 100)}%</span>
          <button className={styles.toolBtn} onClick={() => setZoom(z => Math.min(3, z * 1.25))} title="Zoom in">+</button>
        </div>
      </div>
    </div>
  );
}
