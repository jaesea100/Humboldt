"use client";

import { useEffect, useRef } from "react";
import styles from "./CTASection.module.css";
import { typewrite } from "@/lib/typewrite";

// ── Labels ─────────────────────────────────────────────────
const WAVE1 = [
  "ECOLOGY","EVOLUTIONARY BIOLOGY","COMPARATIVE ANATOMY",
  "ETHOLOGY","GENETICS","PHYSIOLOGY","TAXONOMY","MORPHOLOGY",
];
const WAVE2 = [
  "NETWORK THEORY","SYSTEMS BIOLOGY","FLUID DYNAMICS","NEUROSCIENCE",
  "MATERIALS SCIENCE","COGNITIVE SCIENCE","THERMODYNAMICS","BIOCHEMISTRY",
  "BIOPHYSICS","EPIDEMIOLOGY","GAME THEORY","TOPOLOGY",
  "INFORMATION THEORY","CELL BIOLOGY","ORGANIC CHEMISTRY","PALAEONTOLOGY",
];
const WAVE3 = [
  "URBAN PLANNING","ECONOMICS","ARCHITECTURE","COMPUTER NETWORKS",
  "SOCIAL DYNAMICS","CLIMATE SYSTEMS","LINGUISTICS","POLITICAL SCIENCE",
  "MUSIC THEORY","CRYPTOGRAPHY","ANTHROPOLOGY","GEOMORPHOLOGY",
  "SUPPLY CHAINS","ROBOTICS",
];

// Ring radii as fraction of min(w,h)
const RADII_FRAC  = [0, 0.17, 0.33, 0.52];
// Outer star-spike radius in CSS px per wave (before perspective + pulse)
const NODE_R      = [16, 8, 5.5, 7.5];
// Paper count ranges [lo, hi] per wave
const PAPER_RANGE: [number,number][] = [[600,920],[200,460],[75,250],[28,160]];

// Glow / style per wave
const WAVE_STYLE  = [
  { glow:"rgba(255,248,225,0.95)", baseBlur:36, hoverBlur:24 },
  { glow:"rgba(255,245,218,0.70)", baseBlur:20, hoverBlur:18 },
  { glow:"rgba(240,232,215,0.28)", baseBlur:11, hoverBlur:11 },
  { glow:"rgba(196,152,79,0.90)",  baseBlur:24, hoverBlur:20 },
] as const;

// Star gradient: bright core → mid → dark tip
const WAVE_GRADIENT = [
  { hi:"rgba(255,255,255,0.98)", mid:"#F8F3EA", lo:"rgba(160,148,128,0.80)" },
  { hi:"rgba(255,252,242,0.92)", mid:"#EDE8DF", lo:"rgba(140,130,112,0.75)" },
  { hi:"rgba(215,208,198,0.88)", mid:"#CCC5BB", lo:"rgba(100,92,80,0.70)"   },
  { hi:"rgba(244,198,112,0.96)", mid:"#C4984F", lo:"rgba(80,48,10,0.80)"    },
] as const;

// Halo color functions per wave (returns rgba string with given alpha)
type HaloFn = (a: number) => string;
const WAVE_HALO: HaloFn[] = [
  a => `rgba(255,248,225,${a.toFixed(3)})`,
  a => `rgba(255,244,215,${a.toFixed(3)})`,
  a => `rgba(238,230,212,${a.toFixed(3)})`,
  a => `rgba(196,152,79,${a.toFixed(3)})`,
];

// 3D / interaction constants
const GRAPH_CX_FRAC  = 0.44;   // graph center sits at 44% of canvas width
const INIT_TILT      = 0.38;
const ROTATE_SPEED   = 0.00007;
const FOCAL_MULT     = 1.9;
const DRAG_ROT       = 0.006;
const DRAG_TILT      = 0.003;
const MOMENTUM_DECAY = 0.91;
const TILT_MIN       = 0.05;
const TILT_MAX       = 1.05;

// Jitter per wave (Y_JITTER increased ~1.6× for a thicker, more spherical cluster)
const ANG_JITTER = [0, 0.36, 0.28, 0.32];
const Y_JITTER   = [0, 0.10, 0.17, 0.11];

// Traveling-light orbit
const LIGHT_SPEED_X = 0.000196;
const LIGHT_SPEED_Y = 0.000127;
const LIGHT_REACH   = 0.85;

// Animation timing (ms)
const W1_START = 400, W2_START = 1400, W3_START = 2800;
const EDGE_DUR = 200, NODE_LAG = 150,  NODE_DUR = 280;
const CTA_START = 2800, CTA_DUR = 800;

// ── Types ──────────────────────────────────────────────────
interface GNode {
  id:string; label:string; wave:0|1|2|3;
  idx:number; count:number; nodeStart:number; hoverP:number; selectP:number;
  ao:number; rm:number; yf:number;
  paperCount:number;
  pulseFreq:number;   // Hz, independent per node
  pulsePhase:number;  // phase offset so no two nodes sync
  starRot:number;     // fixed rotation of the 4-pointed star
}
interface GEdge { fromId:string; toId:string; wave:1|2|3; edgeStart:number; }
interface Proj   { x:number; y:number; s:number; depth:number; }
interface BGStar { fx:number; fy:number; r:number; a:number; }  // fractional coords
interface Comet  { x:number; y:number; vx:number; vy:number; tailLen:number; alpha:number; width:number; amber:boolean; alive:boolean; spawnAt:number; born:number; ttl:number; }

// ── Helpers ────────────────────────────────────────────────
const clamp01 = (t:number) => Math.max(0, Math.min(1, t));
const clamp   = (t:number, lo:number, hi:number) => Math.max(lo, Math.min(hi, t));
function easeOutBack(t:number) {
  const c1=1.70158, c3=c1+1;
  return 1 + c3*Math.pow(t-1,3) + c1*Math.pow(t-1,2);
}
const prng = (seed:number) => ((seed*9301+49297)%233280)/233280;

// ── Four-pointed star path ─────────────────────────────────
function star4(ctx:CanvasRenderingContext2D, cx:number, cy:number, outer:number, inner:number, rot:number) {
  ctx.beginPath();
  for (let i=0; i<8; i++) {
    const a = rot + i*Math.PI/4;
    const r = i%2===0 ? outer : inner;
    i===0 ? ctx.moveTo(cx+Math.cos(a)*r, cy+Math.sin(a)*r)
           : ctx.lineTo(cx+Math.cos(a)*r, cy+Math.sin(a)*r);
  }
  ctx.closePath();
}

// ── Starfield ──────────────────────────────────────────────
function makeStarfield(count=420): BGStar[] {
  const stars: BGStar[] = [];
  const clusters = [[0.18,0.45],[0.38,0.28],[0.50,0.68],[0.28,0.72],[0.62,0.35],[0.45,0.50]];
  for (let i=0; i<count; i++) {
    let fx, fy;
    if (prng(i*17+1) < 0.55) {
      const c = clusters[Math.floor(prng(i*13)*clusters.length)];
      const spread = 0.07 + prng(i*11+50)*0.18;
      fx = c[0] + (prng(i*7)    - 0.5)*spread*2;
      fy = c[1] + (prng(i*7+33) - 0.5)*spread*2;
    } else {
      fx = prng(i*23+100);
      fy = prng(i*23+200);
    }
    fx = clamp(fx, 0, 1); fy = clamp(fy, 0, 1);
    const sp = prng(i*31+300);
    const r  = sp < 0.72 ? 0.25+prng(i*19)*0.35
              : sp < 0.92 ? 0.55+prng(i*19)*0.55
              :              1.0 +prng(i*19)*1.0;
    stars.push({ fx, fy, r, a: 0.06+prng(i*37+400)*0.50 });
  }
  return stars;
}

// ── Graph construction ─────────────────────────────────────
function makeNodes(): GNode[] {
  const mk = (id:string,label:string,wave:0|1|2|3,idx:number,count:number,ns:number):GNode => {
    const s = idx*71 + wave*113;
    const [lo,hi] = PAPER_RANGE[wave];
    return { id,label,wave,idx,count,nodeStart:ns,hoverP:0,selectP:0,
      ao:(prng(s)-0.5)*2*ANG_JITTER[wave],
      rm: 0.82+prng(s+1000)*0.36,
      yf:(prng(s+2000)-0.5)*2*Y_JITTER[wave],
      paperCount: lo+Math.round(prng(s+5000)*(hi-lo)),
      pulseFreq:  0.16+prng(s+6000)*0.42,
      pulsePhase: prng(s+7000)*Math.PI*2,
      starRot:    prng(s+8000)*Math.PI*0.5,
    };
  };
  const ns: GNode[] = [mk("center","ZOOLOGY",0,0,1,0)];
  WAVE1.forEach((l,i) => ns.push(mk(`w1-${i}`,l,1,i,WAVE1.length, W1_START+i*130+NODE_LAG)));
  WAVE2.forEach((l,i) => ns.push(mk(`w2-${i}`,l,2,i,WAVE2.length, W2_START+i*100+NODE_LAG)));
  WAVE3.forEach((l,i) => ns.push(mk(`w3-${i}`,l,3,i,WAVE3.length, W3_START+i*90 +NODE_LAG)));
  return ns;
}

function buildEdges(nodes:GNode[]): GEdge[] {
  const edges: GEdge[] = [];
  const byWave  = (w:number) => nodes.filter(n=>n.wave===w);
  const ang     = (n:GNode)  => (n.idx/n.count)*Math.PI*2 - Math.PI/2 + n.ao;
  const adiff   = (a:number,b:number) => { const d=Math.abs(a-b)%(Math.PI*2); return d>Math.PI?Math.PI*2-d:d; };
  const nearest = (n:GNode,pool:GNode[]) => pool.reduce((b,c)=>adiff(ang(n),ang(c))<adiff(ang(n),ang(b))?c:b);
  const [w0,w1,w2,w3]=[0,1,2,3].map(w=>byWave(w));
  w1.forEach((n,i)=>edges.push({fromId:w0[0].id,        toId:n.id,wave:1,edgeStart:W1_START+i*130}));
  w2.forEach((n,i)=>edges.push({fromId:nearest(n,w1).id,toId:n.id,wave:2,edgeStart:W2_START+i*100}));
  w3.forEach((n,i)=>edges.push({fromId:nearest(n,w2).id,toId:n.id,wave:3,edgeStart:W3_START+i*90}));
  return edges;
}

// ── 3D projection ──────────────────────────────────────────
function project(n:GNode, rotY:number, tiltX:number, cw:number, ch:number): Proj {
  const md = Math.min(cw,ch);
  const r  = md*RADII_FRAC[n.wave]*n.rm;
  const a  = (n.idx/n.count)*Math.PI*2 - Math.PI/2 + n.ao;
  let x=Math.cos(a)*r, y=n.yf*md, z=Math.sin(a)*r;
  const x2 =  x*Math.cos(rotY)+z*Math.sin(rotY);
  const z2 = -x*Math.sin(rotY)+z*Math.cos(rotY);
  const y3 = y*Math.cos(tiltX)-z2*Math.sin(tiltX);
  const z3 = y*Math.sin(tiltX)+z2*Math.cos(tiltX);
  const f  = md*FOCAL_MULT;
  const s  = f/(f+z3);
  return { x:cw*GRAPH_CX_FRAC+x2*s, y:ch*0.5+y3*s, s:clamp(s,0.3,1.8), depth:z3 };
}

// ── Info panel ─────────────────────────────────────────────
function updatePanel(panel:HTMLElement, node:GNode|null) {
  if (!node) { panel.style.opacity="0"; return; }
  const amber = node.wave===3;
  panel.innerHTML = `
    <span style="display:block;font-family:'IBM Plex Mono',monospace;font-size:8px;font-weight:400;letter-spacing:0.18em;text-transform:uppercase;color:#6A5E50;margin-bottom:14px;">${node.label}</span>
    <div style="height:1px;background:rgba(247,243,238,0.07);margin-bottom:18px;"></div>
    <span style="display:block;font-family:'IM Fell English',serif;font-size:52px;font-weight:400;line-height:1;color:#F7F3EE;margin-bottom:8px;">${node.paperCount.toLocaleString()}</span>
    <span style="display:block;font-family:'IBM Plex Mono',monospace;font-size:8px;font-weight:400;letter-spacing:0.2em;text-transform:uppercase;color:${amber?"#C4984F":"#B8924A"};">papers indexed</span>
  `;
  panel.style.opacity="1";
}

// ── Engine ─────────────────────────────────────────────────
function initGraph(
  section:HTMLElement, canvas:HTMLCanvasElement,
  ctx:CanvasRenderingContext2D, cta:HTMLElement, panel:HTMLElement,
): () => void {
  const nodes     = makeNodes();
  const edges     = buildEdges(nodes);
  const nodeMap   = new Map(nodes.map(n=>[n.id,n]));
  const starfield = makeStarfield();

  const adj = new Map<string,Set<string>>();
  for (const n of nodes) adj.set(n.id, new Set());
  for (const e of edges) { adj.get(e.fromId)!.add(e.toId); adj.get(e.toId)!.add(e.fromId); }

  let raf=0, startTime:number|null=null, elapsed=0, prevTime:number|null=null;
  let dpr=window.devicePixelRatio||1;
  let rotY=0, tiltX=INIT_TILT, velRY=0, velTX=0;
  let dragging=false, lastDX=0, lastDY=0, downX=0, downY=0;
  let hovered:string|null=null, selected:string|null=null;

  // ── Comets ─────────────────────────────────────────────
  const comets: Comet[] = Array.from({length:1}, () => ({
    x:0, y:0, vx:0, vy:0,
    tailLen: 110+Math.random()*70,
    alpha:   0.62+Math.random()*0.20,
    width:   1.1+Math.random()*1.4,
    amber:   Math.random()<0.25,
    alive:   false,
    spawnAt: 2000+Math.random()*2000,
    born:0, ttl:1,
  }));

  function spawnComet(c:Comet, cw:number, ch:number) {
    const speed = (130+Math.random()*110)/1000; // 130-240 px/sec as px/ms
    // Randomise appearance each spawn
    c.tailLen = 110+Math.random()*70;
    c.alpha   = 0.62+Math.random()*0.20;
    c.width   = 1.1+Math.random()*1.4;
    c.amber   = Math.random()<0.25;

    const steep   = Math.random()<0.28;
    const mag     = steep ? 32+Math.random()*28 : 5+Math.random()*26;
    const tilt    = (Math.random()<0.5?1:-1)*mag;
    const angleDeg = Math.random()<0.55 ? tilt : 180+tilt;
    const ar=angleDeg*Math.PI/180;
    c.vx=Math.cos(ar)*speed; c.vy=Math.sin(ar)*speed;
    if (c.vx>=0) { c.x=-c.tailLen-5; } else { c.x=cw+c.tailLen+5; }
    c.y=ch*(0.08+Math.random()*0.84);

    // Compute expected lifetime in ms for fade timing
    const nx=c.vx/speed, ny=c.vy/speed;
    const margin=c.tailLen+30;
    let tExit=Infinity;
    if (nx>0) tExit=Math.min(tExit,(cw+margin-c.x)/nx);
    if (nx<0) tExit=Math.min(tExit,(-margin-c.x)/nx);
    if (ny>0) tExit=Math.min(tExit,(ch+margin-c.y)/ny);
    if (ny<0) tExit=Math.min(tExit,(-margin-c.y)/ny);
    c.ttl  = Math.max(500, tExit/speed); // pixels ÷ (px/ms) = ms
    c.born = elapsed;
    c.alive=true;
  }

  function updateComets(dt:number, cw:number, ch:number) {
    for (const c of comets) {
      if (!c.alive) { if (elapsed>=c.spawnAt) spawnComet(c,cw,ch); continue; }
      c.x+=c.vx*dt; c.y+=c.vy*dt;
      const m=c.tailLen+30;
      if (c.x<-m||c.x>cw+m||c.y<-m||c.y>ch+m) {
        c.alive=false;
        c.spawnAt=elapsed+3500+Math.random()*4500;
      }
    }
  }

  function drawComets(cw:number, ch:number) {
    void cw; void ch;
    for (const c of comets) {
      if (!c.alive) continue;
      const spd=Math.sqrt(c.vx*c.vx+c.vy*c.vy);
      if (spd===0) continue;

      // Time-based fade: 400 ms fade-in, then fade-out over the last 30% of lifetime
      const age=elapsed-c.born;
      const life=clamp01(age/c.ttl);
      const fadeIn =clamp01(age/400);
      const fadeOut=clamp01(1-Math.max(0,life-0.45)/0.55);
      const fade=fadeIn*fadeOut;
      if (fade<0.005) continue;

      const nx=c.vx/spd, ny=c.vy/spd;
      const tx=c.x-nx*c.tailLen, ty=c.y-ny*c.tailLen;
      const cr=c.amber?244:255, cg=c.amber?205:255, cb=c.amber?125:252;
      const a=c.alpha*fade;

      // ── Tail drawn as gradient strokes (round caps, no triangle edges = no cube artifacts)

      // Outer dust tail — wide, very faint
      {
        const g=ctx.createLinearGradient(tx,ty,c.x,c.y);
        g.addColorStop(0,  'rgba(255,255,255,0)');
        g.addColorStop(0.6,`rgba(${cr},${cg},${cb},${(a*0.08).toFixed(3)})`);
        g.addColorStop(1,  `rgba(${cr},${cg},${cb},${(a*0.22).toFixed(3)})`);
        ctx.save();
        ctx.strokeStyle=g; ctx.lineWidth=c.width*4.5; ctx.lineCap='round';
        ctx.beginPath(); ctx.moveTo(tx,ty); ctx.lineTo(c.x,c.y); ctx.stroke();
        ctx.restore();
      }

      // Mid tail — medium width
      {
        const g=ctx.createLinearGradient(tx,ty,c.x,c.y);
        g.addColorStop(0,  'rgba(255,255,255,0)');
        g.addColorStop(0.4,`rgba(${cr},${cg},${cb},${(a*0.22).toFixed(3)})`);
        g.addColorStop(1,  `rgba(${cr},${cg},${cb},${(a*0.55).toFixed(3)})`);
        ctx.save();
        ctx.strokeStyle=g; ctx.lineWidth=c.width*1.8; ctx.lineCap='round';
        ctx.beginPath(); ctx.moveTo(tx,ty); ctx.lineTo(c.x,c.y); ctx.stroke();
        ctx.restore();
      }

      // Inner bright spine — ion tail core
      {
        const g=ctx.createLinearGradient(tx,ty,c.x,c.y);
        g.addColorStop(0,   'rgba(255,255,255,0)');
        g.addColorStop(0.30,`rgba(${cr},${cg},${cb},${(a*0.40).toFixed(3)})`);
        g.addColorStop(1,   `rgba(${cr},${cg},${cb},${(a*0.90).toFixed(3)})`);
        ctx.save();
        ctx.strokeStyle=g; ctx.lineWidth=c.width*0.7; ctx.lineCap='round';
        ctx.beginPath(); ctx.moveTo(tx,ty); ctx.lineTo(c.x,c.y); ctx.stroke();
        ctx.restore();
      }

      // ── Coma — soft radial glow at the nucleus
      {
        const comaR=c.width*6;
        const g=ctx.createRadialGradient(c.x,c.y,0,c.x,c.y,comaR);
        g.addColorStop(0,    `rgba(${cr},${cg},${cb},${(a*0.82).toFixed(3)})`);
        g.addColorStop(0.22, `rgba(${cr},${cg},${cb},${(a*0.42).toFixed(3)})`);
        g.addColorStop(0.55, `rgba(${cr},${cg},${cb},${(a*0.10).toFixed(3)})`);
        g.addColorStop(1,    'rgba(255,255,255,0)');
        ctx.save();
        ctx.beginPath(); ctx.arc(c.x,c.y,comaR,0,Math.PI*2);
        ctx.fillStyle=g; ctx.fill();
        ctx.restore();
      }

      // ── Nucleus — tight radial gradient, no shadowBlur
      {
        const coreR=c.width*1.6;
        const g=ctx.createRadialGradient(c.x,c.y,0,c.x,c.y,coreR);
        g.addColorStop(0,   `rgba(255,255,255,${(a*0.95).toFixed(3)})`);
        g.addColorStop(0.45,`rgba(${cr},${cg},${cb},${(a*0.80).toFixed(3)})`);
        g.addColorStop(1,   'rgba(255,255,255,0)');
        ctx.save();
        ctx.beginPath(); ctx.arc(c.x,c.y,coreR,0,Math.PI*2);
        ctx.fillStyle=g; ctx.fill();
        ctx.restore();
      }
    }
  }

  function resize() {
    dpr=window.devicePixelRatio||1;
    canvas.width =canvas.offsetWidth *dpr;
    canvas.height=canvas.offsetHeight*dpr;
  }
  resize();
  window.addEventListener("resize",resize,{passive:true});

  function getPos(n:GNode): Proj {
    return project(n,rotY,tiltX,canvas.width/dpr,canvas.height/dpr);
  }

  // ── Draw ───────────────────────────────────────────────
  function draw() {
    const cw=canvas.width/dpr, ch=canvas.height/dpr;
    ctx.setTransform(dpr,0,0,dpr,0,0);
    ctx.clearRect(0,0,cw,ch);

    // 1. Background starfield
    ctx.save();
    for (const s of starfield) {
      ctx.globalAlpha = s.a;
      ctx.fillStyle   = "#F5F0E8";
      ctx.beginPath(); ctx.arc(s.fx*cw, s.fy*ch, s.r, 0, Math.PI*2); ctx.fill();
    }
    ctx.restore();

    // 1b. Comets — drawn behind constellation so they feel atmospheric
    drawComets(cw, ch);

    // Traveling light — orbits graph center
    const graphCX = cw*GRAPH_CX_FRAC;
    const lightX  = graphCX + Math.cos(elapsed*LIGHT_SPEED_X)*cw*0.30;
    const lightY  = ch*0.50 + Math.sin(elapsed*LIGHT_SPEED_Y)*ch*0.26;
    const lightMax = Math.sqrt(cw*cw+ch*ch)*0.65;

    const posMap=new Map<string,Proj>();
    for (const n of nodes) posMap.set(n.id,getPos(n));

    const hasSel=selected!==null;
    const selAdj=hasSel?adj.get(selected!):null;

    // 2. Constellation lines
    for (const e of edges) {
      const p=clamp01((elapsed-e.edgeStart)/EDGE_DUR);
      if (p<=0) continue;
      const fp=posMap.get(e.fromId)!, tp=posMap.get(e.toId)!;
      const df=(fp.s+tp.s)/2;
      let base=e.wave===1?0.20:e.wave===2?0.09:0.20;
      if (hasSel) {
        const conn=e.fromId===selected||e.toId===selected;
        base=conn?base*2.4:base*0.08;
      }
      ctx.save();
      ctx.globalAlpha=base*p*df;
      ctx.strokeStyle=e.wave===3?"#C4984F":"#E8E0D0";
      ctx.lineWidth=e.wave===1?0.7:0.45;
      ctx.setLineDash(e.wave===3?[3,5]:[]);
      ctx.beginPath(); ctx.moveTo(fp.x,fp.y);
      ctx.lineTo(fp.x+(tp.x-fp.x)*p,fp.y+(tp.y-fp.y)*p);
      ctx.stroke(); ctx.restore();
    }

    // 3. Stars (sorted far → near)
    const sorted=nodes.map(n=>({n,pos:posMap.get(n.id)!})).sort((a,b)=>b.pos.depth-a.pos.depth);

    for (const {n,pos} of sorted) {
      const e2=elapsed-n.nodeStart;
      if (e2<0) continue;

      const popT   = clamp01(e2/NODE_DUR);
      const popS   = easeOutBack(popT);
      const popOp  = clamp01(popT*2);

      // Individual pulse (unsynchronized per node)
      const pulse  = 0.84+0.16*Math.sin(elapsed*n.pulseFreq*0.00628+n.pulsePhase);

      // Traveling-light contribution
      const ldx=lightX-pos.x, ldy=lightY-pos.y;
      const ldist=Math.sqrt(ldx*ldx+ldy*ldy);
      const lightFactor=clamp01(1-ldist/lightMax)*LIGHT_REACH;

      const ws     = WAVE_STYLE[n.wave];
      const wg     = WAVE_GRADIENT[n.wave];
      const haloFn = WAVE_HALO[n.wave];
      const baseR  = NODE_R[n.wave];

      // Dim non-connected nodes when something is selected
      let dimFactor=1;
      if (hasSel) {
        if (n.id===selected)        dimFactor=1;
        else if (selAdj?.has(n.id)) dimFactor=0.62;
        else                        dimFactor=0.15;
      }
      const opacity=popOp*(0.50+0.50*pos.s)*dimFactor;

      // Star outer radius: perspective + pulse + hover/select
      const selPulse=n.id===selected?1+0.20*Math.sin(elapsed*0.003):1;
      const outer=(baseR*pos.s*(1+n.hoverP*0.55+n.selectP*0.32)*popS*pulse*selPulse);
      const inner=outer*0.22; // inner waist of the 4-pointed star
      const safeOuter=Math.max(0.8,outer);

      // Blur — glow boosted by nearby light
      let blur=(ws.baseBlur+n.hoverP*ws.hoverBlur)*pos.s+lightFactor*ws.baseBlur*0.85;
      if (n.id===selected) blur*=2.5;

      // ── a) Soft outer halo (radial gradient circle)
      const haloR=safeOuter*3.2*pulse;
      const haloGrad=ctx.createRadialGradient(pos.x,pos.y,0,pos.x,pos.y,haloR);
      const ha=0.12*pulse+lightFactor*0.10;
      haloGrad.addColorStop(0,   haloFn(ha));
      haloGrad.addColorStop(0.45,haloFn(ha*0.38));
      haloGrad.addColorStop(1,   haloFn(0));
      ctx.save();
      ctx.globalAlpha=opacity;
      ctx.beginPath(); ctx.arc(pos.x,pos.y,haloR,0,Math.PI*2);
      ctx.fillStyle=haloGrad; ctx.fill();
      ctx.restore();

      // ── b) Four-pointed star body
      if (safeOuter>1.2) {
        const starGrad=ctx.createRadialGradient(pos.x,pos.y,0,pos.x,pos.y,safeOuter);
        starGrad.addColorStop(0,   wg.hi);
        starGrad.addColorStop(0.50,wg.mid);
        starGrad.addColorStop(1,   wg.lo);
        ctx.save();
        ctx.globalAlpha=opacity;
        ctx.shadowBlur =blur;
        ctx.shadowColor=ws.glow;
        star4(ctx,pos.x,pos.y,safeOuter,inner,n.starRot);
        ctx.fillStyle=starGrad; ctx.fill();
        ctx.restore();
      }

      // ── c) Bright core dot
      const coreR=Math.max(0.4,safeOuter*0.28*pulse);
      ctx.save();
      ctx.globalAlpha=opacity*(0.82+0.18*pulse+lightFactor*0.15);
      ctx.beginPath(); ctx.arc(pos.x,pos.y,coreR,0,Math.PI*2);
      ctx.fillStyle="#FFFFFF"; ctx.fill();
      ctx.restore();

      // ── d) Tooltip (hover or selected)
      const showTip=n.hoverP>0.02||n.id===selected;
      if (showTip) {
        const tAlpha=Math.max(n.hoverP,n.id===selected?1:0)*popOp;
        ctx.save();
        ctx.globalAlpha =tAlpha;
        ctx.font        =`400 10px "IBM Plex Mono",monospace`;
        ctx.textAlign   ="center";
        ctx.textBaseline="bottom";
        ctx.fillStyle   =n.wave===3?"#C4984F":"#F5F0E8";
        ctx.shadowBlur  =0;
        ctx.fillText(n.label,pos.x,pos.y-safeOuter-10);
        ctx.restore();
      }
    }

    cta.style.opacity=String(clamp01((elapsed-CTA_START)/CTA_DUR));
  }

  // ── Tick ───────────────────────────────────────────────
  function tick(now:number) {
    if (startTime===null) startTime=now;
    elapsed=now-startTime;
    const dt=prevTime?Math.min(now-prevTime,50):16.67;
    prevTime=now;
    if (!dragging) {
      rotY +=ROTATE_SPEED*dt+velRY;
      tiltX =clamp(tiltX+velTX,TILT_MIN,TILT_MAX);
      velRY*=MOMENTUM_DECAY; velTX*=MOMENTUM_DECAY;
    }
    const cw=canvas.width/dpr, ch=canvas.height/dpr;
    updateComets(dt, cw, ch);
    for (const n of nodes) {
      n.hoverP  +=((hovered===n.id&&!dragging?1:0)-n.hoverP )*0.14;
      n.selectP +=((selected===n.id           ?1:0)-n.selectP)*0.10;
    }
    draw();
    raf=requestAnimationFrame(tick);
  }

  // ── Hit test ───────────────────────────────────────────
  function hitNode(cx:number,cy:number): string|null {
    const rect=canvas.getBoundingClientRect();
    const mx=cx-rect.left, my=cy-rect.top;
    for (const n of nodes) {
      if (elapsed<n.nodeStart) continue;
      const p=getPos(n), dx=mx-p.x, dy=my-p.y;
      if (dx*dx+dy*dy<Math.pow(NODE_R[n.wave]*p.s+14,2)) return n.id;
    }
    return null;
  }

  // ── Drag / click ───────────────────────────────────────
  function startDrag(x:number,y:number){ dragging=true;lastDX=x;lastDY=y;downX=x;downY=y;velRY=0;velTX=0;canvas.style.cursor="grabbing"; }
  function moveDrag(x:number,y:number){
    if(!dragging)return;
    const dx=x-lastDX,dy=y-lastDY;
    rotY+=dx*DRAG_ROT; tiltX=clamp(tiltX+dy*DRAG_TILT,TILT_MIN,TILT_MAX);
    velRY=dx*DRAG_ROT; velTX=dy*DRAG_TILT; lastDX=x;lastDY=y;
  }
  function endDrag(x:number,y:number){
    if(!dragging)return; dragging=false;
    if(Math.abs(x-downX)+Math.abs(y-downY)<6){
      const hit=hitNode(x,y);
      selected=hit===selected?null:hit;
      updatePanel(panel,selected?nodeMap.get(selected)!:null);
    }
    hovered=hitNode(x,y);
    canvas.style.cursor=hovered?"crosshair":"grab";
  }

  // Mouse
  function onMouseDown(e:MouseEvent){ e.preventDefault();startDrag(e.clientX,e.clientY); }
  function onMouseMove(e:MouseEvent){
    if(dragging){moveDrag(e.clientX,e.clientY);return;}
    hovered=hitNode(e.clientX,e.clientY);
    canvas.style.cursor=hovered?"crosshair":"grab";
  }
  function onMouseUp(e:MouseEvent)  { endDrag(e.clientX,e.clientY); }
  function onMouseLeave()           { if(dragging){dragging=false;velRY*=0.5;velTX*=0.5;} hovered=null;canvas.style.cursor="grab"; }

  // Touch
  function onTouchStart(e:TouchEvent){ e.preventDefault();const t=e.touches[0];startDrag(t.clientX,t.clientY); }
  function onTouchMove(e:TouchEvent) { e.preventDefault();const t=e.touches[0];moveDrag(t.clientX,t.clientY); }
  function onTouchEnd(e:TouchEvent)  { const t=e.changedTouches[0];endDrag(t.clientX,t.clientY); }

  canvas.style.cursor="grab";
  canvas.addEventListener("mousedown", onMouseDown,{passive:false});
  canvas.addEventListener("mousemove", onMouseMove);
  canvas.addEventListener("mouseup",   onMouseUp);
  canvas.addEventListener("mouseleave",onMouseLeave);
  canvas.addEventListener("touchstart",onTouchStart,{passive:false});
  canvas.addEventListener("touchmove", onTouchMove, {passive:false});
  canvas.addEventListener("touchend",  onTouchEnd);

  let started=false;
  const obs=new IntersectionObserver(([entry])=>{
    if(entry.isIntersecting&&!started){started=true;raf=requestAnimationFrame(tick);}
    else if(!entry.isIntersecting&&raf){cancelAnimationFrame(raf);raf=0;}
    else if(entry.isIntersecting&&!raf){raf=requestAnimationFrame(tick);}
  },{threshold:0.1});
  obs.observe(section);

  return ()=>{
    cancelAnimationFrame(raf);
    window.removeEventListener("resize",resize);
    canvas.removeEventListener("mousedown", onMouseDown);
    canvas.removeEventListener("mousemove", onMouseMove);
    canvas.removeEventListener("mouseup",   onMouseUp);
    canvas.removeEventListener("mouseleave",onMouseLeave);
    canvas.removeEventListener("touchstart",onTouchStart);
    canvas.removeEventListener("touchmove", onTouchMove);
    canvas.removeEventListener("touchend",  onTouchEnd);
    obs.disconnect();
  };
}

// ── Component ──────────────────────────────────────────────
export default function CTASection() {
  const sectionRef = useRef<HTMLDivElement>(null);
  const canvasRef  = useRef<HTMLCanvasElement>(null);
  const ctaRef     = useRef<HTMLDivElement>(null);
  const panelRef   = useRef<HTMLDivElement>(null);

  // Refs for typewriter targets (vanilla JS — no useState to avoid React
  // re-renders resetting the canvas-managed opacity on ctaRef)
  const twLabel1Ref = useRef<HTMLParagraphElement>(null);
  const twLabel2Ref = useRef<HTMLParagraphElement>(null);
  const twLabel3Ref = useRef<HTMLParagraphElement>(null);
  const twHeadRef   = useRef<HTMLHeadingElement>(null);

  // IntersectionObserver — triggers vanilla typewriter chain
  useEffect(() => {
    const el = sectionRef.current;
    if (!el) return;
    const obs = new IntersectionObserver(
      ([e]) => {
        if (!e.isIntersecting) return;
        obs.disconnect();
        const l1 = twLabel1Ref.current;
        const l2 = twLabel2Ref.current;
        const l3 = twLabel3Ref.current;
        const h  = twHeadRef.current;
        if (!l1 || !l2 || !l3 || !h) return;

        // All three stat labels start simultaneously
        typewrite(l1, "PAPERS INDEXED", 60);
        typewrite(l2, "FIELDS", 60);
        // Chain heading from longest label
        typewrite(l3, "CROSS-DOMAIN HYPOTHESES", 60, () => {
          // Heading: line 1, then <br />, then line 2
          const span1 = document.createElement("span");
          h.appendChild(span1);
          typewrite(span1, "All of knowledge", 80, () => {
            h.appendChild(document.createElement("br"));
            const span2 = document.createElement("span");
            h.appendChild(span2);
            typewrite(span2, "is one system.", 80);
          });
        });
      },
      { threshold: 0.1 }
    );
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  useEffect(()=>{
    const section=sectionRef.current,canvas=canvasRef.current;
    const cta=ctaRef.current,panel=panelRef.current;
    if(!section||!canvas||!cta||!panel) return;
    const ctx=canvas.getContext("2d");
    if(!ctx) return;
    return initGraph(section,canvas,ctx,cta,panel);
  },[]);

  return (
    <section ref={sectionRef} className={styles.section}>
      {/* Full-bleed canvas — the star map */}
      <canvas ref={canvasRef} className={styles.canvas} />

      {/* Paper count — bottom left, appears on node click */}
      <div ref={panelRef} className={styles.infoPanel} style={{opacity:0}} />

      {/* CTA — floats over right side */}
      <div ref={ctaRef} className={styles.right} style={{opacity:0}}>
        {/* Stat blocks — horizontal row */}
        <div className={styles.stats}>
          <div className={styles.stat}>
            <p className={styles.statNum}>1,500</p>
            <p ref={twLabel1Ref} className={styles.statLabel} aria-label="PAPERS INDEXED" />
          </div>
          <div className={styles.stat}>
            <p className={styles.statNum}>3</p>
            <p ref={twLabel2Ref} className={styles.statLabel} aria-label="FIELDS" />
          </div>
          <div className={styles.stat}>
            <p className={`${styles.statNum} ${styles.statNumAmber}`}>847</p>
            <p ref={twLabel3Ref} className={styles.statLabel} aria-label="CROSS-DOMAIN HYPOTHESES" />
          </div>
        </div>
        <div className={styles.divider} />
        <h2 ref={twHeadRef} className={styles.heading} aria-label="All of knowledge is one system." />
        <p className={styles.body}>
          Every discipline solves the same problems under different names. Humboldt finds the structural connection between them — across fields that have never cited each other.
        </p>
        <a href="/access" className={styles.cta}>REQUEST EARLY ACCESS</a>
      </div>
    </section>
  );
}
