// ─── Manifesto entries ────────────────────────────────────────────────────────
// Each innovator is rendered as a glyph portrait (photo → brightness → characters,
// same technique as WorldsFairFooter). Motion is cutout-style: a few rig regions
// (defined in normalized image coordinates 0–1) get small time-driven offsets —
// no fabricated frames, just leg-swing / bob / wag applied to the particles.
//
// IMAGES: drop the final archival photos into  web/public/manifesto/
//   wright.jpg    — Wright brothers walking (Kitty Hawk, 1903-era press photo)
//   demestral.jpg — George de Mestral with his dog
// Until a file exists, the portrait falls back to the innovator's name drawn
// in the same glyph style (and rig/walk are disabled automatically).
//
// RIG RECTS ARE PLACEHOLDERS — tune to the final crop once images land.

export interface RigRegion {
  /** normalized image-space rect [x0, y0, x1, y1] */
  rect: [number, number, number, number];
  motion:
    | {
        type: "swing";
        /** normalized pivot the region rotates around */
        pivot: [number, number];
        /** degrees of rotation amplitude */
        ampDeg: number;
        /** oscillations per second */
        freq: number;
        phase?: number;
      }
    | {
        type: "bob";
        /** px of travel */
        dx: number;
        dy: number;
        freq: number;
        phase?: number;
      };
}

export interface PortraitConfig {
  src: string;
  /**
   * Optional alpha-cutout video (webm w/ real transparency) — when present,
   * this replaces the static photo as the live source. Real footage drives
   * the motion, so `walk`/`rig` (the procedural fallbacks) are ignored.
   */
  video?: string;
  fallbackText: string;
  /** thematic vocabulary the dense glyphs are sampled from */
  vocab: string;
  /** brightness cutoffs: < dense → strong char, < mid, < sparse; else empty */
  tiers: { dense: number; mid: number; sparse: number };
  /** horizontal drift in px/s (negative = leftward). Omit for a static portrait. */
  walk?: { speed: number };
  rig?: RigRegion[];
  /**
   * Normalized source-space rects [x0,y0,x1,y1] to exclude entirely — e.g. a
   * generator watermark baked into a video corner. Same coordinate system as
   * RigRegion.rect.
   */
  maskRects?: [number, number, number, number][];
  ink: string;
  label: string;
  /** Halftone tuning (canvas dot render). All optional — sensible defaults. */
  halftone?: { cell?: number; gamma?: number; lo?: number; hi?: number };
  /**
   * Width/height ratio of the source (e.g. 1280/720). When set, the portrait
   * stage is locked to this aspect and spans the full viewport width — the
   * source then fills edge to edge with no letterboxing and no cropping.
   */
  aspect?: number;
  /**
   * Fill the entire viewport (100vw × 100svh) instead of an aspect-locked band.
   * Use with fit: "height" so a portrait/square source fills the screen height
   * and is placed horizontally via srcAlignX.
   */
  fullScreen?: boolean;
  /**
   * Shrinks the whole stage (width, and its aspect-derived height) to this
   * fraction of the viewport width. 1 (default) = full-bleed edge to edge,
   * matching `aspect`'s normal behavior. Centered unless `leftVw` is set.
   */
  widthPct?: number;
  /**
   * Explicit left edge of the stage, in vw from the viewport's left edge.
   * Overrides the default centering — use to line the stage up against a
   * specific point (e.g. where a headline ends).
   */
  leftVw?: number;
  /**
   * How the source is scaled into the stage (image mode):
   *   "contain" (default) — whole image fits, letterboxed.
   *   "cover"             — fill the stage, crop overflow.
   *   "height"            — fill the stage height; width can over/underflow.
   */
  fit?: "contain" | "cover" | "height";
  /** Extra multiplier on the fit scale — >1 enlarges the subject. */
  srcScale?: number;
  /** Horizontal placement of the source within the stage, 0 = left … 1 = right. */
  srcAlignX?: number;
  /** Vertical placement of the source within the stage, 0 = top … 1 = bottom. */
  srcAlignY?: number;
}

export interface ManifestoEntry {
  id: string;
  era: string;          // "1903 · KITTY HAWK, NORTH CAROLINA"
  name: string;
  crossing: string;     // "BICYCLE MECHANICS → POWERED FLIGHT"
  quote: string;        // typed line (documented quote, or unquoted narration)
  quoteAttribution?: string; // present only for real, sourced quotes
  body: string;
  tone: "sepia" | "silver";
  portrait: PortraitConfig;
}

export const ENTRIES: ManifestoEntry[] = [
  {
    id: "wright",
    era: "1903 · KITTY HAWK, NORTH CAROLINA",
    name: "Wilbur & Orville Wright",
    crossing: "BICYCLE MECHANICS → POWERED FLIGHT",
    quote:
      "Isn't it astonishing that all these secrets have been preserved for so many years just so we could discover them!",
    quoteAttribution: "Orville Wright",
    body:
      "The Wrights ran a bicycle shop. While the era's celebrated engineers chased raw engine power, the brothers recognized flight as a balance problem — the one a cyclist solves every second without thinking. Wing-warping, the control insight that made powered flight possible, arrived while Wilbur idly twisted an empty inner-tube box.",
    tone: "sepia",
    portrait: {
      src: "/manifesto/wright.jpg",
      // Real alpha-cutout footage (transparent webm) of the two men walking —
      // this is the actual motion source; no procedural rig/walk needed.
      video: "/manifesto/wright.webm",
      fallbackText: "WRIGHT",
      vocab:
        " lift drag thrust wing warp balance control roll pitch yaw camber stall glide airfoil pressure ",
      // Cutout footage: alpha channel (not brightness) does the background
      // exclusion. These brightness tiers still shape the glyph density ramp
      // within the visible silhouette.
      tiers: { dense: 40, mid: 100, sparse: 150 },
      // Source footage is 1280×720 — lock the stage to that ratio so it fills
      // the full viewport width edge-to-edge with no letterboxing or cropping.
      aspect: 1280 / 720,
      // Generator watermark, bottom-right — measured bbox [1141,581]–[1178,618]
      // of 1280×720, normalized with only ~5px of buffer (was padded much
      // larger before, which made the mask an obvious black rectangle
      // whenever the walking figures crossed that part of the frame; the
      // renderer also feathers this rect's edges, so a small, tight box is
      // both less area to ever collide with AND fades rather than cuts).
      maskRects: [[0.8945, 0.803, 0.9215, 0.862]],
      ink: "#ecdcbe",
      label:
        "Archival footage of Wilbur and Orville Wright walking in bowler hats, rendered live as typographic characters.",
    },
  },
  {
    id: "demestral",
    era: "1941 · JURA MOUNTAINS, SWITZERLAND",
    name: "George de Mestral",
    crossing: "BURDOCK BURRS → HOOK-AND-LOOP FASTENING",
    // No reliably documented de Mestral quote exists — this is narration, not quotation.
    quote: "He looked at an annoyance under a microscope and found a mechanism.",
    body:
      "An electrical engineer came home from a hunt picking burrs off his trousers and his dog's coat. Under the microscope the nuisance resolved into thousands of tiny hooks catching in loops of fabric — a fastener nature had already engineered and field-tested. It took him fourteen years to teach a loom what the burr already knew. He called it Velcro: velours, crochet.",
    tone: "silver",
    portrait: {
      src: "/manifesto/demestral.jpg",
      fallbackText: "DE MESTRAL",
      vocab:
        " hook loop burr catch fasten grip fiber weave nylon field seed dog coat trouser microscope ",
      // Bright field/sky/chateau drop out; the dark-jacketed man (and the dog's
      // dark markings) carry the figure.
      tiers: { dense: 40, mid: 95, sparse: 150 },
      // Same full-bleed stage shape as Wright — full viewport width, locked
      // to the same 16:9 band — rather than the narrower square-photo crop
      // used before. Source is a 447×447 square, wider than the stage, so
      // "cover" crops top/bottom only (no horizontal crop); alignY favors
      // the top so the hat isn't the part that gets cut.
      aspect: 1280 / 720,
      fit: "cover",
      srcScale: 1.0,
      srcAlignX: 0.5,
      srcAlignY: 0.4,
      rig: [
        // the petting hand / forearm: slow vertical stroke (rect is in the
        // photo's own 0–1 space, so it's independent of the framing above)
        {
          rect: [0.44, 0.54, 0.66, 0.8],
          motion: { type: "bob", dx: 0, dy: 3.2, freq: 0.55, phase: 0 },
        },
      ],
      ink: "#ecdcbe",
      label:
        "Archival photograph of George de Mestral in a fedora petting his dog in a Swiss field, rendered in typographic characters; his hand strokes and the dog's tail wags.",
    },
  },
  {
    id: "alvarez",
    era: "1980 · GUBBIO, ITALY",
    name: "Luis & Walter Alvarez",
    crossing: "PARTICLE PHYSICS → MASS EXTINCTION THEORY",
    // No suitable documented quote for this card — Luis Alvarez's most-quoted
    // remark on this discovery is a swipe at paleontologists as a field, which
    // isn't something to feature here. This is narration, not quotation.
    quote: "A physicist traced a rock layer back to outer space.",
    body:
      "Luis Alvarez had spent his career on particle detectors, not fossils. When his geologist son Walter found an impossibly thin clay layer marking the exact moment the dinosaurs vanished, Luis brought in his own field's tool for finding vanishingly rare elements: neutron activation analysis. The clay held iridium at up to 160 times its normal concentration — a signature far more common in asteroids than in Earth's crust. The layer wasn't a mystery of rock. It was evidence of an impact.",
    tone: "silver",
    portrait: {
      src: "/manifesto/alvarez.jpg",
      fallbackText: "ALVAREZ",
      vocab:
        " iridium neutron isotope particle boundary clay impact crater asteroid extinction detector activation trace element ",
      // Profile pose, gaze off-camera at the equipment rather than at the
      // viewer — reads far less uncanny once rendered as glyph density than
      // a frontal posed portrait. The equipment rack's holes/cables and the
      // tweed jacket's pattern also give the brightness ramp plenty of
      // texture to work with, not just a flat face plane.
      tiers: { dense: 45, mid: 100, sparse: 170 },
      // Same full-bleed stage shape as Wright — full viewport width, locked
      // to the same 16:9 band — instead of the narrow 45%-width column used
      // before. Source is 890×665, narrower than the stage, so "cover"
      // crops top/bottom only; alignY favors the top to keep his head/
      // glasses rather than cropping into the equipment rack below.
      aspect: 1280 / 720,
      fit: "cover",
      srcScale: 1.0,
      srcAlignX: 0.5,
      srcAlignY: 0.28,
      ink: "#ecdcbe",
      label:
        "Archival photograph of Luis Alvarez examining laboratory equipment in profile, rendered in typographic characters.",
    },
  },
];
