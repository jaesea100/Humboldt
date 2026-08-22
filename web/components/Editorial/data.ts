// Cross-domain connections — Humboldt's editorial content

export type Discovery = {
  id: string;
  category: string;
  title: string;
  fields: string;
  excerpt: string;
  similarity: string;
  img?: string;
};

export const FEATURED: Discovery = {
  id: "feat",
  category: "Cross-Domain Discovery",
  title: "Cascading Failures in Coupled Map Lattices mirrored exactly by Trophic Cascades in Ecosystems",
  fields: "Network Engineering × Ecology",
  excerpt:
    "No shared authors. No shared citations. No overlapping keywords. The connection exists only in the structure of the ideas.",
  similarity: "0.86",
  img: "https://images.unsplash.com/photo-1518531933037-91b2f5f229cc?w=900&q=80",
};

export const ASIDE: Discovery[] = [
  {
    id: "a1",
    category: "Materials Science",
    title: "Spider silk tensile geometry predicts optimal carbon fiber weave under axial load",
    fields: "Evolutionary Biology × Structural Engineering",
    excerpt: "Silk dragline architecture matches industrial fiber optimization from first principles.",
    similarity: "0.79",
  },
  {
    id: "a2",
    category: "Fluid Dynamics",
    title: "Shark skin microstructure and the boundary-layer drag-reduction surfaces now standard in aerospace",
    fields: "Marine Biology × Aeronautical Engineering",
    excerpt: "Riblet geometry arrived in wind tunnel research 80 years after sharks.",
    similarity: "0.83",
  },
  {
    id: "a3",
    category: "Complexity Theory",
    title: "Slime mold path optimization converges on solutions identical to Tokyo's rail network redesign",
    fields: "Mycology × Urban Planning",
    excerpt: "A plasmodium with no brain reproduced a century of infrastructure engineering.",
    similarity: "0.91",
  },
  {
    id: "a4",
    category: "Neuroscience",
    title: "Hippocampal place cell firing patterns structurally isomorphic to SLAM algorithms in mobile robotics",
    fields: "Neuroscience × Robotics",
    excerpt: "The brain solved localization. Robotics rediscovered it independently.",
    similarity: "0.77",
  },
];

export const GRID: Discovery[] = [
  {
    id: "g1",
    category: "Systems Biology",
    title: "Mycorrhizal network topology replicates internet packet-routing under node failure",
    fields: "Botany × Network Engineering",
    excerpt: "Forests have been running fault-tolerant distributed routing for 400 million years.",
    similarity: "0.88",
    img: "https://images.unsplash.com/photo-1441974231531-c6227db76b6e?w=400&q=80",
  },
  {
    id: "g2",
    category: "Evolutionary Biology",
    title: "Bone density adaptation to mechanical stress mirrors topology optimization in structural design",
    fields: "Anatomy × Mechanical Engineering",
    excerpt: "Wolff's Law and the SIMP method arrive at the same material distribution independently.",
    similarity: "0.82",
    img: "https://images.unsplash.com/photo-1475924156734-496f6cac6ec1?w=400&q=80",
  },
  {
    id: "g3",
    category: "Cognitive Science",
    title: "Murmuration coordination in starling flocks predicts emergent consensus in leaderless multi-agent systems",
    fields: "Ornithology × Distributed Systems",
    excerpt: "Seven-neighbor interaction rules produce global order. No leader required.",
    similarity: "0.74",
    img: "https://images.unsplash.com/photo-1462275646964-a0e3386b89fa?w=400&q=80",
  },
  {
    id: "g4",
    category: "Network Engineering",
    title: "Leaf venation hierarchy under hydraulic pressure follows the same scaling law as city street widths",
    fields: "Botany × Urban Morphology",
    excerpt: "Murray's Law describes both vascular trees and arterial road networks.",
    similarity: "0.80",
    img: "https://images.unsplash.com/photo-1490750967868-88df5691cc8e?w=400&q=80",
  },
  {
    id: "g5",
    category: "Materials Science",
    title: "Nacre's brick-and-mortar nanostructure is the architecture now used in ceramic armor composites",
    fields: "Malacology × Materials Engineering",
    excerpt: "Mollusks developed impact resistance 500 million years before ballistics.",
    similarity: "0.86",
    img: "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=400&q=80",
  },
  {
    id: "g6",
    category: "Fluid Dynamics",
    title: "Humpback whale flipper tubercles solve stall at high angles of attack — now standard in wind turbine blades",
    fields: "Marine Biology × Aerodynamics",
    excerpt: "A passive geometric solution to turbulence that took 30 million years to evolve.",
    similarity: "0.78",
    img: "https://images.unsplash.com/photo-1518531933037-91b2f5f229cc?w=400&q=80",
  },
];

export const CATEGORIES = [
  "Network Engineering",
  "Ecology",
  "Materials Science",
  "Cognitive Science",
  "Evolutionary Biology",
  "Fluid Dynamics",
  "Complexity Theory",
  "Neuroscience",
  "Systems Biology",
];
