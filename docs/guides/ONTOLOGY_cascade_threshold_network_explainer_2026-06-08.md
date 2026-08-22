# Cascade / Threshold / Network — a shared language for expert feedback

**Date:** 2026-06-08
**Purpose:** Professors don't know Puzzle's internal mechanism names, and these three overlap even for experts. Before we can ask anyone to judge whether a match is "cascade" or "threshold," we have to (a) define the vocabulary in plain terms and (b) be honest that they blur. This is both the explainer to show them and the feedback tool.

---

## 0. Version log
- **v1.0 (2026-06-08):** First plain-language definition + feedback protocol for the cascade/threshold/network boundary.

---

## 1. The one idea to lead with: these are three LENSES, not three boxes

The mistake to avoid is presenting cascade, threshold, and network as mutually exclusive categories. They aren't — and a sharp professor will immediately object, because most real phenomena (a blackout, an epidemic, an ecosystem collapse) are **all three at once**.

The clean framing: the three mechanisms answer **different questions about the same event**.

| Lens | The question it answers | Plain name |
|---|---|---|
| **Threshold** | **WHEN** does it tip? | *Tipping point* |
| **Cascade** | **HOW** does it grow? | *Chain reaction / snowball* |
| **Network** | **WHERE** does it spread? | *Spread through connections* |

So the useful question to an expert is **not** "is this cascade or threshold?" (often both). It's: **"When you look at this phenomenon for your own research, which lens is *primary*?"** That is a question they can actually answer.

---

## 2. Plain definitions (everyday image + cross-domain examples)

### Tipping point  *(internal name: threshold_driven_failure)*
**Plain:** The system holds steady while stress builds, showing little visible change — until a critical point is crossed, then it flips suddenly and often can't go back.
**Everyday image:** the straw that breaks the camel's back.
**Tell-tale:** long quiet build-up → abrupt switch.
**Same mechanism across fields:** a bridge holds load then snaps (materials) · a clear lake suddenly turns to algae once nutrients cross a point (ecology) · an outbreak ignites once R₀ crosses 1 (epidemiology) · a neuron fires once input exceeds its threshold (neuroscience).

### Chain reaction / snowball  *(internal name: cascading_amplification)*
**Plain:** A small local change triggers a chain in which each step sets off and *amplifies* the next, getting bigger as it goes.
**Everyday image:** dominoes; a snowball rolling downhill.
**Tell-tale:** one small thing → progressively bigger downstream effects.
**Same mechanism across fields:** remove a top predator → prey boom → vegetation stripped (ecology) · one immune signal recruits more cells → full inflammatory response (immunology) · a tiny crack concentrates stress → grows → fractures (materials) · one tripped power line overloads the next (engineering).

### Spread through connections  *(internal name: network_propagation)*
**Plain:** An effect moves across a connected system, and the **pattern of connections** — who links to whom — decides where it goes and how fast.
**Everyday image:** a rumor moving through a social network; a contagion through contacts.
**Tell-tale:** the *wiring diagram* matters — hubs, paths, and clusters govern the spread.
**Same mechanism across fields:** disease through a contact network (epidemiology) · a hub brain region failing disrupts the regions wired to it (neuroscience) · failure hopping across linked infrastructure (engineering).

---

## 3. Where they blur — and the exact rulings we need

These overlaps are the whole reason for this document. Present each as an open question, not a fact.

**Cascade ↔ Threshold.** A chain reaction usually needs a *trigger* (a threshold) to start; crossing a threshold usually *unleashes* a chain reaction. So "gradual accumulation → point of no return → runaway change" is genuinely both.
- *Our live dispute (test E3):* **"Progressive accumulation drives a system past a point of no return."** Puzzle currently files this as **tipping point (threshold)**. Question for the expert: *do you file this by its trigger (tipping point) or its runaway (chain reaction)?*

**Cascade ↔ Network.** A chain reaction often travels *through* a network; "network" emphasizes the topology, "cascade" emphasizes the amplification.
- *Our live dispute (test G2):* **"Failure of one node propagates through a connected network."** Question: *is the primary lens the amplification (chain reaction) or the connection structure (spread through connections)?*

**Threshold ↔ Network.** A network can have its own tipping point (percolation): the whole thing "switches on" once connectivity crosses a critical density.

---

## 4. How to get usable feedback (the protocol)

Do **not** ask "is this cascade or threshold?" Instead:

1. Show the three one-line plain definitions (§1 table).
2. Put up a phenomenon from **their** field.
3. Ask: **"Which lens is primary for how you'd study this — the tipping point, the chain reaction, or the spread through connections? Or is it genuinely a mix?"**
4. If they say mix: **"If you had to pick the ONE that matters most for finding related work in other fields, which is it?"**

That single forced-choice gives us (a) a rule for the ambiguous cases and (b) a read on whether our 3-way split matches how experts actually think.

---

## 5. The decision we're ultimately after

Should Puzzle keep cascade / threshold / network as **three separate families**, **merge** some, or **nest** them under a parent "propagation" with the three as facets?

Capture from each expert, in their words:
- Do these three feel like **distinct mechanisms**, **overlapping facets** of one thing, or a **hierarchy**?
- Is there a mechanism they'd add or a distinction we're missing?

If multiple experts converge on "facets, not separate families," that tells us to nest them — and to credit a parent-level match in the metric instead of scoring cascade-vs-threshold as a flat miss.

---

## 6. Pocket cheat-sheet (for you, mid-session)

> **Tipping point = WHEN** (abrupt trigger). **Chain reaction = HOW** (amplifying steps). **Spread through connections = WHERE** (the wiring). Most big phenomena are all three — so always ask **which is primary** for *their* question, and write down any disagreement verbatim. Disagreement is the most valuable thing they can give us.
