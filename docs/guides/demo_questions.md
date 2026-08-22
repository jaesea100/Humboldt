# Puzzle — realistic demo questions by domain

Each question is phrased the way a researcher in that field would actually ask it.
Tag = the mechanism family it should map to. ✅ = retrieves cleanly across domains
(safe for a live demo). ⚠️ = lands on a known weak seam (cascade↔threshold↔network
boundary, or a corpus gap) — interesting to probe, risky to demo cold.

Rule of thumb from the stress runs: threshold-failure, adaptive-response, feedback,
energy-dissipation, diffusion, and immune-signaling all retrieve well. Pure trophic
cascade, node-propagation/network framing, toughness-vs-brittleness tradeoffs, and
deep structural-resilience questions are the soft spots.

---

## Geophysics
- ✅ What controls whether a fault creeps gradually versus fails suddenly once stress builds up?  *(threshold_driven_failure)*
- ✅ How does a layered rock system absorb strain energy without passing it to adjacent layers?  *(energy_dissipation_under_constraint)*
- ⚠️ Why does rupture on one fault segment sometimes trigger failures along connected faults?  *(cascading_amplification / network_propagation — boundary)*

## Ecology
- ✅ Why do ecosystems collapse abruptly after a long period of gradual environmental stress?  *(threshold_driven_failure)*
- ✅ What keeps a population stable when its density keeps fluctuating?  *(feedback_controlled_stability)*
- ⚠️ How does removing a top predator ripple through the rest of the food web?  *(cascading_amplification — the A2 seam; demo only if you want to show the hard case)*

## Psycholinguistics
- ✅ Why does learning a new language get harder after a certain age?  *(adaptive_structural_response / critical period)*
- ✅ How does repeated exposure to a pattern reshape the way someone represents it?  *(adaptive_structural_response)*
- ⚠️ What makes some readers more resilient to degraded or noisy input?  *(hierarchical_load_distribution / redundancy — corpus-shallow)*

## Neuroscience
- ✅ How does repeated activation strengthen specific connections over time?  *(adaptive_structural_response)*
- ✅ How does the brain keep activity stable despite constant perturbation?  *(feedback_controlled_stability / oscillatory_equilibrium)*
- ⚠️ What happens to a neural network when a single hub region fails?  *(network_propagation — boundary)*

## Immunology
- ✅ How does a small initial signal amplify into a full immune response?  *(cascading_amplification — note: this one retrieves well despite being cascade)*
- ✅ What sets the threshold for triggering an immune reaction?  *(threshold_driven_failure)*
- ✅ How does the immune system return to baseline after responding to a threat?  *(feedback_controlled_stability)*

## Mechanical engineering
- ✅ Why does a component fail suddenly after many cycles of sub-critical loading?  *(threshold_driven_failure / fatigue)*
- ✅ What lets a structure absorb impact energy without permanent deformation?  *(energy_dissipation_under_constraint)*
- ⚠️ How is load redistributed through a structure so no single point fails first?  *(hierarchical_load_distribution — corpus-shallow)*

## Materials science
- ✅ How does a crack grow under cyclic stress until the material fractures?  *(threshold/cascading — works, the A1 case)*
- ✅ How does a material reorganize its internal structure under sustained load?  *(adaptive_structural_response)*
- ⚠️ Why does increasing fracture resistance sometimes make a material more brittle?  *(toughness/brittleness tradeoff — known corpus gap, will return weak)*

---

## Cross-domain "bridge" questions (the strongest demo material)
These are domain-neutral by construction and should pull 4–6 domains at once — they
showcase the actual value prop better than any single-field question.

- ✅ When does gradual stress accumulation cause a sudden, irreversible failure?  *(threshold — spans nearly all domains)*
- ✅ How do small local changes amplify into system-wide consequences?  *(cascading_amplification)*
- ✅ What lets a system adapt its internal structure in response to repeated external pressure?  *(adaptive_structural_response)*
- ✅ How does a system stay stable when it's constantly perturbed?  *(feedback_controlled_stability)*
- ✅ What makes a process spread through a medium driven by a gradient or difference?  *(diffusion_mediated_transport)*

## How to run a demo with these
1. Ask the professor for their own research question first — that's the real test.
2. If it's underspecified, fall back to the ✅ question closest to their field.
3. Steer away from the ⚠️ items in a cold demo; bring them up only to discuss the
   cascade/threshold ontology boundary honestly if they ask about limits.
4. The bridge questions are the showpiece — run one to demonstrate that a single
   mechanism query returns structurally-matched papers from five unrelated fields.
