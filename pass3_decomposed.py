"""
pass3_decomposed.py — cascade-family decomposition (DESIGN + DRY-RUN ONLY)
==========================================================================

Non-destructive. Imports the live `pass3.py` as a base and overrides ONLY the
cascade taxonomy. Writes nothing to Supabase. Use `dryrun_cascade_decomp.py`
to see the before/after distribution on a sample.

WHY
---
`cascading_amplification` is the single largest family (~28% of the corpus) and
acts as a magnet: because "small change snowballs" matches almost any nonlinear
response, Pass 3 defaults to it instead of differentiating fundamentally
different dynamics. Corpus evidence (grouping the ~1,200 cascade rows by
structural_principle x domain) shows three coherent, physically distinct
sub-processes hiding inside it:

  A  networked_pathways  (~52%)  topology-driven PROPAGATION
       -> ecology, immunology, neuroscience, finance, social, epidemiology
  B  threshold_gating    (~33%)  self-reinforcing AMPLIFICATION past a gate
       -> materials, immunology, mech-eng, geophysics, chemistry
  C  load-shed principles (~9%)  CONSTRAINT-RELEASE load redistribution
       -> materials, mech-eng, geophysics  (distributed_redundancy,
          hierarchical_architecture, gradient_structure, layered_compliance)

These map directly onto the four dynamics that were being conflated:
diffusion/topology propagation, positive-feedback amplification, and
constraint-release instability — with genuine threshold *phase transitions*
(a specific critical value is reported) routed OUT to threshold_driven_failure.

THE DECOMPOSITION
-----------------
cascading_amplification  ->  three mutually-exclusive subclasses:

  1. propagation_cascade
       Spread is governed by who-connects-to-whom. Remove the topology and the
       cascade stops. No single critical value; magnitude set by connectivity.
       (was: cascade + networked_pathways)

  2. self_reinforcing_amplification
       A positive feedback loop: output feeds back as input, compounding. A
       local trigger crosses a gate and then grows because it feeds itself.
       Distinguished from threshold_driven_failure by: amplification is the
       story, not the gate; no single reported critical constant.
       (was: cascade + threshold_gating + the load-shed principles, minus true
       phase-transition papers)

A third subclass — constraint_release_instability (load redistribution after a
yield) — was designed and tested but DROPPED: a 30-paper LLM probe of its
candidate (load-shed) papers agreed 0/29; the LLM read 79% as
self_reinforcing_amplification, because a redistributed-overload chain IS a
positive-feedback mechanism. Those papers now route to subclass 2.

Plus a hard re-route in the decision rules: if the paper reports a specific
critical value AND the post-state is an abrupt irreversible regime change,
it is threshold_driven_failure, not a cascade subclass.

STRICTER SELECTION LIMITS
-------------------------
The single 0.42 cascade ceiling is replaced by three smaller per-subclass
ceilings whose sum (0.30) is below the old ceiling, so the merged class can no
longer absorb a third of the corpus by default.

TRANSITION DYNAMICS (new structural fields)
-------------------------------------------
Every cascade-subclass row now carries an explicit four-part transition record
so Pass 3 cannot compress away the mechanism:
    pre_state   – the system before the trigger
    trigger     – the initiating event
    propagation – HOW it spreads (the discriminating axis)
    post_state  – the resulting regime
These populate domain_neutral_input (= pre_state -> trigger) and
domain_neutral_output (= propagation -> post_state), so they flow into the
existing embedding columns with NO schema migration. They are ALSO returned
verbatim for the new UI anatomy strip.
"""

import json
import pass3 as base   # live module — we reuse its client, prompts, helpers


# ---------------------------------------------------------------------------
# 1. NEW FAMILY VOCABULARY
# ---------------------------------------------------------------------------
# Two subclasses. A third — constraint_release_instability — was designed and
# tested but DROPPED on evidence: a 30-paper LLM probe of the load-shed papers
# the structural router assigned to it agreed 0/29; the LLM read 79% of them as
# self_reinforcing_amplification (rivet-hole stress concentration, composite
# fatigue, fault-damage compounding are positive-feedback mechanisms, not load
# redistribution). The class was an artifact of the structural_principle axis,
# not a mechanism the model recognizes. Those papers now route by mechanism.
CASCADE_SUBCLASSES = {
    "propagation_cascade",
    "self_reinforcing_amplification",
}

# Replace the single cascade family with the three subclasses.
VALID_MECHANISM_FAMILIES = (
    base.VALID_MECHANISM_FAMILIES - {"cascading_amplification"}
) | CASCADE_SUBCLASSES

# Per-subclass selection ceilings (sum 0.30 < old single 0.42).
BASE_RATE_CEILINGS = dict(base.BASE_RATE_CEILINGS)
del BASE_RATE_CEILINGS["cascading_amplification"]
BASE_RATE_CEILINGS.update({
    "propagation_cascade":             0.16,   # corpus ~12%
    "self_reinforcing_amplification":  0.14,   # absorbs the ex-constraint-release load-shed papers
})


# ---------------------------------------------------------------------------
# 2. TRANSITION-DYNAMICS PHRASE BANK  (pre / trigger / propagation / post)
#    Keyed by (subclass, system_dynamics). Falls back to (subclass, '*').
# ---------------------------------------------------------------------------
TRANSITION_BANK = {
    # ---- propagation_cascade : topology decides reach ----
    ("propagation_cascade", "*"): dict(
        pre_state="locally stable configuration with sparse active elements",
        trigger="activation of a seed element above local participation level",
        propagation="spreads along network topology; reach set by connectivity, not a critical value",
        post_state="topology-bounded spread reaching a connectivity-limited extent",
    ),
    ("propagation_cascade", "sudden_transition"): dict(
        pre_state="subcritical network just below the percolation point",
        trigger="seed activation pushing connectivity past percolation",
        propagation="giant-component formation propagates activation across the network",
        post_state="abrupt system-spanning connected state",
    ),
    ("propagation_cascade", "stable_equilibrium"): dict(
        pre_state="connected network with bounded transmissibility",
        trigger="localized activation of a subset of nodes",
        propagation="spread along pathways damped by limited transmissibility",
        post_state="self-limiting spread settling at an endemic equilibrium",
    ),

    # ---- self_reinforcing_amplification : output feeds back as input ----
    ("self_reinforcing_amplification", "*"): dict(
        pre_state="quiescent state held below a self-excitation gate",
        trigger="local fluctuation crossing the self-excitation gate",
        propagation="positive feedback: output re-enters as input and compounds in place",
        post_state="self-sustained amplified regime",
    ),
    ("self_reinforcing_amplification", "progressive_degradation"): dict(
        pre_state="intact state with latent self-reinforcing pathway",
        trigger="initial damage opening the feedback pathway",
        propagation="each increment of damage raises the local driving force for the next",
        post_state="accelerating self-reinforcing degradation",
    ),
    ("self_reinforcing_amplification", "constrained_growth"): dict(
        pre_state="bounded state with a saturating feedback loop",
        trigger="perturbation entering the positive-feedback loop",
        propagation="self-amplification compounding against a saturating limit",
        post_state="amplified growth saturating at a carrying limit",
    ),
    # Ex-constraint-release load-shed papers land here: load redistribution after
    # a local yield is a positive-feedback overload chain (each failure raises the
    # load on the rest), which the LLM reads as self-reinforcing amplification.
    ("self_reinforcing_amplification", "sudden_transition"): dict(
        pre_state="load-bearing assembly sharing stress across elements",
        trigger="yield of the first overloaded element",
        propagation="its released load redistributes onto the rest, raising their stress and driving the next failure",
        post_state="self-accelerating overload collapse of the assembly",
    ),
}


def _transition(subclass, dynamics):
    return (TRANSITION_BANK.get((subclass, dynamics))
            or TRANSITION_BANK.get((subclass, "*")))


def phrase_pair_for_subclass(subclass, dynamics):
    """domain_neutral_input / _output built from the transition record."""
    t = _transition(subclass, dynamics)
    inp = f"{t['pre_state']}; {t['trigger']}"
    out = f"{t['propagation']}; {t['post_state']}"
    return inp, out


# ---------------------------------------------------------------------------
# 3. ROUTER — map an OLD (family, principle, dynamics, domain) row onto the new
#    taxonomy WITHOUT an LLM call. Used to re-label existing cascade rows in the
#    dry-run and to seed the migration. Deterministic and auditable.
# ---------------------------------------------------------------------------
LOAD_SHED_PRINCIPLES = {
    "distributed_redundancy", "hierarchical_architecture",
    "gradient_structure", "layered_compliance",
}

def route_existing(family, principle, dynamics, domain=None,
                   reports_critical_value=None):
    """
    Returns the new mechanism_family for a row that is currently
    cascading_amplification. Non-cascade families pass through unchanged.

    reports_critical_value: optional bool from a phase-transition heuristic;
    when True the row is re-routed OUT to threshold_driven_failure (a genuine
    phase transition, not a cascade). Left None in the structural dry-run.
    """
    if family != "cascading_amplification":
        return family

    if reports_critical_value and dynamics in ("sudden_transition",):
        return "threshold_driven_failure"

    if principle == "networked_pathways":
        return "propagation_cascade"
    # threshold_gating AND the load-shed principles (distributed_redundancy,
    # hierarchical, gradient, layered) all read as positive-feedback
    # amplification — the load-shed group was the dropped constraint_release
    # class, which the LLM reclassifies here (0/29 probe).
    return "self_reinforcing_amplification"


# ---------------------------------------------------------------------------
# 4. CLASSIFICATION PROMPT — adds the three subclasses + decision rules +
#    the explicit transition fields. Reuses base structure.
# ---------------------------------------------------------------------------
CLASSIFY_PROMPT = """You are a cross-domain mechanism abstraction classifier. Select the ontology labels that best describe the governing mechanism, then describe its transition explicitly.

The over-broad family "cascading_amplification" has been REMOVED and replaced by two mutually-exclusive subclasses. Choosing one of them requires identifying HOW the disturbance spreads.

--------------------------------------------------
CASCADE SUBCLASSES — pick by the propagation mechanism
--------------------------------------------------
propagation_cascade:
    Spread is governed by NETWORK TOPOLOGY among DISCRETE INTERACTING UNITS —
    species, nodes, agents, regions, cells — where "who connects to whom" sets
    the reach. Removing the connectivity stops the cascade; no single critical
    value governs it. (contagion, trophic cascades, neural spread,
    financial/social contagion, epidemic spread)
    HARD EXCLUSION: a disturbance moving through a CONTINUOUS medium or a
    material's microstructure (a crack, a fracture front, damage "spreading
    through" a solid) is NOT propagation_cascade — there are no discrete nodes.
    For continuous-medium damage choose self_reinforcing_amplification (if each
    increment drives the next) or threshold_driven_failure (if a critical value
    is crossed). The words "spread"/"connected" alone do NOT imply this class.

self_reinforcing_amplification:
    A POSITIVE FEEDBACK LOOP — the output re-enters as input and compounds in
    place. A local trigger crosses a self-excitation gate and then grows because
    it feeds itself. The amplification, not the gate, is the story. This is the
    default for CONTINUOUS-MEDIUM damage that accelerates (fatigue crack growth
    where each increment raises the local driving force, autocatalysis, runaway
    reactions, excitotoxic loops, self-exciting damage) AND for LOAD-REDISTRIBUTION
    overload chains, where one element yields, sheds its load onto the rest, and
    raises their stress so the next fails (fibre-bundle/composite failure,
    riveted-joint fatigue, redundant-member overload, fault-damage compounding).

--------------------------------------------------
RE-ROUTE OUT OF CASCADE
--------------------------------------------------
If the paper reports a SPECIFIC critical value (fracture toughness, fatigue
limit, percolation threshold as a measured constant, yield stress) AND the
outcome is an abrupt irreversible regime change with no further amplification,
choose threshold_driven_failure instead of any cascade subclass.

If a quantity simply spreads down a concentration/pressure GRADIENT through a
medium (no network topology, no feedback, no load transfer), choose
diffusion_mediated_transport.

--------------------------------------------------
OTHER FAMILIES (unchanged definitions)
--------------------------------------------------
oscillatory_equilibrium: oscillation IS the primary behavior.
network_propagation: behavior propagates through a network where topology
    determines outcome AND the substrate is the network itself rather than a
    spreading disturbance (use propagation_cascade for a spreading disturbance).
feedback_controlled_stability: NEGATIVE feedback maintaining a setpoint.
diffusion_mediated_transport: spread down a gradient through a medium.
hierarchical_load_distribution: load shared across 2+ structural scales (no
    cascade / no progressive failure).
adaptive_structural_response: system remodels its configuration over time.
energy_dissipation_under_constraint: energy absorbed and converted in place.
resource_constrained_optimization: system optimizes under scarce resources.
threshold_driven_failure: abrupt irreversible change at a reported critical value.

--------------------------------------------------
SYSTEM DYNAMICS (one)
--------------------------------------------------
progressive_degradation | sudden_transition | stable_equilibrium | adaptive_remodeling | cyclic_recovery | constrained_growth | elastic_recovery

--------------------------------------------------
STRUCTURAL PRINCIPLE (one)
--------------------------------------------------
hierarchical_architecture | distributed_redundancy | threshold_gating | gradient_structure | networked_pathways | layered_compliance | anisotropic_alignment

--------------------------------------------------
INPUT
--------------------------------------------------
Causal summary: {causal_summary}
Canonical sentence: {canonical_sentence}
Mechanism reasoning: {reasoning_mechanisms}
Constraint reasoning: {reasoning_constraints}

--------------------------------------------------
RETURN FORMAT — JSON only, no markdown
--------------------------------------------------
For a cascade subclass you MUST fill the four transition fields with short,
domain-neutral phrases. For any other family the four transition fields may be
empty strings.
{
  "mechanism_family": "one from the full list",
  "system_dynamics": "one from list",
  "structural_principle": "one from list",
  "pre_state": "system before the trigger",
  "trigger": "the initiating event",
  "propagation": "HOW the disturbance spreads (the discriminating axis)",
  "post_state": "the resulting regime"
}"""


def is_valid_ontology(data):
    return (
        isinstance(data, dict)
        and data.get("mechanism_family") in VALID_MECHANISM_FAMILIES
        and data.get("system_dynamics") in base.VALID_SYSTEM_DYNAMICS
        and data.get("structural_principle") in base.VALID_STRUCTURAL_PRINCIPLES
    )


def classify_one(row, temperature=0.1):
    """LLM classify a single pass_2 row under the NEW taxonomy. No DB writes."""
    def safe(v):
        return str(v).replace("{", "(").replace("}", ")")
    prompt = (CLASSIFY_PROMPT
              .replace("{causal_summary}", safe(row.get("causal_summary", "none")))
              .replace("{canonical_sentence}", safe(row.get("canonical_sentence", "none")))
              .replace("{reasoning_mechanisms}", safe(row.get("reasoning_mechanisms", "none")))
              .replace("{reasoning_constraints}", safe(row.get("reasoning_constraints", "none"))))
    def _ask(temp):
        resp = base.client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=temp,
        )
        try:
            return json.loads(base.clean_json(resp.choices[0].message.content))
        except Exception:
            return None

    data = _ask(temperature)
    if not is_valid_ontology(data):
        # one retry at temp 0.0 (mirrors pass3.process_paper) before giving up
        data = _ask(0.0)
        if not is_valid_ontology(data):
            return None

    fam, dyn = data["mechanism_family"], data["system_dynamics"]
    if fam in CASCADE_SUBCLASSES:
        # CRITICAL: the EMBEDDED fields (domain_neutral_input/output ->
        # canonical_sentence_p3) MUST stay domain-neutral — that is what makes P3
        # the cross-domain signal (ARCHITECTURE.md §3/§7). So we embed the STATIC
        # TRANSITION_BANK phrases, NOT the LLM's pre/trigger/prop/post (which carry
        # domain tokens like 'piscivores'/'IL-1β' and pollute the P3 vector).
        # The LLM's rich transition text is kept on the data dict for display only
        # (pre_state/trigger/propagation/post_state) and is NOT embedded.
        t = _transition(fam, dyn)
        for k in ("pre_state", "trigger", "propagation", "post_state"):
            if not data.get(k):
                data[k] = t[k]
        data["domain_neutral_input"], data["domain_neutral_output"] = \
            phrase_pair_for_subclass(fam, dyn)
    else:
        inp, out = base.get_phrase_pair(fam, data["structural_principle"], dyn,
                                        domain=row.get("domain"))
        data["domain_neutral_input"], data["domain_neutral_output"] = inp, out
        data.setdefault("pre_state", "")
        data.setdefault("trigger", "")
        data.setdefault("propagation", "")
        data.setdefault("post_state", "")
    data["canonical_sentence_p3"] = base.build_canonical_sentence_p3(data)
    return data


if __name__ == "__main__":
    # quick self-check of the deterministic router on the observed corpus combos
    samples = [
        ("cascading_amplification", "networked_pathways", "progressive_degradation"),
        ("cascading_amplification", "threshold_gating", "progressive_degradation"),
        ("cascading_amplification", "distributed_redundancy", "progressive_degradation"),
        ("cascading_amplification", "gradient_structure", "progressive_degradation"),
        ("threshold_driven_failure", "threshold_gating", "sudden_transition"),
    ]
    for fam, pr, dy in samples:
        print(f"{fam:30s} {pr:22s} {dy:22s} -> {route_existing(fam, pr, dy)}")
