import os
import json
import time
import sys
from collections import Counter
from supabase import create_client
from dotenv import load_dotenv
from openai import OpenAI
from deepseek_cost import CostMeter

load_dotenv()

supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_SERVICE_KEY")
)

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
    timeout=60.0,
    max_retries=2
)

# Measured cache-aware cost across ALL pass_3 DeepSeek calls (classify + retry).
cost_meter = CostMeter()

# --------------------------------------------------
# ONTOLOGY
# --------------------------------------------------

VALID_MECHANISM_FAMILIES = {
    "hierarchical_load_distribution", "threshold_driven_failure",
    "adaptive_structural_response", "diffusion_mediated_transport",
    "energy_dissipation_under_constraint", "feedback_controlled_stability",
    "resource_constrained_optimization", "cascading_amplification",
    "oscillatory_equilibrium", "network_propagation"
}
VALID_SYSTEM_DYNAMICS = {
    "progressive_degradation", "sudden_transition", "stable_equilibrium",
    "adaptive_remodeling", "cyclic_recovery", "constrained_growth", "elastic_recovery"
}
VALID_STRUCTURAL_PRINCIPLES = {
    "hierarchical_architecture", "distributed_redundancy", "threshold_gating",
    "gradient_structure", "networked_pathways", "layered_compliance", "anisotropic_alignment"
}

# --------------------------------------------------
# DETERMINISTIC PHRASE MAP
#
# Core architectural change per external critique:
# LLM selects ONLY the 3 ontology labels.
# Python deterministically maps those labels to
# canonical phrases — no LLM generation, no snapping,
# no consistency check needed for phrase selection.
#
# This eliminates:
# - Phrase variance from LLM generation at temperature 0.1
# - CHECK_PROMPT and NORMALIZE_PROMPT API calls
# - validate_or_snap() heuristic
#
# The map is built from the actual corpus distribution
# (queried from pass_3 table). Keys are
# (mechanism_family, structural_principle, system_dynamics).
# Values are (domain_neutral_input, domain_neutral_output).
#
# Priority rules for phrase selection:
# 1. Mechanism family defines the output phrase cluster
# 2. System dynamics refines input/output selection
# 3. Structural principle provides secondary refinement
#
# Where the existing corpus has clear dominant combinations,
# those are used. Where variance was high (indicating
# genuine semantic diversity), the most semantically
# accurate phrase pair is selected.
# --------------------------------------------------

# Input phrase constants
INP_STRESS_THRESHOLD    = "localized stress concentration exceeding threshold"
INP_PERTURBATION        = "perturbation exceeding system recovery threshold"
INP_CYCLIC              = "cyclic stress below failure threshold"
INP_PROGRESSIVE         = "progressive load accumulation at interfaces"
INP_COMPRESSIVE         = "sustained compressive force on structured geometry"
INP_DEFORMATION         = "localized deformation under boundary constraint"
INP_OSCILLATING         = "oscillating tensile force on aligned pathways"
INP_DIFFUSE             = "diffuse load across networked pathways"
INP_GRADIENT            = "gradient force across structural levels"
INP_RESOURCE_DEPLETION  = "sustained resource depletion across networked populations"
INP_CASCADING_REMOVAL   = "cascading removal of structural network nodes"
INP_TROPHIC             = "small perturbation amplifies progressively through interconnected pathways"  # was "progressive stress accumulation across trophic levels" — "trophic" is a BANNED_DOMAIN_WORD; cleaned at source so new ingests don't reintroduce the leak (the pass3_rephrase rephrase only patched pre-existing rows)
INP_SUDDEN              = "sudden force exceeding structural capacity"
INP_REPEATED_LAYERED    = "repeated distributed load across layered structure"

# adaptive_structural_response domain-differentiated phrases
# These replace the collapsed (INP_PROGRESSIVE, OUT_NETWORK_REORG) fallback
# that was making psycholinguistics, neuroscience, and structural papers
# indistinguishable in the embedding space.
INP_EXPOSURE_DRIVEN     = "repeated exposure driving statistical pattern integration"
INP_ACTIVITY_DRIVEN     = "repeated activation strengthening internal connection weights"
INP_MECHANICAL_LOAD     = "progressive mechanical demand driving material property reorganization"
INP_SIGNAL_THRESHOLD    = "cumulative signal input crossing adaptive response threshold"
INP_ENVIRONMENTAL       = "sustained environmental pressure selecting structural configuration"

OUT_REPRESENTATIONAL    = "convergence of internal representation toward input distribution"
OUT_SYNAPTIC_STRENGTH   = "progressive strengthening of connection pathways through use"
OUT_STIFFNESS_CHANGE    = "load-driven reorganization of internal material architecture"
OUT_PHENOTYPE_SHIFT     = "adaptive reconfiguration of functional response profile"
OUT_MORPHOLOGICAL       = "selection-driven structural reconfiguration toward adaptive form"

# Output phrase constants
OUT_ABRUPT_THRESHOLD    = "abrupt irreversible transition beyond critical threshold"
OUT_FAILURE_PROPAGATION = "localized failure propagation through structure"
OUT_STRUCTURAL_DISC     = "sudden structural discontinuity"
OUT_PROG_DAMAGE         = "progressive damage accumulation at interfaces"
OUT_CRACK_ARREST        = "crack propagation arrest at structural boundary"
OUT_DELAYED_FAILURE     = "delayed failure onset through load redistribution"
OUT_IRREVERSIBLE_RECONF = "irreversible structural reconfiguration"
OUT_CYCLIC_DAMAGE       = "cyclic damage accumulation without failure"
OUT_STABLE_LOAD         = "stable load-bearing under repeated stress"
OUT_ENERGY_ABSORPTION   = "energy absorption without structural change"
OUT_LOAD_REDISTRIBUTION = "load redistribution across structural interfaces"
OUT_NETWORK_REORG       = "system-level reorganization through network pathways"
OUT_THRESHOLD_TRANSITION= "threshold-driven state transition in population structure"
OUT_PROG_REGULATORY_LOSS= "progressive loss of system regulatory capacity"
OUT_STABLE_EQUILIBRIUM  = "stable dynamic equilibrium under perturbation"

# ── cascading_amplification — family-private namespace (phrase hygiene 2026-06-11)
# Non-structural cascade papers (chemistry autocatalysis, social/finance
# contagion) previously inherited shared phrase magnets — INP_PERTURBATION
# (the threshold phrase, 4 families) and INP_PROGRESSIVE (materials, 4 families)
# — which collided with the threshold (G1) and hierarchical-load (B) queries.
# These constants keep cascade in an amplification-only vocabulary with NO
# 'threshold' / 'load' / 'structure' tokens, so the canonical_sentence_p3 vector
# stops matching those queries. Applied via the domain-aware override in
# get_phrase_pair() so STRUCTURAL-domain cascade (e.g. fatigue-crack growth) is
# left on its existing materials wording — protects the crack / A1 winner.
INP_CASCADE             = "small local perturbation amplifying as it propagates through coupled pathways"
INP_CASCADE_PROGRESSIVE = "self-reinforcing amplification compounding through coupled pathways"
INP_CASCADE_SUDDEN      = "local trigger amplifying into an abrupt system-wide cascade"
OUT_CASCADE_SPREAD      = "amplified disruption propagating across coupled elements"
OUT_CASCADE_COLLAPSE    = "runaway amplification driving system-wide collapse"

PHRASE_MAP = {
    # ── threshold_driven_failure ──────────────────────────────────────────
    # Unified output: all threshold papers get OUT_ABRUPT_THRESHOLD
    # Input varies by dynamics and structural principle to preserve
    # meaningful differentiation within the family.
    ("threshold_driven_failure", "threshold_gating", "sudden_transition"):
        (INP_PERTURBATION, OUT_ABRUPT_THRESHOLD),
    ("threshold_driven_failure", "threshold_gating", "progressive_degradation"):
        (INP_CYCLIC, OUT_ABRUPT_THRESHOLD),
    ("threshold_driven_failure", "threshold_gating", "stable_equilibrium"):
        (INP_CYCLIC, OUT_STABLE_LOAD),
    ("threshold_driven_failure", "threshold_gating", "constrained_growth"):
        (INP_STRESS_THRESHOLD, OUT_ABRUPT_THRESHOLD),
    ("threshold_driven_failure", "threshold_gating", "adaptive_remodeling"):
        (INP_PERTURBATION, OUT_ABRUPT_THRESHOLD),
    ("threshold_driven_failure", "threshold_gating", "elastic_recovery"):
        (INP_CYCLIC, OUT_STABLE_LOAD),
    ("threshold_driven_failure", "threshold_gating", "cyclic_recovery"):
        (INP_CYCLIC, OUT_STABLE_LOAD),
    ("threshold_driven_failure", "gradient_structure", "progressive_degradation"):
        (INP_PROGRESSIVE, OUT_PROG_DAMAGE),
    ("threshold_driven_failure", "gradient_structure", "sudden_transition"):
        (INP_STRESS_THRESHOLD, OUT_ABRUPT_THRESHOLD),
    ("threshold_driven_failure", "distributed_redundancy", "progressive_degradation"):
        (INP_PROGRESSIVE, OUT_PROG_DAMAGE),
    ("threshold_driven_failure", "distributed_redundancy", "stable_equilibrium"):
        (INP_CYCLIC, OUT_STABLE_LOAD),
    ("threshold_driven_failure", "networked_pathways", "progressive_degradation"):
        (INP_RESOURCE_DEPLETION, OUT_PROG_REGULATORY_LOSS),
    ("threshold_driven_failure", "hierarchical_architecture", "progressive_degradation"):
        (INP_PROGRESSIVE, OUT_PROG_DAMAGE),
    ("threshold_driven_failure", "layered_compliance", "progressive_degradation"):
        (INP_CYCLIC, OUT_PROG_DAMAGE),
    ("threshold_driven_failure", "anisotropic_alignment", "sudden_transition"):
        (INP_STRESS_THRESHOLD, OUT_ABRUPT_THRESHOLD),

    # ── cascading_amplification ───────────────────────────────────────────
    ("cascading_amplification", "networked_pathways", "progressive_degradation"):
        (INP_PROGRESSIVE, OUT_NETWORK_REORG),
    ("cascading_amplification", "threshold_gating", "progressive_degradation"):
        (INP_PROGRESSIVE, OUT_FAILURE_PROPAGATION),
    ("cascading_amplification", "threshold_gating", "sudden_transition"):
        (INP_PERTURBATION, OUT_NETWORK_REORG),
    ("cascading_amplification", "threshold_gating", "stable_equilibrium"):
        (INP_PROGRESSIVE, OUT_STABLE_EQUILIBRIUM),
    ("cascading_amplification", "threshold_gating", "constrained_growth"):
        (INP_PERTURBATION, OUT_NETWORK_REORG),
    ("cascading_amplification", "networked_pathways", "sudden_transition"):
        (INP_CASCADING_REMOVAL, OUT_NETWORK_REORG),
    ("cascading_amplification", "networked_pathways", "stable_equilibrium"):
        (INP_PROGRESSIVE, OUT_NETWORK_REORG),
    ("cascading_amplification", "networked_pathways", "constrained_growth"):
        (INP_RESOURCE_DEPLETION, OUT_NETWORK_REORG),
    ("cascading_amplification", "distributed_redundancy", "progressive_degradation"):
        (INP_CYCLIC, OUT_PROG_DAMAGE),
    ("cascading_amplification", "hierarchical_architecture", "progressive_degradation"):
        (INP_PROGRESSIVE, OUT_PROG_DAMAGE),
    ("cascading_amplification", "gradient_structure", "progressive_degradation"):
        (INP_TROPHIC, OUT_PROG_DAMAGE),
    ("cascading_amplification", "layered_compliance", "progressive_degradation"):
        (INP_CYCLIC, OUT_CRACK_ARREST),

    # ── adaptive_structural_response ─────────────────────────────────────
    #
    # REVISED: Domain-differentiated phrase pairs based on actual corpus
    # distribution (queried from pass_3 + papers tables, 5265 papers).
    #
    # Problem: previous version mapped all 760 ASR papers to 2-3 phrase
    # pairs, making psycholinguistics, neuroscience, and structural papers
    # indistinguishable in the embedding space.
    #
    # Fix: phrase pairs now reflect the ACTUAL content cluster per
    # (structural_principle, system_dynamics) combination:
    #
    # gradient_structure + adaptive_remodeling → COGNITIVE/LINGUISTIC
    #   (psycholinguistics 88 papers: language exposure, representational shift)
    #
    # layered_compliance + adaptive_remodeling → NEURAL PLASTICITY
    #   (neuroscience 56, psycholinguistics 71: activity-driven synaptic change)
    #
    # networked_pathways + adaptive_remodeling → NEURAL NETWORK
    #   (neuroscience 47: connectivity-level plasticity)
    #
    # threshold_gating + adaptive_remodeling → IMMUNOLOGICAL/SIGNALING
    #   (immunology 7, neuroscience 23: threshold-triggered phenotype shift)
    #
    # threshold_gating + stable_equilibrium → IMMUNOLOGICAL HOMEOSTASIS
    #   (immunology 8: stable functional adaptation)
    #
    # layered_compliance + stable_equilibrium → STRUCTURAL/MECHANICAL
    #   (mechanical_engineering 6, materials_science 3: load-bearing stability)
    #
    # layered_compliance + elastic_recovery → MATERIAL ELASTIC ADAPTATION
    #   (materials_science 5: elastic structural response)
    #
    # layered_compliance + constrained_growth → MATERIAL CONSTRAINED REMODEL
    #   (materials_science 5: constrained material reorganization)
    #
    # gradient_structure + progressive_degradation → COGNITIVE DECLINE/LOSS
    #   (psycholinguistics 8, neuroscience 8: degradation of learned structure)
    #
    # distributed_redundancy + adaptive_remodeling → NETWORK REDUNDANCY
    #   (neuroscience 25: distributed plasticity across redundant pathways)
    #
    # -- COGNITIVE/LINGUISTIC cluster (gradient_structure dominant) --
    ("adaptive_structural_response", "gradient_structure", "adaptive_remodeling"):
        (INP_EXPOSURE_DRIVEN, OUT_REPRESENTATIONAL),
    ("adaptive_structural_response", "gradient_structure", "constrained_growth"):
        (INP_EXPOSURE_DRIVEN, OUT_REPRESENTATIONAL),
    ("adaptive_structural_response", "gradient_structure", "stable_equilibrium"):
        (INP_EXPOSURE_DRIVEN, OUT_REPRESENTATIONAL),
    ("adaptive_structural_response", "gradient_structure", "progressive_degradation"):
        (INP_EXPOSURE_DRIVEN, OUT_PROG_REGULATORY_LOSS),
    ("adaptive_structural_response", "gradient_structure", "elastic_recovery"):
        (INP_EXPOSURE_DRIVEN, OUT_REPRESENTATIONAL),
    ("adaptive_structural_response", "hierarchical_architecture", "adaptive_remodeling"):
        (INP_EXPOSURE_DRIVEN, OUT_REPRESENTATIONAL),
    ("adaptive_structural_response", "hierarchical_architecture", "stable_equilibrium"):
        (INP_EXPOSURE_DRIVEN, OUT_REPRESENTATIONAL),
    ("adaptive_structural_response", "hierarchical_architecture", "cyclic_recovery"):
        (INP_EXPOSURE_DRIVEN, OUT_REPRESENTATIONAL),

    # -- NEURAL PLASTICITY cluster (layered_compliance + networked_pathways) --
    ("adaptive_structural_response", "layered_compliance", "adaptive_remodeling"):
        (INP_ACTIVITY_DRIVEN, OUT_SYNAPTIC_STRENGTH),
    ("adaptive_structural_response", "layered_compliance", "constrained_growth"):
        (INP_ACTIVITY_DRIVEN, OUT_SYNAPTIC_STRENGTH),
    ("adaptive_structural_response", "layered_compliance", "progressive_degradation"):
        (INP_ACTIVITY_DRIVEN, OUT_PROG_REGULATORY_LOSS),
    ("adaptive_structural_response", "networked_pathways", "adaptive_remodeling"):
        (INP_ACTIVITY_DRIVEN, OUT_SYNAPTIC_STRENGTH),
    ("adaptive_structural_response", "networked_pathways", "progressive_degradation"):
        (INP_ACTIVITY_DRIVEN, OUT_PROG_REGULATORY_LOSS),
    ("adaptive_structural_response", "distributed_redundancy", "adaptive_remodeling"):
        (INP_ACTIVITY_DRIVEN, OUT_SYNAPTIC_STRENGTH),
    ("adaptive_structural_response", "distributed_redundancy", "progressive_degradation"):
        (INP_ACTIVITY_DRIVEN, OUT_PROG_REGULATORY_LOSS),

    # -- STRUCTURAL/MECHANICAL cluster (layered_compliance stable/elastic) --
    ("adaptive_structural_response", "layered_compliance", "stable_equilibrium"):
        (INP_MECHANICAL_LOAD, OUT_STIFFNESS_CHANGE),
    ("adaptive_structural_response", "layered_compliance", "elastic_recovery"):
        (INP_MECHANICAL_LOAD, OUT_STIFFNESS_CHANGE),
    ("adaptive_structural_response", "anisotropic_alignment", "adaptive_remodeling"):
        (INP_MECHANICAL_LOAD, OUT_STIFFNESS_CHANGE),
    ("adaptive_structural_response", "anisotropic_alignment", "stable_equilibrium"):
        (INP_MECHANICAL_LOAD, OUT_STIFFNESS_CHANGE),
    ("adaptive_structural_response", "anisotropic_alignment", "elastic_recovery"):
        (INP_MECHANICAL_LOAD, OUT_STIFFNESS_CHANGE),
    ("adaptive_structural_response", "anisotropic_alignment", "constrained_growth"):
        (INP_MECHANICAL_LOAD, OUT_STIFFNESS_CHANGE),
    ("adaptive_structural_response", "distributed_redundancy", "stable_equilibrium"):
        (INP_MECHANICAL_LOAD, OUT_STIFFNESS_CHANGE),

    # -- IMMUNOLOGICAL/SIGNALING cluster (threshold_gating) --
    ("adaptive_structural_response", "threshold_gating", "adaptive_remodeling"):
        (INP_SIGNAL_THRESHOLD, OUT_PHENOTYPE_SHIFT),
    ("adaptive_structural_response", "threshold_gating", "stable_equilibrium"):
        (INP_SIGNAL_THRESHOLD, OUT_PHENOTYPE_SHIFT),
    ("adaptive_structural_response", "threshold_gating", "constrained_growth"):
        (INP_SIGNAL_THRESHOLD, OUT_PHENOTYPE_SHIFT),
    ("adaptive_structural_response", "threshold_gating", "progressive_degradation"):
        (INP_SIGNAL_THRESHOLD, OUT_PROG_REGULATORY_LOSS),
    ("adaptive_structural_response", "threshold_gating", "elastic_recovery"):
        (INP_SIGNAL_THRESHOLD, OUT_PHENOTYPE_SHIFT),
    ("adaptive_structural_response", "networked_pathways", "stable_equilibrium"):
        (INP_SIGNAL_THRESHOLD, OUT_PHENOTYPE_SHIFT),
    ("adaptive_structural_response", "networked_pathways", "elastic_recovery"):
        (INP_SIGNAL_THRESHOLD, OUT_PHENOTYPE_SHIFT),

    # -- ECOLOGICAL cluster (environmental pressure / selection) --
    ("adaptive_structural_response", "networked_pathways", "constrained_growth"):
        (INP_ENVIRONMENTAL, OUT_MORPHOLOGICAL),

    # ── energy_dissipation_under_constraint ───────────────────────────────
    ("energy_dissipation_under_constraint", "threshold_gating", "constrained_growth"):
        (INP_DEFORMATION, OUT_ENERGY_ABSORPTION),
    ("energy_dissipation_under_constraint", "threshold_gating", "stable_equilibrium"):
        (INP_DEFORMATION, OUT_STABLE_LOAD),
    ("energy_dissipation_under_constraint", "threshold_gating", "progressive_degradation"):
        (INP_DEFORMATION, OUT_PROG_DAMAGE),
    ("energy_dissipation_under_constraint", "threshold_gating", "sudden_transition"):
        (INP_DEFORMATION, OUT_STRUCTURAL_DISC),
    ("energy_dissipation_under_constraint", "threshold_gating", "elastic_recovery"):
        (INP_DEFORMATION, OUT_ENERGY_ABSORPTION),
    ("energy_dissipation_under_constraint", "layered_compliance", "constrained_growth"):
        (INP_DEFORMATION, OUT_ENERGY_ABSORPTION),
    ("energy_dissipation_under_constraint", "layered_compliance", "stable_equilibrium"):
        (INP_DEFORMATION, OUT_STABLE_LOAD),
    ("energy_dissipation_under_constraint", "layered_compliance", "progressive_degradation"):
        (INP_DEFORMATION, OUT_ENERGY_ABSORPTION),
    ("energy_dissipation_under_constraint", "layered_compliance", "sudden_transition"):
        (INP_DEFORMATION, OUT_STRUCTURAL_DISC),
    ("energy_dissipation_under_constraint", "layered_compliance", "elastic_recovery"):
        (INP_DEFORMATION, OUT_ENERGY_ABSORPTION),
    ("energy_dissipation_under_constraint", "layered_compliance", "cyclic_recovery"):
        (INP_CYCLIC, OUT_STABLE_LOAD),
    ("energy_dissipation_under_constraint", "distributed_redundancy", "stable_equilibrium"):
        (INP_CYCLIC, OUT_STABLE_LOAD),
    ("energy_dissipation_under_constraint", "distributed_redundancy", "progressive_degradation"):
        (INP_DEFORMATION, OUT_PROG_DAMAGE),
    ("energy_dissipation_under_constraint", "distributed_redundancy", "constrained_growth"):
        (INP_DEFORMATION, OUT_ENERGY_ABSORPTION),
    ("energy_dissipation_under_constraint", "gradient_structure", "constrained_growth"):
        (INP_DEFORMATION, OUT_ENERGY_ABSORPTION),
    ("energy_dissipation_under_constraint", "gradient_structure", "stable_equilibrium"):
        (INP_DEFORMATION, OUT_ENERGY_ABSORPTION),
    ("energy_dissipation_under_constraint", "gradient_structure", "progressive_degradation"):
        (INP_CYCLIC, OUT_PROG_DAMAGE),
    ("energy_dissipation_under_constraint", "anisotropic_alignment", "stable_equilibrium"):
        (INP_DEFORMATION, OUT_STABLE_LOAD),
    ("energy_dissipation_under_constraint", "anisotropic_alignment", "constrained_growth"):
        (INP_DEFORMATION, OUT_IRREVERSIBLE_RECONF),
    ("energy_dissipation_under_constraint", "anisotropic_alignment", "progressive_degradation"):
        (INP_STRESS_THRESHOLD, OUT_FAILURE_PROPAGATION),
    ("energy_dissipation_under_constraint", "anisotropic_alignment", "sudden_transition"):
        (INP_DEFORMATION, OUT_STRUCTURAL_DISC),
    ("energy_dissipation_under_constraint", "networked_pathways", "constrained_growth"):
        (INP_DEFORMATION, OUT_ENERGY_ABSORPTION),
    ("energy_dissipation_under_constraint", "networked_pathways", "stable_equilibrium"):
        (INP_COMPRESSIVE, OUT_STABLE_LOAD),
    ("energy_dissipation_under_constraint", "networked_pathways", "progressive_degradation"):
        (INP_DEFORMATION, OUT_ENERGY_ABSORPTION),
    ("energy_dissipation_under_constraint", "hierarchical_architecture", "constrained_growth"):
        (INP_DEFORMATION, OUT_ENERGY_ABSORPTION),
    ("energy_dissipation_under_constraint", "hierarchical_architecture", "stable_equilibrium"):
        (INP_COMPRESSIVE, OUT_STABLE_LOAD),
    ("energy_dissipation_under_constraint", "hierarchical_architecture", "progressive_degradation"):
        (INP_CYCLIC, OUT_PROG_DAMAGE),

    # ── feedback_controlled_stability ─────────────────────────────────────
    ("feedback_controlled_stability", "networked_pathways", "stable_equilibrium"):
        (INP_PERTURBATION, OUT_STABLE_EQUILIBRIUM),
    ("feedback_controlled_stability", "networked_pathways", "adaptive_remodeling"):
        (INP_RESOURCE_DEPLETION, OUT_NETWORK_REORG),
    ("feedback_controlled_stability", "threshold_gating", "sudden_transition"):
        (INP_PERTURBATION, OUT_THRESHOLD_TRANSITION),
    ("feedback_controlled_stability", "networked_pathways", "progressive_degradation"):
        (INP_RESOURCE_DEPLETION, OUT_PROG_REGULATORY_LOSS),
    ("feedback_controlled_stability", "networked_pathways", "cyclic_recovery"):
        (INP_PERTURBATION, OUT_STABLE_EQUILIBRIUM),
    ("feedback_controlled_stability", "networked_pathways", "constrained_growth"):
        (INP_PERTURBATION, OUT_STABLE_EQUILIBRIUM),
    ("feedback_controlled_stability", "networked_pathways", "stable_equilibrium"):
        (INP_RESOURCE_DEPLETION, OUT_STABLE_EQUILIBRIUM),
    ("feedback_controlled_stability", "networked_pathways", "adaptive_remodeling"):
        (INP_RESOURCE_DEPLETION, OUT_NETWORK_REORG),
    ("feedback_controlled_stability", "networked_pathways", "progressive_degradation"):
        (INP_RESOURCE_DEPLETION, OUT_PROG_REGULATORY_LOSS),
    ("feedback_controlled_stability", "networked_pathways", "cyclic_recovery"):
        (INP_REPEATED_LAYERED, OUT_STABLE_LOAD),
    ("feedback_controlled_stability", "distributed_redundancy", "stable_equilibrium"):
        (INP_RESOURCE_DEPLETION, OUT_STABLE_EQUILIBRIUM),
    ("feedback_controlled_stability", "distributed_redundancy", "adaptive_remodeling"):
        (INP_RESOURCE_DEPLETION, OUT_NETWORK_REORG),
    ("feedback_controlled_stability", "hierarchical_architecture", "stable_equilibrium"):
        (INP_RESOURCE_DEPLETION, OUT_STABLE_EQUILIBRIUM),

    # ── network_propagation ───────────────────────────────────────────────
    ("network_propagation", "networked_pathways", "stable_equilibrium"):
        (INP_DIFFUSE, OUT_NETWORK_REORG),
    ("network_propagation", "networked_pathways", "adaptive_remodeling"):
        (INP_DIFFUSE, OUT_NETWORK_REORG),
    ("network_propagation", "networked_pathways", "progressive_degradation"):
        (INP_RESOURCE_DEPLETION, OUT_PROG_REGULATORY_LOSS),
    ("network_propagation", "networked_pathways", "sudden_transition"):
        (INP_CASCADING_REMOVAL, OUT_NETWORK_REORG),
    ("network_propagation", "networked_pathways", "constrained_growth"):
        (INP_RESOURCE_DEPLETION, OUT_NETWORK_REORG),
    ("network_propagation", "distributed_redundancy", "stable_equilibrium"):
        (INP_DIFFUSE, OUT_STABLE_EQUILIBRIUM),
    ("network_propagation", "distributed_redundancy", "progressive_degradation"):
        (INP_RESOURCE_DEPLETION, OUT_PROG_REGULATORY_LOSS),
    ("network_propagation", "threshold_gating", "stable_equilibrium"):
        (INP_DIFFUSE, OUT_NETWORK_REORG),
    ("network_propagation", "threshold_gating", "progressive_degradation"):
        (INP_RESOURCE_DEPLETION, OUT_PROG_REGULATORY_LOSS),
    ("network_propagation", "hierarchical_architecture", "constrained_growth"):
        (INP_RESOURCE_DEPLETION, OUT_NETWORK_REORG),
    ("network_propagation", "hierarchical_architecture", "progressive_degradation"):
        (INP_RESOURCE_DEPLETION, OUT_PROG_REGULATORY_LOSS),
    ("network_propagation", "gradient_structure", "stable_equilibrium"):
        (INP_RESOURCE_DEPLETION, OUT_NETWORK_REORG),

    # ── resource_constrained_optimization ────────────────────────────────
    ("resource_constrained_optimization", "threshold_gating", "constrained_growth"):
        (INP_RESOURCE_DEPLETION, OUT_NETWORK_REORG),
    ("resource_constrained_optimization", "threshold_gating", "adaptive_remodeling"):
        (INP_RESOURCE_DEPLETION, OUT_NETWORK_REORG),
    ("resource_constrained_optimization", "threshold_gating", "stable_equilibrium"):
        (INP_RESOURCE_DEPLETION, OUT_STABLE_EQUILIBRIUM),
    ("resource_constrained_optimization", "threshold_gating", "progressive_degradation"):
        (INP_RESOURCE_DEPLETION, OUT_PROG_REGULATORY_LOSS),
    ("resource_constrained_optimization", "distributed_redundancy", "constrained_growth"):
        (INP_RESOURCE_DEPLETION, OUT_NETWORK_REORG),
    ("resource_constrained_optimization", "distributed_redundancy", "adaptive_remodeling"):
        (INP_RESOURCE_DEPLETION, OUT_NETWORK_REORG),
    ("resource_constrained_optimization", "distributed_redundancy", "stable_equilibrium"):
        (INP_RESOURCE_DEPLETION, OUT_STABLE_EQUILIBRIUM),
    ("resource_constrained_optimization", "distributed_redundancy", "progressive_degradation"):
        (INP_RESOURCE_DEPLETION, OUT_PROG_REGULATORY_LOSS),
    ("resource_constrained_optimization", "networked_pathways", "adaptive_remodeling"):
        (INP_RESOURCE_DEPLETION, OUT_NETWORK_REORG),
    ("resource_constrained_optimization", "networked_pathways", "stable_equilibrium"):
        (INP_RESOURCE_DEPLETION, OUT_STABLE_EQUILIBRIUM),
    ("resource_constrained_optimization", "networked_pathways", "constrained_growth"):
        (INP_RESOURCE_DEPLETION, OUT_NETWORK_REORG),
    ("resource_constrained_optimization", "gradient_structure", "progressive_degradation"):
        (INP_RESOURCE_DEPLETION, OUT_PROG_REGULATORY_LOSS),
    ("resource_constrained_optimization", "gradient_structure", "adaptive_remodeling"):
        (INP_RESOURCE_DEPLETION, OUT_NETWORK_REORG),
    ("resource_constrained_optimization", "gradient_structure", "constrained_growth"):
        (INP_RESOURCE_DEPLETION, OUT_STABLE_EQUILIBRIUM),
    ("resource_constrained_optimization", "hierarchical_architecture", "adaptive_remodeling"):
        (INP_RESOURCE_DEPLETION, OUT_NETWORK_REORG),
    ("resource_constrained_optimization", "hierarchical_architecture", "constrained_growth"):
        (INP_RESOURCE_DEPLETION, OUT_NETWORK_REORG),
    ("resource_constrained_optimization", "hierarchical_architecture", "stable_equilibrium"):
        (INP_RESOURCE_DEPLETION, OUT_STABLE_EQUILIBRIUM),

    # ── hierarchical_load_distribution ───────────────────────────────────
    # All entries use INP_REPEATED_LAYERED as input phrase.
    # This is the most semantically distinctive input for hierarchical load —
    # it doesn't overlap with cascading_amplification (INP_PROGRESSIVE) or
    # threshold_driven_failure (INP_STRESS_THRESHOLD), which were causing
    # hierarchical papers to bleed into unrelated query results.
    ("hierarchical_load_distribution", "hierarchical_architecture", "progressive_degradation"):
        (INP_REPEATED_LAYERED, OUT_LOAD_REDISTRIBUTION),
    ("hierarchical_load_distribution", "hierarchical_architecture", "stable_equilibrium"):
        (INP_REPEATED_LAYERED, OUT_CRACK_ARREST),
    ("hierarchical_load_distribution", "hierarchical_architecture", "constrained_growth"):
        (INP_REPEATED_LAYERED, OUT_LOAD_REDISTRIBUTION),
    ("hierarchical_load_distribution", "hierarchical_architecture", "adaptive_remodeling"):
        (INP_REPEATED_LAYERED, OUT_LOAD_REDISTRIBUTION),
    ("hierarchical_load_distribution", "hierarchical_architecture", "sudden_transition"):
        (INP_REPEATED_LAYERED, OUT_LOAD_REDISTRIBUTION),
    ("hierarchical_load_distribution", "distributed_redundancy", "progressive_degradation"):
        (INP_REPEATED_LAYERED, OUT_LOAD_REDISTRIBUTION),
    ("hierarchical_load_distribution", "distributed_redundancy", "stable_equilibrium"):
        (INP_REPEATED_LAYERED, OUT_LOAD_REDISTRIBUTION),
    ("hierarchical_load_distribution", "layered_compliance", "progressive_degradation"):
        (INP_REPEATED_LAYERED, OUT_LOAD_REDISTRIBUTION),
    ("hierarchical_load_distribution", "layered_compliance", "constrained_growth"):
        (INP_REPEATED_LAYERED, OUT_LOAD_REDISTRIBUTION),
    ("hierarchical_load_distribution", "anisotropic_alignment", "constrained_growth"):
        (INP_REPEATED_LAYERED, OUT_LOAD_REDISTRIBUTION),
    ("hierarchical_load_distribution", "anisotropic_alignment", "stable_equilibrium"):
        (INP_REPEATED_LAYERED, OUT_LOAD_REDISTRIBUTION),
    ("hierarchical_load_distribution", "anisotropic_alignment", "progressive_degradation"):
        (INP_REPEATED_LAYERED, OUT_CRACK_ARREST),
    ("hierarchical_load_distribution", "threshold_gating", "constrained_growth"):
        (INP_REPEATED_LAYERED, OUT_LOAD_REDISTRIBUTION),
    ("hierarchical_load_distribution", "networked_pathways", "constrained_growth"):
        (INP_REPEATED_LAYERED, OUT_LOAD_REDISTRIBUTION),

    # ── diffusion_mediated_transport ──────────────────────────────────────
    ("diffusion_mediated_transport", "gradient_structure", "stable_equilibrium"):
        (INP_GRADIENT, OUT_STABLE_EQUILIBRIUM),
    ("diffusion_mediated_transport", "gradient_structure", "progressive_degradation"):
        (INP_PROGRESSIVE, OUT_PROG_DAMAGE),
    ("diffusion_mediated_transport", "gradient_structure", "constrained_growth"):
        (INP_GRADIENT, OUT_NETWORK_REORG),
    ("diffusion_mediated_transport", "networked_pathways", "stable_equilibrium"):
        (INP_DIFFUSE, OUT_STABLE_EQUILIBRIUM),
    ("diffusion_mediated_transport", "networked_pathways", "constrained_growth"):
        (INP_DIFFUSE, OUT_STABLE_EQUILIBRIUM),
    ("diffusion_mediated_transport", "networked_pathways", "adaptive_remodeling"):
        (INP_DIFFUSE, OUT_NETWORK_REORG),
    ("diffusion_mediated_transport", "networked_pathways", "progressive_degradation"):
        (INP_RESOURCE_DEPLETION, OUT_PROG_REGULATORY_LOSS),
    ("diffusion_mediated_transport", "threshold_gating", "stable_equilibrium"):
        (INP_RESOURCE_DEPLETION, OUT_STABLE_EQUILIBRIUM),
    ("diffusion_mediated_transport", "threshold_gating", "constrained_growth"):
        (INP_PROGRESSIVE, OUT_LOAD_REDISTRIBUTION),
    ("diffusion_mediated_transport", "anisotropic_alignment", "constrained_growth"):
        (INP_GRADIENT, OUT_LOAD_REDISTRIBUTION),
    ("diffusion_mediated_transport", "layered_compliance", "stable_equilibrium"):
        (INP_COMPRESSIVE, OUT_STABLE_LOAD),

    # ── oscillatory_equilibrium ───────────────────────────────────────────
    ("oscillatory_equilibrium", "networked_pathways", "stable_equilibrium"):
        (INP_PERTURBATION, OUT_STABLE_EQUILIBRIUM),
    ("oscillatory_equilibrium", "networked_pathways", "cyclic_recovery"):
        (INP_OSCILLATING, OUT_STABLE_EQUILIBRIUM),
    ("oscillatory_equilibrium", "networked_pathways", "cyclic_recovery"):
        (INP_DIFFUSE, OUT_STABLE_EQUILIBRIUM),
    ("oscillatory_equilibrium", "gradient_structure", "stable_equilibrium"):
        (INP_OSCILLATING, OUT_STABLE_EQUILIBRIUM),
    ("oscillatory_equilibrium", "gradient_structure", "progressive_degradation"):
        (INP_OSCILLATING, OUT_PROG_REGULATORY_LOSS),
}

# Fallback map — when a combination isn't in PHRASE_MAP,
# use the mechanism family's dominant phrase pair
FAMILY_FALLBACK = {
    "threshold_driven_failure":            (INP_PERTURBATION, OUT_ABRUPT_THRESHOLD),
    "cascading_amplification":             (INP_PROGRESSIVE, OUT_NETWORK_REORG),
    "adaptive_structural_response":        (INP_ACTIVITY_DRIVEN, OUT_SYNAPTIC_STRENGTH),  # neutral default; avoids cascade overlap
    "energy_dissipation_under_constraint": (INP_DEFORMATION, OUT_ENERGY_ABSORPTION),
    "feedback_controlled_stability":       (INP_PERTURBATION, OUT_STABLE_EQUILIBRIUM),
    "network_propagation":                 (INP_DIFFUSE, OUT_NETWORK_REORG),
    "resource_constrained_optimization":   (INP_RESOURCE_DEPLETION, OUT_NETWORK_REORG),
    "hierarchical_load_distribution":      (INP_REPEATED_LAYERED, OUT_LOAD_REDISTRIBUTION),
    "diffusion_mediated_transport":        (INP_GRADIENT, OUT_STABLE_EQUILIBRIUM),
    "oscillatory_equilibrium":             (INP_OSCILLATING, OUT_STABLE_EQUILIBRIUM),
}


# Structural domains that should get mechanical phrases for ASR,
# not neural plasticity phrases
STRUCTURAL_DOMAINS = {"geophysics", "materials_science", "mechanical_engineering"}

# Biological/cognitive domains that should get neural/cognitive phrases
BIOLOGICAL_DOMAINS = {"neuroscience", "psycholinguistics", "immunology", "ecology"}

def get_phrase_pair(mechanism_family, structural_principle, system_dynamics, domain=None):
    """
    Deterministic lookup — no LLM, no variance.
    Returns (domain_neutral_input, domain_neutral_output).

    domain parameter (optional): when provided, breaks ambiguity for
    adaptive_structural_response where the same (principle, dynamics)
    combination appears in both structural and biological domains
    with genuinely different mechanisms.

    Without domain awareness, geophysics papers at
    (layered_compliance, constrained_growth) were getting
    "repeated activation strengthening internal connection weights"
    — neural plasticity language — because they share a label
    combination with neuroscience papers.
    """
    # Domain-aware override for adaptive_structural_response
    # Only fires when domain is explicitly provided and the combination
    # is ambiguous between structural and biological interpretations
    if mechanism_family == "adaptive_structural_response" and domain is not None:
        if structural_principle in ("layered_compliance", "distributed_redundancy", "anisotropic_alignment"):
            if domain in STRUCTURAL_DOMAINS:
                # Structural domains always get mechanical phrases regardless
                # of system_dynamics — these are material/mechanical papers
                return (INP_MECHANICAL_LOAD, OUT_STIFFNESS_CHANGE)
            # Biological domains fall through to normal PHRASE_MAP lookup below

    # Domain-aware override for cascading_amplification (phrase hygiene 2026-06-11)
    # Route NON-structural cascade papers into the cascade-private amplification
    # namespace so they stop sharing the threshold/materials phrase magnets that
    # collided with the threshold (G1) and hierarchical-load (B) queries.
    # Structural-domain cascade (fatigue-crack growth, etc.) falls through to the
    # existing PHRASE_MAP materials wording — protects the crack / A1 winner.
    if (mechanism_family == "cascading_amplification"
            and domain is not None and domain not in STRUCTURAL_DOMAINS):
        if system_dynamics in ("sudden_transition", "constrained_growth"):
            return (INP_CASCADE_SUDDEN, OUT_CASCADE_COLLAPSE)
        if system_dynamics == "progressive_degradation":
            return (INP_CASCADE_PROGRESSIVE, OUT_CASCADE_SPREAD)
        return (INP_CASCADE, OUT_CASCADE_SPREAD)

    key = (mechanism_family, structural_principle, system_dynamics)
    if key in PHRASE_MAP:
        return PHRASE_MAP[key]
    # Fallback to family default
    if mechanism_family in FAMILY_FALLBACK:
        return FAMILY_FALLBACK[mechanism_family]
    # Last resort
    return (INP_PERTURBATION, OUT_ABRUPT_THRESHOLD)


# --------------------------------------------------
# BASE RATE THRESHOLDS
# Based on actual corpus distribution (3081 papers, 7 domains)
# Ceiling = actual_pct * 1.5 for over-selection detection
# --------------------------------------------------

BASE_RATE_CEILINGS = {
    # Updated to actual 5265-paper 7-domain corpus distribution
    "threshold_driven_failure":            0.40,   # actual 19.3%, ceiling 29%
    "cascading_amplification":             0.42,   # actual 27.9%, ceiling 42%
    "adaptive_structural_response":        0.22,   # actual 13.6%, ceiling 20%
    "energy_dissipation_under_constraint": 0.12,   # actual  7.1%, ceiling 11%
    "feedback_controlled_stability":       0.12,   # actual  7.1%, ceiling 11%
    "resource_constrained_optimization":   0.09,   # actual  5.0%, ceiling  8%
    "network_propagation":                 0.09,   # actual  5.7%, ceiling  9%
    "hierarchical_load_distribution":      0.12,   # actual  9.8% (3 structural domains), ceiling 15%
    "diffusion_mediated_transport":        0.06,   # actual  3.6%, ceiling  5%
    "oscillatory_equilibrium":             0.06,   # actual  3.6%, ceiling  5%
}


# --------------------------------------------------
# CLASSIFICATION PROMPT (ontology labels only)
#
# Reduced from the full pass3 prompt — LLM now ONLY
# needs to select mechanism_family, system_dynamics,
# and structural_principle. Phrase selection is handled
# by the deterministic PHRASE_MAP above.
#
# This removes:
# - ALLOWED_INPUT_PHRASES from the prompt
# - ALLOWED_OUTPUT_PHRASES from the prompt
# - domain_neutral_input/output from the return format
# - CHECK_PROMPT and NORMALIZE_PROMPT (no longer needed)
# - validate_or_snap() calls (no longer needed)
#
# Result: simpler prompt, fewer tokens, less variance,
# faster processing, zero phrase generation errors.
# --------------------------------------------------

CLASSIFY_PROMPT = """You are a cross-domain mechanism abstraction classifier. Select the three ontology labels that best describe the governing mechanism in the input.

--------------------------------------------------
BASE RATE WARNING
--------------------------------------------------
This corpus spans 7 domains: structural mechanics, fatigue engineering, geophysics, materials science, ecology, neuroscience, immunology/psycholinguistics.

Expected distribution (actual 5265-paper 7-domain corpus):
- cascading_amplification:             ~27.9% — most common; do not over-select
- threshold_driven_failure:            ~19.3%
- adaptive_structural_response:        ~13.6%
- hierarchical_load_distribution:       ~9.8% (concentrated in 3 structural domains)
- feedback_controlled_stability:        ~7.1%
- energy_dissipation_under_constraint:  ~7.1%
- network_propagation:                  ~5.7%
- resource_constrained_optimization:    ~5.0%
- diffusion_mediated_transport:         ~3.6%
- oscillatory_equilibrium:              ~3.6% — ONLY when oscillation IS the primary behavior

--------------------------------------------------
DISAMBIGUATION RULES
--------------------------------------------------

RULE 1 — cascading_amplification vs threshold_driven_failure:
Q1: Is primary behavior progressive extension where each increment drives the next?
Q2: Does paper report a specific critical value (fracture toughness, fatigue limit, yield stress)?
If Q1 yes and Q2 no → cascading_amplification
If Q2 yes → threshold_driven_failure

RULE 2 — resource_constrained_optimization (strict):
Both must be true: (1) system itself actively optimizing AND (2) resource scarcity governs outcome.
Researcher's optimization algorithm does NOT qualify.

RULE 3 — hierarchical_load_distribution:
Requires two distinct structural scales AND load actively transfers between them.

RULE 4 — sole constraint_limitation papers:
Apply in order: (1) modulus/stiffness varies with scale → hierarchical_load_distribution
(2) regime change at critical size → threshold_driven_failure
(3) elastic recovery → adaptive_structural_response
(4) energy actively converted in place → energy_dissipation_under_constraint

--------------------------------------------------
MECHANISM FAMILY DEFINITIONS (rare to common)
--------------------------------------------------

oscillatory_equilibrium: System oscillates around stable point. ONLY when oscillation IS primary behavior.
network_propagation: Behavior propagates through network where TOPOLOGY determines outcome.
feedback_controlled_stability: Output regulates input through closed loop to maintain target state.
diffusion_mediated_transport: Quantity spreads through medium following gradient.
hierarchical_load_distribution: Load distributed across 2+ distinct structural scales. Apply RULE 3.
adaptive_structural_response: System modifies internal configuration in response to load over time.
energy_dissipation_under_constraint: Energy absorbed and converted in place within constraints.
resource_constrained_optimization: Apply RULE 2. System finds optimal config under scarce resources.
cascading_amplification: Small local events compound progressively. Apply RULE 1.
threshold_driven_failure: Abrupt irreversible change when critical value crossed. Apply RULE 1.

--------------------------------------------------
SYSTEM DYNAMICS (select one)
--------------------------------------------------
progressive_degradation | sudden_transition | stable_equilibrium | adaptive_remodeling | cyclic_recovery | constrained_growth | elastic_recovery

--------------------------------------------------
STRUCTURAL PRINCIPLE (select one)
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
RETURN FORMAT — JSON only, no markdown, no explanation
--------------------------------------------------
{
  "mechanism_family": "one from list",
  "system_dynamics": "one from list",
  "structural_principle": "one from list"
}"""


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def clean_json(text):
    """
    Aggressively extract the first valid JSON object from a response.
    Handles: markdown fences, leading text, BOM, empty responses,
    and responses where the JSON is embedded in prose.
    """
    text = text.strip()
    # Strip markdown fences
    if "```" in text:
        parts = text.split("```")
        for part in parts:
            if part.startswith("json"):
                part = part[4:]
            part = part.strip()
            if part.startswith("{"):
                text = part
                break
    # Find the first { and last } to extract JSON object
    start = text.find("{")
    end   = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return text.strip()
    return text[start:end+1]


def is_valid_ontology(data):
    return (
        data.get("mechanism_family") in VALID_MECHANISM_FAMILIES and
        data.get("system_dynamics") in VALID_SYSTEM_DYNAMICS and
        data.get("structural_principle") in VALID_STRUCTURAL_PRINCIPLES
    )


def build_canonical_sentence_p3(data, causal_summary=None):
    """Ontology skeleton PLUS the paper's own causal summary.

    THE BUG THIS FIXES (measured 2026-07-29, see
    docs/decisions/RESULTS_crossfield_representation_2026-07-29.md):

    Every slot in the old sentence derived from three categorical fields.
    `domain_neutral_input`/`output` come from get_phrase_pair(), a deterministic
    lookup on (family, principle, dynamics, domain) -- so they carried no
    independent information. The result was a CATEGORY LABEL rendered as prose:

      208 distinct values across 11,434 papers -- 1.8% unique.
      One string covered 2,246 papers.

    Papers in the same ontology cell were byte-identical and therefore had
    identical vectors, so `vector_p3` could not distinguish between them at all.
    Measured recall@100 = 0.0404, near chance, while it is the highest-weighted
    leg in match_papers_p3.

    THE FIX. Append `causal_summary` from pass_2, which is 11,469 distinct of
    11,470 and already computed -- it is even already fed into this pass's own
    prompt, then discarded from the output. Appending rather than replacing
    keeps the domain-neutral ontology framing that p3 exists to provide, while
    restoring the discrimination a retrieval vector requires.

    Degrades to the old behaviour when causal_summary is absent, so existing
    callers and any row lacking pass_2 content still produce a valid sentence.
    """
    skeleton = (
        f"System uses {data['mechanism_family']} via {data['structural_principle']}. "
        f"Under {data['domain_neutral_input']}, "
        f"it exhibits {data['system_dynamics']} "
        f"resulting in {data['domain_neutral_output']}."
    )
    summary = " ".join((causal_summary or "").split())
    return f"{skeleton} {summary}" if summary else skeleton


# --------------------------------------------------
# FETCH FUNCTIONS
# --------------------------------------------------

def fetch_all(table, select):
    rows = []
    offset = 0
    while True:
        batch = supabase.table(table).select(select).range(offset, offset + 999).execute()
        rows.extend(batch.data)
        if len(batch.data) < 1000:
            break
        offset += 1000
    return rows


def get_unprocessed():
    all_pass2 = fetch_all("pass_2", "paper_id")
    all_ids = {r["paper_id"] for r in all_pass2}
    processed_ids = {r["paper_id"] for r in fetch_all("pass_3", "paper_id")}
    unprocessed_ids = list(all_ids - processed_ids)
    if not unprocessed_ids:
        return []

    batch_size = 100
    pass2_rows = []
    for i in range(0, len(unprocessed_ids), batch_size):
        batch_ids = unprocessed_ids[i:i + batch_size]
        batch = supabase.table("pass_2").select("*").in_("paper_id", batch_ids).execute().data
        pass2_rows.extend(batch)

    paper_domains = {}
    paper_titles = {}
    for i in range(0, len(unprocessed_ids), batch_size):
        batch_ids = unprocessed_ids[i:i + batch_size]
        batch = supabase.table("papers").select("paper_id, domain, title").in_("paper_id", batch_ids).execute().data
        for r in batch:
            paper_domains[r["paper_id"]] = r["domain"]
            paper_titles[r["paper_id"]] = r.get("title", "")

    for row in pass2_rows:
        row["domain"] = paper_domains.get(row["paper_id"], "unknown")
        row["title"] = paper_titles.get(row["paper_id"], "")

    return pass2_rows


# --------------------------------------------------
# PROCESS FUNCTION (simplified)
# --------------------------------------------------

def process_paper(row):
    """
    Simplified pipeline:
    1. LLM classifies 3 ontology labels only
    2. Python maps labels to phrase pair deterministically
    3. Build canonical sentence from combined data

    No CHECK_PROMPT, no NORMALIZE_PROMPT, no validate_or_snap.
    """
    paper_id = row["paper_id"]
    try:
        def safe(val):
            return str(val).replace("{", "(").replace("}", ")")

        prompt = CLASSIFY_PROMPT
        prompt = prompt.replace("{causal_summary}", safe(row.get("causal_summary", "none")))
        prompt = prompt.replace("{canonical_sentence}", safe(row.get("canonical_sentence", "none")))
        prompt = prompt.replace("{reasoning_mechanisms}", safe(row.get("reasoning_mechanisms", "none")))
        prompt = prompt.replace("{reasoning_constraints}", safe(row.get("reasoning_constraints", "none")))

        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        cost_meter.record(response)
        raw = response.choices[0].message.content

        data = json.loads(clean_json(raw))

        if not is_valid_ontology(data):
            # Retry once at temperature 0.0
            time.sleep(1)
            response2 = client.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0
            )
            cost_meter.record(response2)
            data = json.loads(clean_json(response2.choices[0].message.content))
            if not is_valid_ontology(data):
                print(f"  ✗ Invalid ontology after retry: {data}")
                return None

        # Deterministic phrase lookup — pass domain for ASR disambiguation
        family    = data["mechanism_family"]
        principle = data["structural_principle"]
        dynamics  = data["system_dynamics"]
        domain    = row.get("domain", None)
        inp, out  = get_phrase_pair(family, principle, dynamics, domain=domain)

        data["domain_neutral_input"]  = inp
        data["domain_neutral_output"] = out
        data["canonical_sentence_p3"] = build_canonical_sentence_p3(
            data, causal_summary=row.get("causal_summary"))

        return {
            "paper_id":              paper_id,
            "mechanism_family":      family,
            "system_dynamics":       dynamics,
            "structural_principle":  principle,
            "domain_neutral_input":  inp,
            "domain_neutral_output": out,
            "canonical_sentence_p3": data["canonical_sentence_p3"]
        }
    except Exception as e:
        raw_preview = repr(raw[:120]) if 'raw' in dir() else 'no response captured'
        print(f"  ✗ Failed: {paper_id} — {e}")
        print(f"    RAW: {raw_preview}")
        return None


# --------------------------------------------------
# DISTRIBUTION LOGGER + AUTO-ENFORCEMENT
#
# Change from v1: auto-trigger rerun when a family
# exceeds its ceiling by more than 1.5x (binding, not advisory).
# --------------------------------------------------

def log_distribution(counter, total, auto_rerun=False):
    if total == 0:
        return []

    print(f"\n  --- Distribution at {total} papers ---")
    violations = []
    for family, count in counter.most_common():
        pct = count / total
        ceiling = BASE_RATE_CEILINGS.get(family, 1.0)
        flag = " ⚠ OVER" if pct > ceiling else ""
        print(f"  {family}: {count} ({pct:.1%}){flag}")
        if pct > ceiling:
            violations.append(family)

    if violations and auto_rerun:
        # auto_rerun is now always False in normal runs.
        # This block only executes if explicitly passed auto_rerun=True,
        # which no longer happens anywhere in the codebase.
        print(f"\n  Auto-rerun triggered for: {violations}")
        for family in violations:
            print(f"  Rerunning {family}...")
            rerun_by_family(family)

    print()
    return violations


# --------------------------------------------------
# RERUN FUNCTIONS
# --------------------------------------------------

def rerun_by_family(family):
    if family not in VALID_MECHANISM_FAMILIES:
        print(f"Unknown: {family}")
        return
    rows = supabase.table("pass_3").select("paper_id").eq("mechanism_family", family).execute().data
    paper_ids = [r["paper_id"] for r in rows]
    print(f"Found {len(paper_ids)} papers with mechanism_family={family}")
    if not paper_ids:
        return
    batch_size = 100
    for i in range(0, len(paper_ids), batch_size):
        supabase.table("pass_3").delete().in_("paper_id", paper_ids[i:i+batch_size]).execute()
    print(f"Deleted {len(paper_ids)} pass_3 rows")
    rerun_by_ids(paper_ids)


def rerun_by_ids(paper_ids, null_vectors=True):
    """
    Reprocess pass_3 for given paper_ids.

    null_vectors=True (default for --rerun-family): nulls existing vectors
    so embed_p2.py picks them up after rerun. Safe because operator explicitly
    requested the rerun.

    null_vectors=False: skip vector nulling. Used internally if called
    from automated contexts where vector destruction would be too aggressive.
    """
    batch_size = 100
    if null_vectors:
        for i in range(0, len(paper_ids), batch_size):
            supabase.table("embeddings").update({"vector_p3": None}).in_("paper_id", paper_ids[i:i+batch_size]).execute()
    for i in range(0, len(paper_ids), batch_size):
        supabase.table("pass_3").delete().in_("paper_id", paper_ids[i:i+batch_size]).execute()

    pass2_rows = []
    for i in range(0, len(paper_ids), batch_size):
        batch = supabase.table("pass_2").select("*").in_("paper_id", paper_ids[i:i+batch_size]).execute().data
        pass2_rows.extend(batch)

    # Fetch domain for each paper so get_phrase_pair can disambiguate ASR
    paper_domains = {}
    for i in range(0, len(paper_ids), batch_size):
        batch = supabase.table("papers").select("paper_id, domain").in_("paper_id", paper_ids[i:i+batch_size]).execute().data
        for r in batch:
            paper_domains[r["paper_id"]] = r.get("domain", "unknown")

    pass2_map = {r["paper_id"]: r for r in pass2_rows}
    # Inject domain into each row so process_paper can access it
    for r in pass2_rows:
        r["domain"] = paper_domains.get(r["paper_id"], "unknown")
    results, failed_ids = [], []

    for i, pid in enumerate(paper_ids):
        print(f"[{i+1}/{len(paper_ids)}] {pid[:40]}")
        if pid not in pass2_map:
            failed_ids.append(pid)
            continue
        result = process_paper(pass2_map[pid])
        if result:
            results.append(result)
            print(f"  ✓ {result['mechanism_family']}")
        else:
            failed_ids.append(pid)
        time.sleep(1)
        if len(results) >= 50:
            supabase.table("pass_3").insert(results).execute()
            print(f"  Inserted batch of {len(results)}")
            results = []

    if results:
        supabase.table("pass_3").insert(results).execute()
        print(f"  Inserted final batch of {len(results)}")

    print(f"\nRerun complete — {len(paper_ids)-len(failed_ids)} succeeded, {len(failed_ids)} failed")
    if failed_ids:
        print(f"Failed: {failed_ids}")
    print(f"\nRun: python embed_p2.py --p3")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("--rerun-family", "--rerun-ids"):
        if sys.argv[1] == "--rerun-family":
            if len(sys.argv) < 3:
                print("Usage: python pass3.py --rerun-family <family>")
            else:
                rerun_by_family(sys.argv[2])
        elif sys.argv[1] == "--rerun-ids":
            ids = sys.argv[2:]
            if not ids:
                print("Usage: python pass3.py --rerun-ids <id1> <id2> ...")
            else:
                rerun_by_ids(ids)
        sys.exit(0)

    limit = 0
    if "--limit" in sys.argv:
        li = sys.argv.index("--limit")
        if li + 1 < len(sys.argv):
            limit = int(sys.argv[li + 1])
    rows = get_unprocessed()
    if limit:
        rows = rows[:limit]
        print(f"⚠ --limit {limit}: measuring on a sample of {len(rows)} papers\n")
    print(f"Found {len(rows)} papers to process\n")

    batch, failed_ids = [], []
    family_counter = Counter()
    processed_count = 0
    # Budget ceiling (USD), the cost analog of ingest's max_candidates cap. 0 = no cap.
    MAX_USD = float(os.getenv("PASS_MAX_USD", "0"))
    # Concurrency: process_paper (the DeepSeek work) runs in worker threads; result
    # collection, batch buffering and inserts stay on the MAIN thread here, so the
    # shared batch/counters need no lock. cost_meter is thread-safe. Mirrors pass1/2.
    from concurrent.futures import ThreadPoolExecutor, as_completed
    WORKERS = int(os.getenv("PASS3_WORKERS", "6"))
    total = len(rows)
    t0 = time.monotonic()
    print(f"Processing with {WORKERS} concurrent workers"
          + (f" | budget cap ${MAX_USD:.2f}" if MAX_USD else " | no budget cap") + "\n")

    done = 0
    budget_stopped = False
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        fut_to_row = {pool.submit(process_paper, row): row for row in rows}
        for fut in as_completed(fut_to_row):
            if fut.cancelled():
                continue
            row = fut_to_row[fut]
            done += 1
            try:
                result = fut.result()
            except Exception as e:
                result = None
                print(f"  ✗ worker crashed on {row.get('paper_id','?')}: {e}")
            if result:
                batch.append(result)
                family_counter[result["mechanism_family"]] += 1
                processed_count += 1
            else:
                failed_ids.append(row["paper_id"])
            if len(batch) >= 50:
                supabase.table("pass_3").insert(batch).execute()
                batch = []
            if done % 50 == 0:
                elapsed = time.monotonic() - t0
                rate = done / (elapsed / 60) if elapsed else 0
                print(f"  ⏱ {done}/{total} processed ({processed_count} ok, {len(failed_ids)} failed) | "
                      f"{elapsed/60:.1f} min | {rate:.0f} papers/min | "
                      f"cost so far ${cost_meter.cost:.4f}", flush=True)
            if MAX_USD and not budget_stopped and cost_meter.cost >= MAX_USD:
                budget_stopped = True
                print(f"\n⚠ BUDGET CAP ${MAX_USD:.2f} reached at ${cost_meter.cost:.4f} after "
                      f"{done} papers — cancelling remaining. Re-run pass3.py to resume.\n", flush=True)
                for f in fut_to_row:
                    if not f.done():
                        f.cancel()

    if batch:
        supabase.table("pass_3").insert(batch).execute()
        print(f"\n  Inserted final batch of {len(batch)}")

    print(f"\nPass 3 complete — {processed_count} succeeded, {len(failed_ids)} failed")
    print(f"💵 {cost_meter.summary('Pass 3 (measured)')}")
    if processed_count + len(failed_ids):
        per_paper = cost_meter.cost / (processed_count + len(failed_ids))
        print(f"   ${per_paper:.6f}/paper processed → projected for 10,000 papers: "
              f"${per_paper * 10000:.2f}")

    # Final distribution check with auto-rerun
    print("\n" + "="*60)
    print("Final distribution:")
    violations = log_distribution(family_counter, processed_count, auto_rerun=False)
    print("="*60)

    if not violations:
        print("\n✓ Distribution within bounds. Run: python embed_p2.py --p3")
    else:
        print(f"\n⚠ Distribution violations: {violations}")
        print(f"  To rerun a family manually: python pass3.py --rerun-family <family>")
        print(f"  Run: python embed_p2.py --p3 when ready.")