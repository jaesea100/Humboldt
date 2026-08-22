import requests
import os
import time
import argparse
import sys
import json
import sqlite3
import threading
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from supabase import create_client
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# OpenAlex asks for a contact address to put requests in its "polite pool" (higher
# rate limits). It used to be a hard-coded personal address; publishing a personal
# email in a public repo just invites scrapers. Set OPENALEX_MAILTO in .env.
# Unset is fine — requests still work, just on the shared rate limit. (2026-08-22)
OPENALEX_MAILTO = os.environ.get("OPENALEX_MAILTO", "")

supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_SERVICE_KEY")
)

# Optional OpenAlex API key (higher rate limits). Falls back to the polite pool
# (mailto param) if unset. See PLAN_ingest_hardening_2026-07-03.md Task 8.
OPENALEX_API_KEY = os.getenv("OPENALEX_API_KEY")

# OpenAlex fetch retry policy: bounded exponential backoff instead of the old
# infinite sleep(3)+continue loop. See PLAN_ingest_hardening_2026-07-03.md Task 4.
MAX_FETCH_RETRIES = 6

# Persist accepted papers every N acceptances during fetch, so a crash mid-domain
# doesn't lose hours of relevance-filtered work. Task 3.
FLUSH_EVERY = 100

# Concurrent DeepSeek relevance-filter workers (validated at 4 by
# experiments/backtest_role_eligibility.py against the same endpoint). Task 7.
RELEVANCE_WORKERS = int(os.getenv("INGEST_RELEVANCE_WORKERS", "4"))


def fetch_all_paper_ids():
    """Paginated read of every papers.paper_id.

    PostgREST caps an unranged .execute() at 1000 rows, so a single
    select("paper_id") silently returns only the first page once the corpus
    exceeds that — the same bug pass1.py's fetch_all() already fixed.
    See PLAN_ingest_hardening_2026-07-03.md Task 1.
    """
    ids = set()
    offset = 0
    while True:
        batch = supabase.table("papers")\
            .select("paper_id")\
            .range(offset, offset + 999)\
            .execute()
        ids.update(r["paper_id"] for r in batch.data)
        if len(batch.data) < 1000:
            break
        offset += 1000
    return ids

relevance_client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
    timeout=30.0,
    max_retries=1,
)

# --------------------------------------------------
# TITLE FILTER PATTERNS
# --------------------------------------------------

NON_RESEARCH_STARTSWITH = [
    "theory of ", "introduction to ", "an introduction to ",
    "journal of ", "elements of ", "proceedings of ",
    "principles of ", "fundamentals of ", "foundations of ",
    "advances in ", "reviews of ", "annual review of "
]

NON_RESEARCH_CONTAINS = [
    "handbook", "treatise", "textbook", "encyclopedia",
    "collected works", "selected papers", "lecture notes"
]



# --------------------------------------------------
# ECOLOGY INCLUDE KEYWORDS
# --------------------------------------------------

ECOLOGY_INCLUDE_KEYWORDS = [
    # System dynamics
    "stability", "collapse", "threshold", "cascade", "network",
    "trophic", "feedback", "resilience", "regime",
    "transition", "propagation", "interaction",
    "competition", "predator", "prey", "carrying capacity",
    "overshoot", "recovery", "perturbation", "disturbance",
    # Specific ecological concepts - high signal, low noise
    "food web", "ecosystem", "regime shift", "tipping point",
    "keystone", "extinction cascade", "trophic cascade",
    # Population dynamics
    "population dynamics", "population collapse", "population stability"
    # NOTE: "community" removed - too common in non-ecological contexts
    # NOTE: "assembly" removed - appears in materials science (nanostructure assembly)
    # NOTE: "oscillation" removed - pulls in physics papers about oscillating systems
    # NOTE: "population" alone removed - too broad without qualifier
    # NOTE: "network" alone kept - ecology network papers are high-value matches
    # NOTE: "extinction" alone kept - relevance filter handles optics/geology edge cases
]

# --------------------------------------------------
# EPIDEMIOLOGY INCLUDE KEYWORDS
# Purpose: keep TRANSMISSION-DYNAMICS papers (network spread, threshold/R0,
# cascade) — the mechanism content that fills network_propagation. A paper must
# contain at least one of these or it's dropped before the LLM filter.
# --------------------------------------------------

EPIDEMIOLOGY_INCLUDE_KEYWORDS = [
    # Transmission / spread dynamics
    "transmission", "spread", "outbreak", "epidemic", "contagion",
    "transmission dynamics", "propagation", "superspreading",
    # Threshold / amplification mechanism
    "reproduction number", "epidemic threshold", "herd immunity",
    "tipping point", "critical threshold", "amplification",
    # Network structure
    "contact network", "contact pattern", "network", "percolation",
    "compartmental", "susceptible", "infectious", "vector-borne",
]

# --------------------------------------------------
# RELEVANCE PROMPTS
# --------------------------------------------------

STANDARD_RELEVANCE_PROMPT = """You are a relevance filter for a structural mechanics research database.

The database accepts papers that report original experimental or simulation findings about how physical or biological structures behave under mechanical load - including stress, strain, fracture, fatigue, deformation, load distribution, and failure.

The database does NOT accept:
- Clinical and surgical papers: primary subject is patient outcome, implant performance, prosthetic device, or surgical procedure - mechanical properties are incidental to the medical question
- Chemistry and processing papers: primary subject is synthesis, fabrication, extraction, or chemical treatment - mechanical properties are a secondary observation, not the primary finding
- Mathematical framework papers: the paper derives equations or proves theorems about material behavior without testing a physical system experimentally or computationally - the primary contribution is the mathematical result, not a finding about physical behavior
- Review and survey papers: the paper summarizes findings from other papers without reporting original experimental or simulation results of its own
- Numerical method papers: the primary contribution is a new algorithm or computational solver - the physical system is only a test case for the method, not the subject of the finding

Answer YES only if BOTH of the following are true:
1. This paper reports original experimental or simulation results about how a physical or biological structure responds to mechanical load
2. The primary contribution is a physical finding - not a mathematical derivation, a literature review, or a new numerical method

Abstract:
{abstract}

Answer YES or NO only. No explanation."""

# BROADENED 2026-07-05 (PLAN_structural_mechanics_domain_2026-07-05 §2 lesson, applied to the
# short domains): the old narrow "system-level perturbation ONLY" prompt rejected ~43% of
# LLM'd candidates on top of a 52% cheap-filter cut and left ecology at 231/900. Now accepts
# any ecological mechanism/dynamics; rejects only clear non-ecology / pure-description.
ECOLOGY_RELEVANCE_PROMPT = """You are a relevance filter for an ECOLOGICAL SYSTEMS research database. The database studies how populations, communities, and ecosystems BEHAVE and RESPOND — ecological mechanisms, dynamics, and causal structure.

ACCEPT the paper (YES) if it reports a finding about an ecological MECHANISM, model, or system behavior. This is broad and includes: population/community/ecosystem dynamics; stability, resilience, collapse, regime shifts, tipping points; food-web and trophic interactions; predator-prey, competition, mutualism, coexistence; disturbance, succession, and recovery; spatial and network ecology; and theoretical OR empirical models of ecological dynamics.

REJECT the paper (NO) only if it has essentially NO ecological-mechanism content: a pure taxonomy/species-description or checklist, a pure methods/statistics paper with no ecological question, a conservation-policy or management document with no dynamics, or a paper misclassified into ecology whose real subject is another field.

Abstract:
{abstract}

Answer YES or NO only. No explanation."""

PSYCHOLINGUISTICS_RELEVANCE_PROMPT = """You are a relevance filter for a psycholinguistics and language cognition research database.

The database accepts papers that study how the human mind processes, acquires, or represents language - including mechanisms of lexical access, syntactic parsing, phonological processing, bilingual language control, second language acquisition, reading, and speech perception.

The database does NOT accept:
- Pure linguistics: primary subject is formal grammar, syntax theory, phonology theory, or historical language change - not cognitive processing
- Education research: primary subject is teaching methods, curriculum design, classroom outcomes, or language pedagogy - not cognitive mechanisms
- Clinical speech therapy: primary subject is treatment of speech disorders, aphasia rehabilitation, or clinical intervention - not normal language processing
- Computational linguistics: primary subject is NLP algorithms, language models, or text processing systems - not human cognitive mechanisms
- Sociological language studies: primary subject is language policy, sociolinguistics, language attitudes, or dialect variation at population level

Answer YES only if BOTH of the following are true:
1. This paper studies how the human mind or brain processes, acquires, or represents language
2. The paper reports original experimental or computational findings about a cognitive mechanism - not a pedagogical, clinical, or purely theoretical contribution

Abstract:
{abstract}

Answer YES or NO only. No explanation."""

NEUROSCIENCE_RELEVANCE_PROMPT = """You are a relevance filter for a systems and cellular neuroscience research database.

The database accepts papers that study how neural systems change, adapt, or fail in response to experience, damage, or perturbation - including synaptic plasticity, long-term potentiation and depression, experience-dependent remodeling, critical periods, network dynamics, and neural circuit reorganization.

The database does NOT accept:
- Pure pharmacology: primary subject is drug effects on behavior or cognition - neural mechanisms are secondary
- Clinical neurology: primary subject is patient outcomes, disease diagnosis, or treatment efficacy - not mechanism-level neural dynamics
- Neuroimaging methods: primary contribution is a new imaging technique or analysis method - the neural system is only a test case
- Behavioral neuroscience without mechanism: primary subject is animal behavior or learning outcomes without describing the underlying neural mechanism
- Molecular biology without system context: primary subject is gene expression, protein structure, or molecular pathways without connecting to system-level neural function

Answer YES only if BOTH of the following are true:
1. This paper studies how neural circuits, synapses, or networks change or respond at the system level - not just behavior or molecular biology
2. The paper reports original experimental or computational findings about a neural mechanism - threshold effects, plasticity, feedback dynamics, or network reorganization

Abstract:
{abstract}

Answer YES or NO only. No explanation."""

# BROADENED 2026-07-05: old prompt rejected 88% of LLM'd candidates (immunology stalled at
# 614/900). Now accepts any immune mechanism/signaling/dynamics; rejects only pure clinical
# outcome / pure methods / non-immunology.
IMMUNOLOGY_RELEVANCE_PROMPT = """You are a relevance filter for an IMMUNOLOGY research database. The database studies how the immune system BEHAVES and RESPONDS — immune mechanisms, signaling, and dynamics.

ACCEPT the paper (YES) if it reports a finding about an immune MECHANISM, model, or system behavior. This is broad and includes: innate and adaptive immune signaling; pattern-recognition and receptor signaling; cytokine/chemokine cascades; activation thresholds and feedback regulation; immune-cell differentiation, coordination, and population dynamics; inflammation mechanisms; host-pathogen interaction mechanisms; and theoretical OR experimental models identifying an immune mechanism.

REJECT the paper (NO) only if it has essentially NO immune-mechanism content: a pure clinical-outcome or trial report with no mechanism, a pure methods/assay-development paper, a purely descriptive disease characterization with no signaling mechanism, or a paper misclassified into immunology whose real subject is another field.

Abstract:
{abstract}

Answer YES or NO only. No explanation."""

EPIDEMIOLOGY_RELEVANCE_PROMPT = """You are a relevance filter for an infectious-disease DYNAMICS research database.

The database accepts papers that study how infections SPREAD through a population at a mechanistic, systems level: transmission dynamics, epidemic thresholds and the basic reproduction number, herd-immunity tipping points, network/contact-structure propagation, compartmental (SIR/SEIR) model behavior, superspreading and cascade amplification of outbreaks.

The database does NOT accept:
- Clinical medicine: primary subject is patient diagnosis, treatment, symptoms, mortality, or clinical-trial outcomes
- Vaccine development or efficacy: primary subject is vaccine design, immunogenicity, or trial results
- Pure statistics/surveillance: primary subject is a prevalence/incidence survey, case-count reporting, or a statistical estimation method with no transmission mechanism
- Health policy / economics: primary subject is lockdowns, cost, access, behavior surveys, or public-health administration
- Pure molecular virology: primary subject is viral genome/protein structure without population-level spread

Answer YES only if BOTH of the following are true:
1. The paper studies how an infection PROPAGATES through a population — transmission dynamics, threshold/R0 behavior, contact-network spread, or cascade amplification
2. It reports original modeling or empirical findings about that spread MECHANISM, not a clinical, policy, or descriptive-statistics outcome

Abstract:
{abstract}

Answer YES or NO only. No explanation."""

# Discriminating filters for the two buckets that were ~50-60% contaminated with
# materials-science papers (see domain_audit). The shared STANDARD prompt accepted
# any "structural mechanics" paper regardless of bucket, so a steel-fatigue paper
# pulled under a geophysics/mech concept kept the wrong label. These reject papers
# whose PRIMARY subject is an engineered material — those belong in materials_science.

GEOPHYSICS_RELEVANCE_PROMPT = """You are a relevance filter for an EARTH/GEO mechanics research database.

The database accepts papers whose primary subject is the mechanical behavior of EARTH materials at geological scale: rock, soil, faults, the crust, slopes, or geological structures — fracture, friction, failure, and deformation of rock or earth masses.

The database does NOT accept (these belong in OTHER databases, answer NO):
- Engineered-materials papers: primary subject is a man-made material such as steel, alloy, aluminum, titanium, composite, polymer, ceramic, metallic glass, weld, or laboratory specimen — even if it discusses fracture, fatigue, toughness, microstructure, or grain size. These are materials science, NOT geophysics.
- Machine/device/component engineering papers.
- Clinical, chemical-synthesis, pure-math, review, or numerical-method papers.

Answer YES only if BOTH are true:
1. The primary physical system is rock, soil, fault, crust, or a natural geological structure (not an engineered material)
2. The paper reports an original finding about how that EARTH system deforms, fractures, or fails

Abstract:
{abstract}

Answer YES or NO only. No explanation."""

# BROADENED 2026-07-05: old prompt rejected 64% of LLM'd candidates (mechanical stalled at
# 518/900). Now accepts any engineered mechanical-system mechanism; still defers raw-material
# specimens to materials_science and earth/geo to geophysics, but stops over-rejecting machines.
MECHANICAL_RELEVANCE_PROMPT = """You are a relevance filter for a MECHANICAL ENGINEERING research database. The database studies how engineered machines, mechanisms, devices, and structural systems BEHAVE — mechanical mechanisms, dynamics, and causal structure.

ACCEPT the paper (YES) if it reports a finding about a mechanical MECHANISM, model, or system behavior. This is broad and includes: machine and mechanism dynamics; vibration, control, and actuation; robotics and mechatronics; structural/component load-bearing, buckling, and failure as a designed object; contact, friction, joints, and tribology of components; fluid-mechanical and thermo-mechanical systems; and theoretical OR experimental models of an engineered mechanical system.

REJECT the paper (NO) only if it has essentially NO engineered-mechanical-system content: a paper whose PRIMARY subject is a raw material specimen's microstructure/composition (that belongs to materials science), an earth/geological system (rock/soil/fault), a clinical/biological/chemical-synthesis paper, or a paper misclassified into mechanical engineering whose real subject is another field.

Abstract:
{abstract}

Answer YES or NO only. No explanation."""

# Reciprocal of GEOPHYSICS_RELEVANCE_PROMPT (PLAN_full_reingest_domain_config_2026-07-04.md
# §1.2): geophysics already rejects engineered-material specimens, but materials_science had
# no symmetric check rejecting natural rock/earth material — the asymmetry that let a paper
# like "Modeling of rock friction" double-accept into both domains in the pilot.
MATERIALS_RELEVANCE_PROMPT = """You are a relevance filter for an ENGINEERED-MATERIALS research database (alloys, composites, ceramics, polymers, and other synthesized or processed materials — their structure, properties, and mechanisms of deformation/failure).

ACCEPT papers about: engineered/synthesized material specimens, composite or alloy microstructure, materials processing, fatigue/fracture mechanisms IN MANUFACTURED materials, materials characterization.

REJECT papers about: natural geological material in situ (rock outcrops, field-scale crust, tectonic plates, natural soil/sediment in its original setting), petroleum/mining geology, and anything that is fundamentally about the EARTH rather than a fabricated material sample — even if the underlying physics (fracture, deformation) looks similar. If the paper studies a specimen prepared/tested in a lab, ACCEPT. If it studies rock or soil in its natural, in-situ geological context, REJECT — that belongs to geophysics.

Abstract:
{abstract}

Answer YES or NO only. No explanation."""

# STRUCTURAL_MECHANICS (OpenAlex topics T11115/T12487/T12940, subfield 2205 Civil & Structural
# Engineering) — added 2026-07-05 to refill hierarchical_load_distribution (collapsed to 4
# papers corpus-wide; see PLAN_structural_mechanics_domain_2026-07-05.md). Per that plan's §2
# constraint, this prompt is deliberately BROAD — the filter is already narrowed at the topic
# level (not the noisy whole 2205 subfield), so a narrow prompt on top would recreate the
# economics_finance 93%-rejection failure mode. Reject only clearly off-family content.
STRUCTURAL_RELEVANCE_PROMPT = """You are a relevance filter for a STRUCTURAL MECHANICS / load-bearing-structures research database. The database studies how engineered and natural load-bearing structures DISTRIBUTE and CARRY mechanical load — structural mechanisms, load paths, and causal structure.

ACCEPT the paper (YES) if it reports a finding about a load-distribution / load-bearing MECHANISM, model, or structural behavior. This is broad and includes: how load is distributed across a structure or its members; trusses, frames, shells, plates, lattices, and architected/cellular structures; topology and structural optimization (optimal load paths / material distribution); redundancy and load redistribution after local failure; hierarchical or multi-scale load-bearing (including biological load-bearing structures such as bone); buckling, stability, and progressive collapse of load-bearing systems; and theoretical OR experimental models of how a structure carries load.

REJECT the paper (NO) only if it has essentially NO structural load-bearing mechanism: a soil/geotechnical/foundation/hydraulic paper (that is earth/geo, not structure), a pure seismic-hazard or pure-vibration paper with no load-distribution content, a construction-management/cost/scheduling/policy document, or a clinical/chemical-synthesis/pure-math/review/numerical-method paper, or a paper misclassified whose real subject is another field.

Abstract:
{abstract}

Answer YES or NO only. No explanation."""

# --------------------------------------------------
# NEW DOMAINS (2026-06) — widen the corpus with mechanism-rich, vocabulary-DISTANT
# fields so cross-domain matches are genuinely non-obvious. Each targets thin
# families: economics→network/cascade/feedback, social→threshold/cascade/network,
# chemistry→oscillatory/diffusion (the two thinnest). concept_ids are PLACEHOLDERS;
# run `python lookup_concepts.py`, pick mechanism (not topical) concepts, and fill.
# --------------------------------------------------

# ECONOMICS (OpenAlex subfield 2002, "Economics and Econometrics") — BROAD mechanism
# filter. Rewritten 2026-07-04 after the old combined "economics_finance" domain's
# narrow systemic-risk-only prompt was found to reject legitimate economics (incl.
# econometrics) at 93%. This aligns the domain to OpenAlex's own subfield and only
# screens out papers with NO economic mechanism at all.
ECONOMICS_RELEVANCE_PROMPT = """You are a relevance filter for an ECONOMICS research database. The database studies how economic systems and agents BEHAVE, ADJUST, and interact — economic mechanisms, models, and causal structure.

ACCEPT the paper (YES) if it reports a finding about an economic MECHANISM, model, or system behavior. This is broad and includes: market equilibrium and price adjustment; incentives, strategic behavior, and game-theoretic interaction; growth, development, and business-cycle dynamics; labor, trade, monetary, and fiscal mechanisms; feedback, shocks, and their propagation; auctions, matching, and market design; and theoretical OR empirical/econometric models that identify a causal economic relationship or mechanism.

REJECT the paper (NO) only if it has essentially NO economic mechanism content: a pure statistical/estimation methodology paper with no economic question, pure data description or measurement with no mechanism or model, an accounting/reporting document, or a paper misclassified into economics whose real subject is another field.

Abstract:
{abstract}

Answer YES or NO only. No explanation."""

# FINANCE (OpenAlex subfield 2003, "Finance") — BROAD mechanism filter, companion to
# ECONOMICS_RELEVANCE_PROMPT after the economics_finance split (2026-07-04).
FINANCE_RELEVANCE_PROMPT = """You are a relevance filter for a FINANCE research database. The database studies how financial systems, markets, and instruments BEHAVE — financial mechanisms, models, and causal structure.

ACCEPT the paper (YES) if it reports a finding about a financial MECHANISM, model, or market behavior. This is broad and includes: asset-price dynamics and price formation; market microstructure and trading; risk, systemic risk, contagion, and cascades; liquidity, funding, banking, and credit dynamics; portfolio choice, hedging, and derivatives mechanisms; volatility and return dynamics; corporate-finance mechanisms (capital structure, investment, governance) that describe how a financial system responds; and theoretical OR empirical models that identify a financial mechanism.

REJECT the paper (NO) only if it has essentially NO financial mechanism content: a pure statistical/estimation methodology paper with no financial question, pure data description with no mechanism or model, an accounting/valuation reporting document with no system behavior, or a paper misclassified into finance whose real subject is another field.

Abstract:
{abstract}

Answer YES or NO only. No explanation."""

# BROADENED 2026-07-05: old prompt rejected 79% of LLM'd candidates (social stalled at
# 785/900). Now accepts any collective/social-dynamics mechanism; rejects only single-
# individual studies, pure description, or non-social misclassifications. (epi exclude_keywords
# backstop still applies at the config level.)
SOCIAL_RELEVANCE_PROMPT = """You are a relevance filter for a SOCIAL DYNAMICS / collective-behavior research database. The database studies how behavior, information, and states SPREAD and change across populations — social mechanisms, dynamics, and causal structure.

ACCEPT the paper (YES) if it reports a finding about a collective/social MECHANISM, model, or system behavior. This is broad and includes: diffusion of information/innovations/behavior; opinion dynamics and polarization; collective action and cooperation; social contagion and cascades; tipping points and norm change; network structure and its effect on spread; crowd and herding dynamics; and theoretical OR empirical models of collective social dynamics.

REJECT the paper (NO) only if it has essentially NO collective-mechanism content: a single-individual psychology study with no population dynamics, a purely descriptive survey/demographic report with no mechanism, a policy/ethics/normative argument, pure machine-learning on social data, or a paper misclassified into social dynamics whose real subject is another field.

Abstract:
{abstract}

Answer YES or NO only. No explanation."""

CHEMISTRY_RELEVANCE_PROMPT = """You are a relevance filter for a REACTION-DYNAMICS chemistry database.

The database accepts papers that study chemical systems as DYNAMICAL systems at a mechanistic level: oscillating reactions (e.g. Belousov-Zhabotinsky), autocatalysis and chain reactions, reaction-diffusion pattern formation, bistability and ignition/criticality thresholds, and feedback within reaction networks.

The database does NOT accept:
- Synthesis / preparation papers: primary subject is making a compound or material
- Analytical chemistry: primary subject is measuring, detecting, or characterizing a substance
- Structure determination: primary subject is the structure of a molecule
- Pure quantum/computational chemistry of a single molecule with no system dynamics
- Materials fabrication or drug-discovery papers

Answer YES only if BOTH are true:
1. The primary system is a chemical reaction system studied for its DYNAMICS — oscillation, autocatalytic amplification, reaction-diffusion spread, threshold/bistability, or feedback
2. It reports an original experimental or modeling finding about that dynamical MECHANISM, not a synthesis, measurement, or structure result

Abstract:
{abstract}

Answer YES or NO only. No explanation."""

# Added 2026-07-08 (PLAN_domain_expansion_ai_cs_biology). BROAD mechanism prompts per the
# structural_mechanics/economics_finance lesson: the topic/subfield filter already narrows the
# fetch, so the prompt must NOT act as a second narrow filter — accept any mechanism/dynamic,
# reject only clear non-mechanism (benchmark/application/characterization) or other-domain content.
AI_ML_RELEVANCE_PROMPT = """You are a relevance filter for an AI / MACHINE LEARNING research database. The database studies how learning systems, algorithms, and networks BEHAVE — computational mechanisms, dynamics, and causal structure.

ACCEPT the paper (YES) if it reports a finding about a mechanism, model, or system behavior. This is broad and includes: neural-network training and representation dynamics; optimization, search, and metaheuristic algorithms; reinforcement learning and reward/credit-assignment dynamics; graph/network propagation and message passing; activation thresholds, phase transitions, and criticality; feedback, convergence, and stability; and emergent collective behavior of interacting agents.

REJECT the paper (NO) only if it has essentially NO mechanism content: a pure benchmark/leaderboard or engineering-application paper reporting only accuracy numbers with no mechanistic insight, a dataset or software/tooling paper, a pure hardware/systems paper, or a paper misclassified whose real subject is another field.

Abstract:
{abstract}

Answer YES or NO only. No explanation."""

BIOLOGY_RELEVANCE_PROMPT = """You are a relevance filter for a BIOPHYSICS / BIOLOGICAL-MECHANISM research database. The database studies how biological molecules, cells, and structures BEHAVE physically — biophysical mechanisms, dynamics, and causal structure.

ACCEPT the paper (YES) if it reports a finding about a biophysical mechanism, model, or system behavior. This is broad and includes: molecular-motor and protein-folding dynamics; membrane, ion-channel, and mechanotransduction dynamics; biomechanics and load-bearing/impact/adhesion/locomotion biology (bone, tendon, gecko/insect adhesion, skull impact); self-assembly and molecular organization; reaction-diffusion and biological pattern formation; and feedback, oscillation, or threshold behavior in biological systems.

REJECT the paper (NO) only if it has essentially NO biophysical mechanism: a pure clinical/medical-outcome paper, a pure sequencing/omics/descriptive paper, or a paper whose real subject belongs to an adjacent existing domain — ecology (population/ecosystem dynamics), neuroscience (neural circuits/plasticity), or immunology (immune signaling) — or a paper misclassified whose real subject is another field.

Abstract:
{abstract}

Answer YES or NO only. No explanation."""

# --------------------------------------------------
# DOMAIN CONFIGURATION
# --------------------------------------------------

# Domains already fully ingested + processed through pass1/2/3 + embeddings.
# By default `main` SKIPS these so a run doesn't waste OpenAlex/DeepSeek calls
# re-fetching them. Re-run one explicitly with `--domains <name> --force`.
# Full re-ingest domain configuration (2026-07-04) — OpenAlex Topics/subfield redesign,
# validated by the domain pilot (scripts/domain_pilot_ingest.py) and finalized in
# PLAN_full_reingest_domain_config_2026-07-04.md. Replaces the legacy concepts.id-based
# config (see git history for the old DOMAINS). Each domain filters OpenAlex by
# `filter_key`:`filter_ids` — primary_topic.subfield.id for the six subfield-scoped domains,
# primary_topic.id for the five topic-scoped ones — instead of concepts.id. relevance_prompt
# keeps each domain's existing discriminating prompt (confirmed correct in the plan's v1.1 log).
# claim_priority orders ambiguous-paper claiming within a run: geophysics (1) runs before
# materials_science (2) so the more-restrictive geophysics prompt claims a shared rock-friction
# paper first; existing_ids threading in main() makes the earlier domain win it (plan §1.2).
COMPLETED_DOMAINS = set()  # full re-ingest wipes the DB first, so no domain is pre-skipped

DOMAINS = {
    "immunology": {
        "filter_key": "primary_topic.subfield.id", "filter_ids": ["2403"],
        "exclude_keywords": ["clinical trial", "case report", "patient cohort"],
        "use_relevance_filter": True, "relevance_prompt": "immunology",
        "target_count": 900,
    },
    "neuroscience": {
        "filter_key": "primary_topic.subfield.id", "filter_ids": ["2804"],
        "exclude_keywords": ["clinical trial", "case report", "questionnaire survey"],
        "use_relevance_filter": True, "relevance_prompt": "neuroscience",
        "target_count": 900,
    },
    "ecology": {
        "filter_key": "primary_topic.subfield.id", "filter_ids": ["2303"],
        "exclude_keywords": ["agricultural yield", "crop management", "livestock"],
        "use_relevance_filter": True, "relevance_prompt": "ecology",
        # require_ecology_filter dropped 2026-07-05: the keyword pre-gate rejected 52% before
        # the LLM even saw them (a big reason ecology stalled at 231/900). The broadened
        # ecology prompt now does the judging.
        "target_count": 900,
    },
    "geophysics": {
        "filter_key": "primary_topic.subfield.id", "filter_ids": ["1908"],
        "exclude_keywords": [
            "geochemical", "isotope", "mineral", "magma", "volcano",
            "hydrothermal", "geochemistry", "petrology", "crystallography",
            "petroleum", "reservoir", "oil", "gas", "hydraulic fracturing",
            "fracking", "wellbore", "borehole", "drilling",
            "seismic survey", "seismic exploration", "seismic reflection",
            "seismic wave", "earthquake prediction", "tectonic",
            "soil", "clay", "sand", "consolidation", "liquefaction",
        ],
        "use_relevance_filter": True, "relevance_prompt": "geophysics",
        "target_count": 900,
        "claim_priority": 1,  # runs before materials_science — plan §1.2
    },
    "mechanical_engineering": {
        "filter_key": "primary_topic.subfield.id", "filter_ids": ["2210"],
        "exclude_keywords": [
            "clinical", "patient", "medical", "therapeutic",
            "genome", "gene", "protein", "biological cell",
            "pharmacology", "drug delivery",
        ],
        "use_relevance_filter": True, "relevance_prompt": "mechanical",
        # NOTE 2026-07-06: mechanism include-keyword gate piloted and REJECTED (Task A of
        # PLAN_corpus_test_and_tweak_roadmap) — dry-run pre-LLM rejection 65% (over the 52% ecology
        # red line) and only +10pp discrimination between mechanism-rich and non-rich papers. See
        # MEASUREMENT_RESULTS_mechanism_keyword_gate_2026-07-06.md.
        "target_count": 900,
    },
    "materials_science": {
        "filter_key": "primary_topic.subfield.id", "filter_ids": ["2211"],
        "exclude_keywords": [
            "clinical", "patient", "medical", "therapeutic",
            "genome", "gene", "protein", "biological cell",
            "pharmacology", "drug delivery",
            "geochemical", "mineral", "magma", "volcano", "petrology",
            "in-situ rock", "natural rock", "field outcrop",
        ],
        "use_relevance_filter": True, "relevance_prompt": "materials",
        # NOTE 2026-07-06: mechanism include-keyword gate piloted and REJECTED (Task A of
        # PLAN_corpus_test_and_tweak_roadmap) — the gate was ANTI-discriminative here (-3pp: it kept
        # non-mechanism papers slightly MORE than mechanism-rich ones, because deformation/load/
        # stress vocabulary is generic to all materials abstracts) while dropping 42% of already-
        # mechanism-rich papers. See MEASUREMENT_RESULTS_mechanism_keyword_gate_2026-07-06.md.
        "target_count": 900,
        "claim_priority": 2,  # runs after geophysics — plan §1.2
    },
    "psycholinguistics": {
        "filter_key": "primary_topic.id", "filter_ids": ["T10465", "T11587"],
        "exclude_keywords": [],
        "use_relevance_filter": True, "relevance_prompt": "psycholinguistics",
        "target_count": 900,
    },
    "epidemiology": {
        "filter_key": "primary_topic.id", "filter_ids": ["T10482", "T10410"],
        "exclude_keywords": ["opinion dynamics", "social contagion", "information cascade"],
        "use_relevance_filter": True, "relevance_prompt": "epidemiology",
        "target_count": 900,
    },
    # Split from the old "economics_finance" (2026-07-04): that domain combined two
    # OpenAlex subfields under one narrow systemic-risk prompt and rejected legitimate
    # economics/econometrics at 93%. Now two OpenAlex-subfield-aligned domains, each with
    # a BROAD mechanism prompt. filter_key is subfield.id (not topic.id) to take the whole
    # subfield, matching how the other subfield-based domains are scoped.
    "economics": {
        "filter_key": "primary_topic.subfield.id", "filter_ids": ["2002"],
        "exclude_keywords": [],
        "use_relevance_filter": True, "relevance_prompt": "economics",
        # NOTE 2026-07-06: a mechanism include-keyword gate was piloted here (Task A of
        # PLAN_corpus_test_and_tweak_roadmap) and REJECTED — the dry-run showed the keyword gate
        # dropped 68% of economics papers that are already mechanism-rich (have a pass_3 family)
        # and discriminated mechanism-rich vs non-rich by only +11pp. See
        # MEASUREMENT_RESULTS_mechanism_keyword_gate_2026-07-06.md. Do not re-add without new evidence.
        "target_count": 900,
    },
    "finance": {
        "filter_key": "primary_topic.subfield.id", "filter_ids": ["2003"],
        "exclude_keywords": [],
        "use_relevance_filter": True, "relevance_prompt": "finance",
        "target_count": 900,
    },
    "social_dynamics": {
        "filter_key": "primary_topic.id", "filter_ids": ["T12592", "T10064", "T12659"],
        "exclude_keywords": [
            "disease", "epidemic", "pathogen", "infection", "outbreak",
            "R0", "basic reproduction number",
        ],
        "use_relevance_filter": True, "relevance_prompt": "social",
        "target_count": 900,
    },
    "chemistry": {
        "filter_key": "primary_topic.id", "filter_ids": ["T11187", "T13253"],
        "exclude_keywords": [],
        "use_relevance_filter": True, "relevance_prompt": "chemistry",
        "target_count": 900,
    },
    # Added 2026-07-05 (PLAN_structural_mechanics_domain_2026-07-05.md) to refill the
    # hierarchical_load_distribution family (was 4 papers corpus-wide). Topic-scoped (not the
    # noisy whole 2205 subfield): T11115 Topology Optimization, T12487 Structural Engineering
    # & Vibration, T12940 Structural Engineering & Materials. Broad prompt per plan §2.
    # Runs after all existing domains, so existing_ids threading skips any paper already in the
    # corpus (dedup / claim-priority vs materials_science & mechanical_engineering).
    "structural_mechanics": {
        "filter_key": "primary_topic.id", "filter_ids": ["T11115", "T12487", "T12940"],
        "exclude_keywords": [
            "soil", "geotechnical", "foundation", "groundwater", "hydraulic conductivity",
            "slope stability", "embankment", "tunnel", "pavement", "dam ",
        ],
        "use_relevance_filter": True, "relevance_prompt": "structural",
        # NOTE 2026-07-06: mechanism include-keyword gate piloted (Task A of
        # PLAN_corpus_test_and_tweak_roadmap) — here it was near-a-no-op (kept 89% of mechanism-rich,
        # 85% of non-rich, +4pp discrimination), so not worth the complexity. Task A shelved corpus-
        # wide; purity to be addressed by relabel/prune instead. See
        # MEASUREMENT_RESULTS_mechanism_keyword_gate_2026-07-06.md.
        "target_count": 900,
    },
    # Added 2026-07-08 (PLAN_domain_expansion_ai_cs_biology). Topic-list scope (not the noisy 9.6M
    # whole AI subfield 1702), mirroring structural_mechanics: T10320 Neural Networks, T10036 Advanced
    # NN Applications, T10462 Reinforcement Learning, T10100 Metaheuristic Optimization, T10963
    # Advanced Optimization. 464k works; captures 4/7 resolved citation-lineage papers (Rosenblatt,
    # Dorigo, van Hasselt, Goldberg). No overlap with existing domains (distinct topic IDs).
    "ai_ml": {
        "filter_key": "primary_topic.id",
        "filter_ids": ["T10320", "T10036", "T10462", "T10100", "T10963"],
        "exclude_keywords": [],
        "use_relevance_filter": True, "relevance_prompt": "ai_ml",
        "target_count": 900,
    },
    # Biophysics subfield 1304 (354k) — mechanism-rich (molecular motors, membrane/protein dynamics,
    # biomechanics/biomimicry: bone, tendon, gecko adhesion, skull impact), unlocks the woodpecker/
    # gecko seed queries. Zero overlap with the 3 existing bio-adjacent domains BY CONSTRUCTION:
    # they use different subfields/topics (ecology 2303, neuroscience 2804, immunology 2403) and a
    # paper has exactly one primary_topic→subfield. Prompt also defers to them explicitly.
    "biology": {
        "filter_key": "primary_topic.subfield.id",
        "filter_ids": ["1304"],
        "exclude_keywords": [],
        "use_relevance_filter": True, "relevance_prompt": "biology",
        "target_count": 900,
    },
}

# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def reconstruct_abstract(inverted_index):
    if not inverted_index:
        return None
    words = {}
    for word, positions in inverted_index.items():
        for pos in positions:
            words[pos] = word
    return " ".join(words[i] for i in sorted(words.keys()))

# --- Venue / author / open-access metadata (§8/§11/§12) --------------------
# Pulled from the OpenAlex works response (no extra call). venue_citedness (2yr
# mean citedness) lives on the SOURCE entity, not the work, so it's resolved via
# a small cached sources lookup in fill_venue_citedness().
_VENUE_CITEDNESS_CACHE = {}   # source_id -> 2yr mean citedness (or None)


def _short_oid(oid):
    return (oid or "").rstrip("/").split("/")[-1] or None


def extract_openalex_metadata(work):
    """Return the venue/author/OA fields for a papers-table row (minus citedness)."""
    src = (work.get("primary_location") or {}).get("source") or {}
    oa = work.get("open_access") or {}
    return {
        "journal":     src.get("display_name"),
        "publisher":   src.get("host_organization_name"),
        "venue_type":  src.get("type"),
        "_source_id":  _short_oid(src.get("id")),   # transient: dropped before insert
        "is_oa":       oa.get("is_oa"),
        "oa_status":   oa.get("oa_status"),
        "oa_url":      oa.get("oa_url"),
        "authors":     [a["author"]["display_name"]
                        for a in (work.get("authorships") or []) if a.get("author")],
        "venue_citedness": None,
    }


def fill_venue_citedness(rows):
    """Fill venue_citedness on a list of paper rows (in place) via a cached
    OpenAlex sources lookup, then strip the transient _source_id key."""
    need = sorted({r["_source_id"] for r in rows
                   if r.get("_source_id") and r["_source_id"] not in _VENUE_CITEDNESS_CACHE})
    for i in range(0, len(need), 50):
        batch = need[i:i + 50]
        url = "https://api.openalex.org/sources"
        params = {"filter": f"ids.openalex:{'|'.join(batch)}",
                  "select": "id,summary_stats", "per-page": 50,
                  "mailto": OPENALEX_MAILTO}
        try:
            data = requests.get(url, params=params, timeout=45).json()
            for s in data.get("results", []):
                _VENUE_CITEDNESS_CACHE[_short_oid(s["id"])] = \
                    (s.get("summary_stats") or {}).get("2yr_mean_citedness")
        except Exception as e:
            print(f"  ⚑ venue citedness lookup failed: {e}")
        for sid in batch:                       # cache misses -> None (don't retry every page)
            _VENUE_CITEDNESS_CACHE.setdefault(sid, None)
    for r in rows:
        sid = r.pop("_source_id", None)
        r["venue_citedness"] = _VENUE_CITEDNESS_CACHE.get(sid)


def safe_truncate(text, max_chars=2000):
    """Truncate at sentence boundary, preserving complete sentences up to max_chars."""
    if not text or len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    last_period = max(
        truncated.rfind(". "),
        truncated.rfind("! "),
        truncated.rfind("? ")
    )
    if last_period > max_chars // 2:
        return truncated[:last_period + 1]
    return truncated

def is_non_research_title(title):
    if not title:
        return False
    title_lower = title.lower().strip()
    for pattern in NON_RESEARCH_STARTSWITH:
        if title_lower.startswith(pattern):
            return True
    for pattern in NON_RESEARCH_CONTAINS:
        if pattern in title_lower:
            return True
    return False

def has_any_keyword(text, keywords):
    """Substring match - used for inclusion filters."""
    text_lower = text.lower()
    return any(kw.lower() in text_lower for kw in keywords)

def has_excluded_keywords(text, keywords):
    """Substring match - used for exclusion filters. Aggressive by design."""
    text_lower = text.lower()
    return any(kw.lower() in text_lower for kw in keywords)



def passes_ecology_include_filter(abstract):
    """Requires at least one ecology dynamics keyword."""
    return has_any_keyword(abstract, ECOLOGY_INCLUDE_KEYWORDS)

# ── Relevance-verdict log (PLAN_ml_relevance_gate_2026-07-06 Phase 0). Append-only, thread-safe,
#    non-fatal, disableable via PUZZLE_RELEVANCE_LOG=off. Every LLM relevance call logs its
#    (title, FULL abstract, domain, prompt_type, raw YES/NO, passed, errored) so a correctly-labeled
#    training set for the ML relevance gate accumulates for free on every future ingest/dry-run.
#    Mirrors the match_fidelity_judge.py v1.1 flywheel pattern. ──
_RELEVANCE_MODEL = "deepseek-v4-flash"
_REL_LOG_PATH = os.getenv(
    "PUZZLE_RELEVANCE_LOG_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "relevance_verdicts.sqlite"))
_REL_LOG_LOCK = threading.Lock()
_REL_LOG_DDL = """CREATE TABLE IF NOT EXISTS relevance_verdicts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    model TEXT NOT NULL,
    paper_id TEXT,
    domain TEXT,
    prompt_type TEXT,
    title TEXT,
    abstract TEXT,
    raw_answer TEXT,
    passed INTEGER,
    errored INTEGER
)"""


def _log_relevance_verdict(paper_id, domain, prompt_type, title, abstract, raw_answer, passed, errored):
    """Append one relevance verdict to data/relevance_verdicts.sqlite. Never raises.

    paper_id (the OpenAlex work id) is logged so Phase 2 can dedup labels across repeated dry-run
    passes (a dry-run writes nothing to `papers`, so the same candidates get re-fetched and re-judged
    on every run) and can join accepted papers back to pass_3/embeddings.
    """
    if os.getenv("PUZZLE_RELEVANCE_LOG", "on").lower() in ("off", "0", "false"):
        return
    try:
        with _REL_LOG_LOCK:
            con = sqlite3.connect(_REL_LOG_PATH, timeout=10)
            try:
                con.execute(_REL_LOG_DDL)
                con.execute(
                    "INSERT INTO relevance_verdicts (ts, model, paper_id, domain, prompt_type, "
                    "title, abstract, raw_answer, passed, errored) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (datetime.now(timezone.utc).isoformat(), _RELEVANCE_MODEL, paper_id, domain,
                     prompt_type, title, abstract, raw_answer, int(bool(passed)), int(bool(errored))))
                con.commit()
            finally:
                con.close()
    except Exception as e:
        print(f"  [relevance-log] non-fatal: could not log verdict ({e})", file=sys.stderr)


def passes_relevance_filter(abstract, title, prompt_type="standard", domain=None, paper_id=None):
    """LLM-based relevance filter.

    Returns (passed, errored, usage): errored=True means the DeepSeek call failed and
    we defaulted to pass — counted separately so an outage during an unattended
    run is visible in the filter breakdown instead of silently degrading corpus
    quality (PLAN_ingest_hardening_2026-07-03.md Task 6). usage is a dict with
    cache_hit_tokens/cache_miss_tokens/completion_tokens (zeros if errored) —
    added per PLAN_relevance_filter_cost_test_2026-07-04.md §3.2 to measure real
    DeepSeek prompt-cache behavior instead of assuming 100% cache-miss pricing.
    """
    try:
        combined = f"Title: {title}\n\nAbstract: {safe_truncate(abstract, 2000)}"

        if prompt_type == "ecology":
            prompt = ECOLOGY_RELEVANCE_PROMPT.replace("{abstract}", combined)      
        elif prompt_type == "immunology":
            prompt = IMMUNOLOGY_RELEVANCE_PROMPT.replace("{abstract}", combined)
        elif prompt_type == "psycholinguistics":
            prompt = PSYCHOLINGUISTICS_RELEVANCE_PROMPT.replace("{abstract}", combined)
        elif prompt_type == "neuroscience":
            prompt = NEUROSCIENCE_RELEVANCE_PROMPT.replace("{abstract}", combined)
        elif prompt_type == "epidemiology":
            prompt = EPIDEMIOLOGY_RELEVANCE_PROMPT.replace("{abstract}", combined)
        elif prompt_type == "geophysics":
            prompt = GEOPHYSICS_RELEVANCE_PROMPT.replace("{abstract}", combined)
        elif prompt_type == "mechanical":
            prompt = MECHANICAL_RELEVANCE_PROMPT.replace("{abstract}", combined)
        elif prompt_type == "materials":
            prompt = MATERIALS_RELEVANCE_PROMPT.replace("{abstract}", combined)
        elif prompt_type == "economics":
            prompt = ECONOMICS_RELEVANCE_PROMPT.replace("{abstract}", combined)
        elif prompt_type == "finance":
            prompt = FINANCE_RELEVANCE_PROMPT.replace("{abstract}", combined)
        elif prompt_type == "social":
            prompt = SOCIAL_RELEVANCE_PROMPT.replace("{abstract}", combined)
        elif prompt_type == "chemistry":
            prompt = CHEMISTRY_RELEVANCE_PROMPT.replace("{abstract}", combined)
        elif prompt_type == "structural":
            prompt = STRUCTURAL_RELEVANCE_PROMPT.replace("{abstract}", combined)
        elif prompt_type == "ai_ml":
            prompt = AI_ML_RELEVANCE_PROMPT.replace("{abstract}", combined)
        elif prompt_type == "biology":
            prompt = BIOLOGY_RELEVANCE_PROMPT.replace("{abstract}", combined)
        else:
            prompt = STANDARD_RELEVANCE_PROMPT.replace("{abstract}", combined)

        response = relevance_client.chat.completions.create(
            model="deepseek-v4-flash",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=5,
            # deepseek-v4-flash defaults to thinking mode, which burns max_tokens on hidden
            # reasoning tokens and returns empty content — must force non-thinking to match
            # deepseek-chat's behavior (api-docs.deepseek.com/guides/thinking_mode).
            extra_body={"thinking": {"type": "disabled"}},
        )
        usage = getattr(response, "usage", None)
        usage_out = {
            "cache_hit_tokens": getattr(usage, "prompt_cache_hit_tokens", 0) if usage else 0,
            "cache_miss_tokens": getattr(usage, "prompt_cache_miss_tokens", 0) if usage else 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) if usage else 0,
        }
        answer = response.choices[0].message.content.strip().upper()
        passed = answer.startswith("YES")
        # Phase 0 flywheel: log the full (untruncated) abstract + verdict for later classifier training.
        _log_relevance_verdict(paper_id, domain, prompt_type, title, abstract, answer, passed, errored=False)
        return passed, False, usage_out
    except Exception as e:
        print(f"  Relevance filter error: {e} - defaulting to pass")
        _log_relevance_verdict(paper_id, domain, prompt_type, title, abstract, "ERROR", passed=True, errored=True)
        return True, True, {"cache_hit_tokens": 0, "cache_miss_tokens": 0, "completion_tokens": 0}

# --------------------------------------------------
# ML RELEVANCE PRE-GATE (PLAN_ml_relevance_gate_2026-07-06 Phase 3)
#
# Off by default; enable with PUZZLE_RELEVANCE_GATE=classifier. Scores each candidate's title+abstract
# with the trained per-domain bge-large logistic classifier (models/relevance_gate/) and drops those
# below the domain's calibrated threshold BEFORE the expensive LLM relevance call — the cost-saving
# pre-filter that replaces the rejected keyword include-gate (which dropped 40-68% of GOOD papers /
# was anti-discriminative for materials; MEASUREMENT_RESULTS_mechanism_keyword_gate_2026-07-06.md).
# The classifier beat it decisively (discr +0.69/+0.78/+0.72, AUC 0.94-0.96;
# MEASUREMENT_RESULTS_ml_relevance_gate_phase2_2026-07-06.md). Heavy deps (torch/sentence-transformers/
# joblib) are imported only when the flag is on, so ingest ships byte-identical when off.
# --------------------------------------------------
_GATE_DIR = os.getenv("PUZZLE_RELEVANCE_GATE_DIR",
                      os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "relevance_gate"))
_gate_state = {"loaded": False, "models": {}, "bge": None}


def _relevance_gate_enabled():
    return os.getenv("PUZZLE_RELEVANCE_GATE", "off").lower() == "classifier"


def _load_relevance_gate():
    if _gate_state["loaded"]:
        return
    _gate_state["loaded"] = True
    import json
    import joblib
    from sentence_transformers import SentenceTransformer
    with open(os.path.join(_GATE_DIR, "manifest.json")) as f:
        manifest = json.load(f)
    for dom, meta in manifest.items():
        clf = joblib.load(os.path.join(_GATE_DIR, meta["model_file"]))
        _gate_state["models"][dom] = (clf, float(meta["threshold"]))
    # CPU by default: matches how the models were trained and avoids the MPS encode deadlock seen
    # during Phase 2. Override with PUZZLE_GATE_DEVICE=mps/cuda if the host handles it.
    _gate_state["bge"] = SentenceTransformer("BAAI/bge-large-en-v1.5",
                                             device=os.getenv("PUZZLE_GATE_DEVICE", "cpu"))
    print(f"  🤖 ML relevance gate ON for domains {sorted(_gate_state['models'])}")


def classifier_prefilter(candidates, domain, counts):
    """Drop candidates the trained gate scores below the domain threshold, before the LLM call.
    No-op unless PUZZLE_RELEVANCE_GATE=classifier AND a model exists for this domain. The text
    (title\\n\\nabstract) and normalize_embeddings must match train_relevance_gate.py exactly."""
    if not _relevance_gate_enabled() or not candidates:
        return candidates
    _load_relevance_gate()
    entry = _gate_state["models"].get(domain)
    if entry is None:
        return candidates  # no model for this domain → behave exactly as before (LLM decides)
    clf, threshold = entry
    texts = [f"{c['title'] or ''}\n\n{c['abstract'] or ''}".strip() for c in candidates]
    X = _gate_state["bge"].encode(texts, batch_size=32, show_progress_bar=False,
                                  normalize_embeddings=True)
    probs = clf.predict_proba(X)[:, 1]
    kept = []
    for c, p in zip(candidates, probs):
        if p >= threshold:
            kept.append(c)
        else:
            counts["failed_classifier_gate"] += 1
    return kept

# --------------------------------------------------
# FETCH FUNCTION
# --------------------------------------------------

def fetch_papers(domain, config, target_count=500, existing_ids=None, dry_run=False):
    # dry_run added 2026-07-06 (PLAN_mechanism_keyword_gate_and_eval_scaffold §2.3): fetch +
    # OpenAlex + cheap filters + LLM relevance run for real, but nothing is written to the papers
    # table — so the include-gate's acceptance rate can be piloted before a production re-ingest.
    if existing_ids is None:
        existing_ids = set()

    exclude_keywords = config.get("exclude_keywords", [])
    use_relevance_filter = config.get("use_relevance_filter", False)
    relevance_prompt = config.get("relevance_prompt", "standard")
    require_animal_filter = config.get("require_animal_filter", False)
    require_ecology_filter = config.get("require_ecology_filter", False)
    include_keywords = config.get("include_keywords", [])
    require_include = config.get("require_include", False)
    # Hard ceiling on candidates examined, so a low-yield domain stops instead of
    # grinding for hours on DeepSeek rejections. Per-domain overridable.
    max_candidates = config.get("max_candidates", 6000)

    # OpenAlex works filter: new topic/subfield redesign uses filter_key:filter_ids
    # (primary_topic.subfield.id / primary_topic.id); legacy config used concepts.id.
    filter_key = config.get("filter_key")
    filter_ids = config.get("filter_ids")
    if filter_key and filter_ids:
        openalex_filter = f"{filter_key}:{'|'.join(filter_ids)}"
    else:
        openalex_filter = f"concepts.id:{'|'.join(config['concept_ids'])}"

    papers = []
    seen_ids = set(existing_ids)
    cursor = "*"

    counts = {
        "fetched": 0,
        "duplicate": 0,
        "no_abstract": 0,
        "non_research_title": 0,
        "failed_animal_filter": 0,
        "failed_ecology_filter": 0,
        "failed_include_filter": 0,
        "failed_classifier_gate": 0,
        "excluded_keywords": 0,
        "failed_relevance": 0,
        "relevance_filter_errored": 0,
        "inserted_batches_failed": 0,
        "passed": 0,
        # DeepSeek usage capture for real measured cost (PLAN_relevance_filter_cost_test_2026-07-04.md)
        "cache_hit_tokens": 0,
        "cache_miss_tokens": 0,
        "completion_tokens": 0,
    }

    start_time = time.time()
    flushed = 0          # papers[:flushed] already persisted (Task 3)
    last_heartbeat = 0   # candidates examined at last heartbeat print (Task 5)

    def flush_pending(force=False):
        """Persist accepted-but-unflushed papers via batched upsert (Task 3)."""
        nonlocal flushed
        if len(papers) - flushed >= FLUSH_EVERY or (force and len(papers) > flushed):
            if dry_run:
                # Dry-run: never touch the papers table. Preview what WOULD have been
                # inserted (count + a few sample titles) instead (§2.3 step 3).
                pending = papers[flushed:]
                samples = [p.get("title", "") for p in pending[:3]]
                print(f"  🧪 [dry-run] would persist {len(pending)} papers "
                      f"({len(papers)} accepted so far). Sample titles:")
                for t in samples:
                    print(f"       · {t[:110]}")
                flushed = len(papers)
                return
            _, failed_rows = insert_papers(papers[flushed:], quiet=True)
            if failed_rows:
                counts["inserted_batches_failed"] += failed_rows
            print(f"  💾 Persisted {len(papers) - flushed} papers "
                  f"({len(papers)} accepted so far)")
            flushed = len(papers)

    while len(papers) < target_count:
        url = "https://api.openalex.org/works"
        params = {
            "filter": f"{openalex_filter},has_abstract:true,type:article",
            "per-page": 200,
            "cursor": cursor,
            # 2026-07-10 (§8/§11/§12): also pull venue, authors, and open-access
            # from the same call so papers carry journal/author/OA metadata.
            "select": "id,title,abstract_inverted_index,doi,publication_year,"
                      "primary_location,authorships,open_access",
            "mailto": OPENALEX_MAILTO
        }
        if OPENALEX_API_KEY:
            params["api_key"] = OPENALEX_API_KEY

        # Bounded exponential backoff (Task 4): the old behavior slept 3s and
        # retried forever on ANY exception — indistinguishable from a hang on a
        # persistent failure (bad filter, revoked key, outage).
        data = None
        retry_delay = 3
        for attempt in range(1, MAX_FETCH_RETRIES + 1):
            try:
                response = requests.get(url, params=params, timeout=20)
                if response.status_code == 429:
                    wait = int(response.headers.get("Retry-After", retry_delay))
                    print(f"  Rate limited (429) - honoring Retry-After: {wait}s "
                          f"(attempt {attempt}/{MAX_FETCH_RETRIES})")
                    time.sleep(wait)
                    retry_delay = min(retry_delay * 2, 60)
                    continue
                response.raise_for_status()
                data = response.json()
                break
            except Exception as e:
                print(f"  API request failed (attempt {attempt}/{MAX_FETCH_RETRIES}): "
                      f"{e} - retrying in {retry_delay}s")
                time.sleep(retry_delay)
                retry_delay = min(retry_delay * 2, 60)
        if data is None:
            print(f"  ✗ OpenAlex fetch failed {MAX_FETCH_RETRIES} times in a row - "
                  f"stopping this domain with {len(papers)} accepted so far")
            break

        results = data.get("results", [])
        meta = data.get("meta", {})
        next_cursor = meta.get("next_cursor")

        if not results:
            print(f"  No more results from OpenAlex")
            break

        # Pass 1 over the page: cheap filters only, collecting the candidates
        # that still need the expensive LLM relevance check.
        candidates = []
        for work in results:
            paper_id = work["id"].split("/")[-1]
            title = work.get("title", "") or ""
            abstract = reconstruct_abstract(work.get("abstract_inverted_index"))

            counts["fetched"] += 1

            if paper_id in seen_ids:
                counts["duplicate"] += 1
                continue
            seen_ids.add(paper_id)

            if not abstract:
                counts["no_abstract"] += 1
                continue

            if is_non_research_title(title):
                counts["non_research_title"] += 1
                continue

            # Cheap inclusion filters run before expensive LLM relevance filter

            if require_ecology_filter and not passes_ecology_include_filter(abstract):
                counts["failed_ecology_filter"] += 1
                continue

            # Generic include filter (e.g. epidemiology transmission-dynamics gate):
            # require at least one mechanism keyword before the expensive LLM call.
            if require_include and not has_any_keyword(abstract, include_keywords):
                counts["failed_include_filter"] += 1
                continue

            # Keyword exclusion - applied to both abstract and title
            if has_excluded_keywords(abstract, exclude_keywords) or \
               has_excluded_keywords(title, exclude_keywords):
                counts["excluded_keywords"] += 1
                continue

            candidates.append({
                "paper_id": paper_id,
                "title": title,
                "abstract": abstract,
                "domain": domain,
                "doi": work.get("doi"),
                "year": work.get("publication_year"),
                "source": "openalex",
                # §8/§11/§12: venue/author/OA metadata from the same response.
                # _source_id is transient (resolved to venue_citedness at insert).
                **extract_openalex_metadata(work),
            })

        # ML pre-gate (Phase 3): drop low-probability candidates before the LLM call. No-op unless
        # PUZZLE_RELEVANCE_GATE=classifier and a model exists for this domain.
        candidates = classifier_prefilter(candidates, domain, counts)

        # Pass 2: LLM relevance filter, concurrent within the page (Task 7).
        # Upserts still happen only on the main thread after the pool finishes,
        # so worker count never multiplies simultaneous Supabase connections.
        # Worst case one page (~200 candidates) is evaluated past target_count —
        # bounded, and cheaper than serializing every call.
        if use_relevance_filter and candidates:
            with ThreadPoolExecutor(max_workers=RELEVANCE_WORKERS) as pool:
                verdicts = list(pool.map(
                    lambda c: passes_relevance_filter(
                        c["abstract"], c["title"], relevance_prompt,
                        domain=c["domain"], paper_id=c["paper_id"]),
                    candidates))
            for cand, (passed, errored, usage) in zip(candidates, verdicts):
                if errored:
                    counts["relevance_filter_errored"] += 1
                counts["cache_hit_tokens"] += usage["cache_hit_tokens"]
                counts["cache_miss_tokens"] += usage["cache_miss_tokens"]
                counts["completion_tokens"] += usage["completion_tokens"]
                if not passed:
                    counts["failed_relevance"] += 1
                    print(f"  ✗ Rejected: {cand['title'][:70]}")
                    continue
                if len(papers) < target_count:
                    counts["passed"] += 1
                    papers.append(cand)
        else:
            for cand in candidates:
                if len(papers) < target_count:
                    counts["passed"] += 1
                    papers.append(cand)

        # Persist progress so a crash/kill mid-domain keeps accepted work (Task 3)
        flush_pending()

        # Progress heartbeat (Task 5): visible status during long silent stretches
        if counts["fetched"] - last_heartbeat >= 200:
            last_heartbeat = counts["fetched"]
            elapsed = time.time() - start_time
            rate = counts["fetched"] / (elapsed / 60) if elapsed > 0 else 0
            rejected = counts["failed_relevance"]
            examined = max(counts["fetched"] - counts["duplicate"], 1)
            print(f"  ⏱ {len(papers)}/{target_count} accepted | "
                  f"{counts['fetched']} candidates examined "
                  f"({rejected} relevance-rejected, "
                  f"{counts['failed_relevance'] / examined:.0%} of non-dup) | "
                  f"{elapsed / 60:.1f} min elapsed | {rate:.0f} cand/min")

        if not next_cursor or next_cursor == cursor:
            print(f"  Reached end of OpenAlex results")
            break

        # SAFETY CAP: a low-yield domain (concepts that mostly fail the relevance
        # filter) would otherwise grind through tens of thousands of candidates —
        # one DeepSeek call each — chasing a target_count it can never reach.
        # Stop after max_candidates examined and report the partial result.
        if counts["fetched"] >= max_candidates:
            print(f"  ⚠ Hit max_candidates={max_candidates} after {counts['passed']} accepted "
                  f"(target {target_count}). Yield too low — stopping. "
                  f"Likely the concepts don't match this domain's relevance filter.")
            break

        cursor = next_cursor
        time.sleep(0.5)

    # Persist whatever's left below the flush threshold before reporting
    flush_pending(force=True)

    # Filter breakdown
    print(f"\n  Filter breakdown for {domain}:")
    print(f"    Fetched from OpenAlex  : {counts['fetched']}")
    print(f"    Duplicates (incl. DB)  : {counts['duplicate']}")
    print(f"    No abstract            : {counts['no_abstract']}")
    print(f"    Non-research title     : {counts['non_research_title']}")
    if require_animal_filter:
        print(f"    Failed animal filter   : {counts['failed_animal_filter']}")
    if require_ecology_filter:
        print(f"    Failed ecology filter  : {counts['failed_ecology_filter']}")
    if require_include:
        print(f"    Failed include filter  : {counts['failed_include_filter']}")
    if _relevance_gate_enabled():
        print(f"    Failed classifier gate : {counts['failed_classifier_gate']} "
              f"(ML pre-gate, dropped before LLM)")
    print(f"    Excluded by keywords   : {counts['excluded_keywords']}")
    if use_relevance_filter:
        candidate_total = max(
            counts['fetched'] - counts['duplicate'] - counts['no_abstract'] - counts['non_research_title'],
            1
        )
        rejection_rate = counts['failed_relevance'] / candidate_total
        print(f"    Failed relevance       : {counts['failed_relevance']} ({rejection_rate:.0%} of candidates)")
        if rejection_rate < 0.20:
            print(f"    ⚠ WARNING: Relevance rejection rate below 20% - filter may be too permissive")
        # Task 6: errored-and-defaulted-to-pass is quality degradation, not a pass
        print(f"    Relevance filter errors: {counts['relevance_filter_errored']} (defaulted to pass)")
        if counts['relevance_filter_errored'] > 0:
            print(f"    ⚠ WARNING: {counts['relevance_filter_errored']} papers passed WITHOUT "
                  f"a working relevance check (DeepSeek errors)")
    if counts["inserted_batches_failed"]:
        print(f"    ⚠ Rows in failed upsert batches: {counts['inserted_batches_failed']}")
    print(f"    Passed all filters     : {counts['passed']}")
    # pct_accepted = passed / fetched — the headline number to eyeball in --dry-run pilots
    # against the doc's note that ecology's old include-gate over-rejected 52% pre-LLM (§2.3 step 4).
    pct_accepted = counts["passed"] / max(counts["fetched"], 1)
    counts["pct_accepted"] = round(pct_accepted, 4)
    if dry_run:
        print(f"    🧪 [dry-run] pct_accepted   : {pct_accepted:.1%} "
              f"({counts['passed']} passed / {counts['fetched']} fetched) — NOTHING written to DB")

    # Real measured DeepSeek cost for this domain (cache-aware, not assumed).
    ch, cm, comp = counts["cache_hit_tokens"], counts["cache_miss_tokens"], counts["completion_tokens"]
    domain_cost = (ch * 0.0028 + cm * 0.14 + comp * 0.28) / 1e6
    cache_ratio = ch / (ch + cm) if (ch + cm) else 0.0
    counts["measured_cost_usd"] = round(domain_cost, 6)
    print(f"    DeepSeek cost          : ${domain_cost:.4f} "
          f"(cache-hit {cache_ratio:.0%} | {ch} hit / {cm} miss / {comp} completion tok)")

    return papers, counts

# --------------------------------------------------
# INSERT FUNCTION
# --------------------------------------------------

def insert_papers(papers, quiet=False):
    """Batched upsert: INSERT ... ON CONFLICT (paper_id) DO NOTHING.

    papers_pkey (PRIMARY KEY on paper_id) confirmed via Supabase MCP 2026-07-03
    (PLAN_ingest_hardening_2026-07-03.md Task 0), so the conflict target is safe.
    Replaces the old check-then-insert loop (one round trip per row, and a race
    against the pre-fetched existing_ids set) with chunked atomic upserts —
    Tasks 2+3. Returns (rows_sent_ok, rows_in_failed_batches).
    """
    if not papers:
        if not quiet:
            print("  No papers to insert")
        return 0, 0

    # §8/§12: resolve venue_citedness and strip the transient _source_id key so
    # the rows match the papers columns. Safe no-op for rows without the metadata.
    if any("_source_id" in p or "venue_citedness" in p for p in papers):
        fill_venue_citedness([p for p in papers if "_source_id" in p])
    for p in papers:
        p.pop("_source_id", None)

    ok = 0
    failed = 0
    for i in range(0, len(papers), 200):
        chunk = papers[i:i + 200]
        try:
            supabase.table("papers")\
                .upsert(chunk, on_conflict="paper_id", ignore_duplicates=True)\
                .execute()
            ok += len(chunk)
        except Exception as e:
            print(f"  Batch upsert failed ({len(chunk)} rows): {e}")
            failed += len(chunk)

    if not quiet:
        print(f"  Upserted: {ok} rows sent (duplicates ignored by DB) | "
              f"Failed batches: {failed} rows")
    return ok, failed

# --------------------------------------------------
# MAIN
# --------------------------------------------------

def select_domains(requested, force):
    """Decide which domains to run.
    - no --domains: every domain NOT in COMPLETED_DOMAINS (i.e. the new ones).
    - --domains a,b: exactly those (must exist). Completed ones need --force.
    """
    if requested:
        names = [d.strip() for d in requested.split(",") if d.strip()]
        unknown = [d for d in names if d not in DOMAINS]
        if unknown:
            sys.exit(f"Unknown domain(s): {unknown}. Valid: {sorted(DOMAINS)}")
        blocked = [d for d in names if d in COMPLETED_DOMAINS and not force]
        if blocked:
            sys.exit(f"{blocked} already complete. Re-run with --force to override.")
        chosen = names
    else:
        # default: only the not-yet-complete domains
        chosen = [d for d in DOMAINS if d not in COMPLETED_DOMAINS or force]
    # Order by claim_priority so the more-restrictive domain claims an ambiguous
    # paper first (geophysics before materials_science, plan §1.2). Stable sort
    # keeps dict order among domains that share the default priority.
    return sorted(chosen, key=lambda d: DOMAINS[d].get("claim_priority", 99))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="OpenAlex domain ingestion for Puzzle.")
    ap.add_argument("--domains", default="",
                    help="comma-separated domains to ingest (default: only not-yet-complete domains)")
    ap.add_argument("--force", action="store_true",
                    help="allow re-running domains marked COMPLETED")
    ap.add_argument("--target", type=int, default=0,
                    help="override target_count for this run (e.g. additive top-up: 900 - current). "
                         "0 = use each domain's configured target_count.")
    ap.add_argument("--list", action="store_true", help="list domains and exit")
    ap.add_argument("--dry-run", action="store_true",
                    help="fetch+filter (incl. LLM relevance) only, never write to the papers "
                         "table — pilot the include-gate acceptance rate before a real re-ingest")
    args = ap.parse_args()

    if args.list:
        print("Domains (✓ = complete, skipped by default):")
        for d in DOMAINS:
            mark = "✓" if d in COMPLETED_DOMAINS else " "
            cfg = DOMAINS[d]
            has_filter = bool(cfg.get("filter_ids")) or bool(cfg.get("concept_ids"))
            note = "  ⚠ no filter_ids/concept_ids set" if not has_filter else ""
            print(f"  [{mark}] {d}{note}")
        sys.exit(0)

    run_list = select_domains(args.domains, args.force)
    if not run_list:
        sys.exit("Nothing to ingest. All domains complete — use --domains <name> --force to re-run one.")

    try:
        existing_ids = fetch_all_paper_ids()
        print(f"Found {len(existing_ids)} papers already in database - will skip during fetch\n")
    except Exception as e:
        print(f"Could not fetch existing paper IDs: {e} - starting fresh\n")
        existing_ids = set()

    if args.dry_run:
        print("🧪 DRY RUN — fetch + filters + LLM relevance run for real, "
              "but NOTHING is written to the papers table.\n")
    print(f"Will ingest: {run_list}\n")
    run_summary = {"started_at": datetime.now(timezone.utc).isoformat(), "domains": {}}
    for domain in run_list:
        config = DOMAINS[domain]
        # Guard: refuse to run a domain with no OpenAlex filter configured.
        if not (config.get("filter_ids") or config.get("concept_ids")):
            print(f"⏭  Skipping '{domain}': no filter_ids/concept_ids set.\n")
            continue
        print(f"\n{'='*60}\nFetching: {domain}\n{'='*60}")
        target = args.target if args.target > 0 else config.get("target_count", 500)
        if args.target > 0:
            print(f"  (--target override: fetching up to {target} NEW acceptances this run)")
        papers, counts = fetch_papers(domain, config, target_count=target,
                                      existing_ids=existing_ids, dry_run=args.dry_run)
        # Papers are persisted incrementally inside fetch_papers (Task 3);
        # nothing left to insert here.
        print(f"\nFetched {len(papers)} clean papers for {domain} (persisted during fetch)")
        run_summary["domains"][domain] = {"accepted": len(papers), **counts}
        # Checkpoint the summary after every domain so progress/cost-so-far is
        # inspectable and survives a mid-run kill.
        try:
            with open("data/runs/full_reingest_summary_2026-07-04.json", "w") as f:
                json.dump(run_summary, f, indent=2)
        except Exception as e:
            print(f"  (could not write run summary: {e})")
        # Thread the dedup set forward so a later domain never re-fetches or
        # re-LLMs a paper an earlier domain in THIS run already claimed.
        existing_ids.update(p["paper_id"] for p in papers)

    print("\n" + "="*60)
    print("Ingestion complete")
    print("="*60)

    # Run-total measured DeepSeek cost + cache-hit ratio (real, not assumed).
    tot_hit = sum(d["cache_hit_tokens"] for d in run_summary["domains"].values())
    tot_miss = sum(d["cache_miss_tokens"] for d in run_summary["domains"].values())
    tot_comp = sum(d["completion_tokens"] for d in run_summary["domains"].values())
    tot_err = sum(d["relevance_filter_errored"] for d in run_summary["domains"].values())
    tot_cost = (tot_hit * 0.0028 + tot_miss * 0.14 + tot_comp * 0.28) / 1e6
    tot_ratio = tot_hit / (tot_hit + tot_miss) if (tot_hit + tot_miss) else 0.0
    run_summary["finished_at"] = datetime.now(timezone.utc).isoformat()
    run_summary["totals"] = {
        "measured_cost_usd": round(tot_cost, 4), "cache_hit_ratio": round(tot_ratio, 4),
        "cache_hit_tokens": tot_hit, "cache_miss_tokens": tot_miss,
        "completion_tokens": tot_comp, "relevance_filter_errored": tot_err,
    }
    print(f"  Total measured DeepSeek cost: ${tot_cost:.4f} | cache-hit {tot_ratio:.0%} | "
          f"{tot_err} relevance errors (defaulted to pass)")
    if tot_err > 0:
        print(f"  ⚠ WARNING: {tot_err} papers ingested WITHOUT a working relevance check — "
              f"possible contamination; review before trusting corpus purity.")

    try:
        for domain in run_list:
            count = supabase.table("papers").select("paper_id", count="exact").eq("domain", domain).execute()
            print(f"  {domain}: {count.count} papers")
            if domain in run_summary["domains"]:
                run_summary["domains"][domain]["db_count"] = count.count
    except Exception:
        pass

    try:
        with open("data/runs/full_reingest_summary_2026-07-04.json", "w") as f:
            json.dump(run_summary, f, indent=2)
        print("\n📊 Run summary written to data/runs/full_reingest_summary_2026-07-04.json")
    except Exception as e:
        print(f"  (could not write final run summary: {e})")