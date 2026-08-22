"""
mechanic_extract.py — Phase 1 of ontology v2: extract a structured causal graph per paper.

WHAT IT DOES (proof-of-concept, not a DB write yet)
  For a SAMPLE of papers it asks DeepSeek (temp 0, strict JSON) to extract, in the Hope et al. NAACL-2021
  schema, a small causal graph:
     entities[]                          # FREE-FORM (open vocab) — the breadth lever
     relations[{src,dst,rel_type,activity,sign,dynamics}]   # rel_type in {direct_mechanism, indirect_influence}
     topology_tags[]                     # Ross: mechanism|pathway|cascade|network  (soft, multi-label)
     dynamics_tags[]                     # complexity lexicon: threshold|pos/neg_feedback|oscillation|...
     neutral_view                        # ENTITY-SUPPRESSED sentence (what MAC will embed in later phases)
  The controlled vocab is loaded from ontology.yaml (single source of truth) and used to VALIDATE the tags;
  entities/activities are left free-form. This is the v2 "richer pass_3" content on a sample, so we can
  eyeball whether the structured representation is faithful BEFORE wiring it into the pipeline/DB.

USAGE (needs DEEPSEEK_API_KEY in .env; SUPABASE_* if pulling from DB):
  venv/bin/python experiments/mechanic_extract.py --from-db --n 15 --out experiments/extract_sample
  venv/bin/python experiments/mechanic_extract.py --input my_papers.json --out experiments/extract_sample
    where my_papers.json = [{ "paper_id":..., "domain":..., "title":..., "abstract":... }, ...]

OUTPUTS
  <out>.json   extracted graphs (raw, for inspection / later DB load)
  <out>.md     human-readable preview + a validation summary (clean vs invalid-tag rate)

Version Log
  0.1  2026-06-28  Claude (Cowork)  Initial Phase-1 extractor. DeepSeek + Hope schema + ontology.yaml
                   vocab validation. Sample-only, no DB writes (per integration outline: prove extraction
                   first, gate on the judge before wiring in).
"""

import os, json, argparse, sys
from openai import OpenAI
try:
    import yaml
except Exception:
    yaml = None
try:
    from dotenv import load_dotenv; load_dotenv()
except Exception:
    pass

client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")
# Configurable for the 2026-07-24 deepseek-chat retirement: set PUZZLE_DEEPSEEK_MODEL=deepseek-v4-flash
# (drop-in for the legacy non-thinking alias) for validation runs on the current model.
MODEL = os.getenv("PUZZLE_DEEPSEEK_MODEL", "deepseek-chat")


def load_vocab(path="ontology.yaml"):
    if yaml and os.path.exists(path):
        v = yaml.safe_load(open(path))
        return (set(v["relation_types"]), set(v["topologies"]), set(v["dynamics"]),
                {str(s) for s in v["signs"]}, v.get("version", "?"))
    # fallback if pyyaml/file missing — keep in sync with ontology.yaml
    return ({"direct_mechanism", "indirect_influence"},
            {"mechanism", "pathway", "cascade", "network"},
            {"threshold", "positive_feedback", "negative_feedback", "oscillation", "phase_transition", "none"},
            {"+", "-", "none"}, "fallback")


REL, TOPO, DYN, SIGN, VOCAB_VER = load_vocab()

SYSTEM = (
    "You are an information-extraction system for scientific abstracts. You output a small CAUSAL GRAPH of "
    "the paper's mechanism, using a fixed controlled vocabulary for tags and FREE-FORM text for entities and "
    "activity verbs. Be faithful to the abstract; do not invent relations from mere co-mention."
)

def prompt_for(title, abstract):
    return (
        f"TITLE: {title}\nABSTRACT: {abstract}\n\n"
        "Extract the paper's core mechanism as JSON with EXACTLY these keys:\n"
        '  "entities": [free-form noun phrases, the components],\n'
        '  "relations": [ {"src": entity, "dst": entity, '
        '"rel_type": one of ["direct_mechanism","indirect_influence"], '
        '"activity": free-form verb (e.g. amplify, bind, discriminate, buffer, diffuse, propagate), '
        '"sign": one of ["+","-","none"], '
        '"dynamics": subset of ["threshold","positive_feedback","negative_feedback","oscillation","phase_transition","none"] } ],\n'
        '  "topology_tags": subset of ["mechanism","pathway","cascade","network"] (the SHAPE of the causation; '
        'do NOT default to "mechanism" — use "cascade" for a trigger that propagates/amplifies down a chain, '
        '"network" for spread via many connections, "pathway" for a linear route something flows along; '
        'reserve "mechanism" for fine-grained interlocking parts where spatial arrangement matters),\n'
        '  "dynamics_tags": subset of ["threshold","positive_feedback","negative_feedback","oscillation","phase_transition","none"],\n'
        '  "neutral_view": ONE sentence describing the mechanism with NO domain-specific nouns '
        "(replace concrete entities with generic roles like 'a unit', 'a signal', 'a network'). This is the "
        "domain-neutral structural statement.\n"
        "Output ONLY the JSON object."
    )


def extract_one(title, abstract, temperature=0.0):
    for attempt in range(2):
        try:
            resp = client.chat.completions.create(
                model=MODEL, temperature=temperature, response_format={"type": "json_object"},
                messages=[{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": prompt_for(title, abstract)}],
            )
            return json.loads(resp.choices[0].message.content)
        except Exception as e:
            if attempt == 1:
                return {"_error": str(e)}
    return {"_error": "invalid json after retry"}


def _as_list(x):
    """Coerce a field that should be a list: None->[], "none"->["none"], list stays. The model sometimes
    returns dynamics/tags as a bare string; without this the validator iterates the string char-by-char."""
    if x is None:
        return []
    if isinstance(x, str):
        return [x] if x else []
    return list(x)


def normalize_graph(g):
    """In-place: make all list-typed fields actual lists (tags + each relation's dynamics)."""
    if "_error" in g:
        return g
    g["topology_tags"] = _as_list(g.get("topology_tags"))
    g["dynamics_tags"] = _as_list(g.get("dynamics_tags"))
    for r in g.get("relations", []) or []:
        r["dynamics"] = _as_list(r.get("dynamics"))
    return g


def validate(g):
    """Return list of vocab violations (tags outside ontology.yaml). Entities/activities are free-form."""
    bad = []
    for t in g.get("topology_tags", []) or []:
        if t not in TOPO: bad.append(f"topology:{t}")
    for t in g.get("dynamics_tags", []) or []:
        if t not in DYN: bad.append(f"dynamics:{t}")
    for r in g.get("relations", []) or []:
        if r.get("rel_type") not in REL: bad.append(f"rel_type:{r.get('rel_type')}")
        if str(r.get("sign")) not in SIGN: bad.append(f"sign:{r.get('sign')}")
        for d in (r.get("dynamics") or []):
            if d not in DYN: bad.append(f"edge_dynamics:{d}")
    return bad


def load_papers(args):
    if args.input:
        return json.load(open(args.input))[: args.n]
    if args.from_db:
        from supabase import create_client
        sb = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))
        rows = sb.table("papers").select("paper_id, domain, title, abstract").limit(args.n).execute().data
        return rows
    raise SystemExit("provide --input FILE or --from-db")


def main():
    ap = argparse.ArgumentParser(description="Phase 1: extract structured causal graphs (Hope schema + ontology.yaml).")
    ap.add_argument("--input", help="JSON list of {paper_id,domain,title,abstract}")
    ap.add_argument("--from-db", action="store_true", help="pull a sample from Supabase papers table")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--out", default="experiments/extract_sample")
    args = ap.parse_args()

    if not os.getenv("DEEPSEEK_API_KEY"):
        print("error: DEEPSEEK_API_KEY not set (.env)"); sys.exit(1)
    print(f"ontology.yaml vocab version: {VOCAB_VER}")

    papers = load_papers(args)
    out, n_clean, n_violations = [], 0, 0
    for p in papers:
        title = p.get("title", ""); abstract = p.get("abstract", "")
        g = normalize_graph(extract_one(title, abstract))
        viols = [] if "_error" in g else validate(g)
        if "_error" not in g and not viols:
            n_clean += 1
        if viols:
            n_violations += 1
        out.append({"paper_id": p.get("paper_id"), "domain": p.get("domain"), "title": title,
                    "graph": g, "vocab_violations": viols})
        tag = "ERR" if "_error" in g else (f"VIOLATIONS {viols}" if viols else "ok")
        print(f"  [{tag:>10}] {(title or '')[:60]}")

    write_md(args.out, out)
    with open(f"{args.out}.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n{n_clean}/{len(out)} extracted clean (no vocab violations); {n_violations} had violations.")
    print(f"wrote {args.out}.json / {args.out}.md  — eyeball the .md to judge extraction faithfulness.")


def write_md(out, rows):
    L = ["# Phase 1 — extracted causal graphs (sample)", "",
         f"Vocab: ontology.yaml v{VOCAB_VER}. Eyeball: are entities/activities faithful, tags sensible, "
         "and is `neutral_view` genuinely domain-neutral (no concrete nouns)?", ""]
    for r in rows:
        g = r["graph"]
        L.append(f"## {(r['title'] or '')[:90]}  _( {r.get('domain','')} )_")
        if "_error" in g:
            L += [f"- ERROR: {g['_error']}", ""]; continue
        L.append(f"- **neutral_view:** {g.get('neutral_view','')}")
        L.append(f"- **topology:** {g.get('topology_tags',[])}  · **dynamics:** {g.get('dynamics_tags',[])}")
        L.append(f"- **entities:** {', '.join(g.get('entities',[])[:10])}")
        L.append("- **relations:**")
        for rel in (g.get("relations", []) or [])[:8]:
            L.append(f"    - {rel.get('src')} —[{rel.get('rel_type')}/{rel.get('activity')}/"
                     f"{rel.get('sign')}/{','.join(rel.get('dynamics',[]) or [])}]→ {rel.get('dst')}")
        if r["vocab_violations"]:
            L.append(f"- ⚠️ vocab violations: {r['vocab_violations']}")
        L.append("")
    with open(f"{out}.md", "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
