import os
#!/usr/bin/env python3
"""
lookup_concepts.py — find real OpenAlex concept IDs for a new domain.

Why: bad concept IDs are how you get contamination (the fluid-dynamics
"methods papers not phenomena" problem). This prints candidate concepts so we
pick mechanism/phenomenon concepts, not clinical/statistical ones.

Run:  python lookup_concepts.py
Then paste the output back and we'll choose the clean IDs for the epidemiology
DOMAINS entry. Edit TERMS to explore others.
"""
import requests, time

TERMS = [
    # economics / finance  (network, cascade, feedback, threshold)
    "systemic risk",
    "financial contagion",
    "financial network",
    "interbank network",
    "default cascade",
    # social dynamics / collective behavior  (threshold, cascade, network)
    "diffusion of innovations",
    "information cascade",
    "complex contagion",
    "collective behavior",
    "opinion dynamics",
    "threshold model",
    # chemistry / reaction dynamics  (oscillatory, diffusion)
    "Belousov-Zhabotinsky reaction",
    "chemical oscillator",
    "reaction-diffusion system",
    "autocatalysis",
    "chemical kinetics",
]

# OpenAlex asks for a contact address to put requests in its "polite pool" (higher
# rate limits). It used to be a hard-coded personal address; publishing a personal
# email in a public repo just invites scrapers. Set OPENALEX_MAILTO in .env.
# Unset is fine — requests still work, just on the shared rate limit. (2026-08-22)
OPENALEX_MAILTO = os.environ.get("OPENALEX_MAILTO", "")

MAILTO = OPENALEX_MAILTO

def search(term):
    url = "https://api.openalex.org/concepts"
    params = {"search": term, "per-page": 6, "mailto": MAILTO,
              "select": "id,display_name,level,works_count,description"}
    r = requests.get(url, params=params, timeout=20)
    return r.json().get("results", [])

print("Candidate concepts for the 3 new domains (prefer level 2-4, works_count 5k-300k,")
print("mechanism/dynamics descriptions — AVOID topical/policy/clinical concepts):\n")
for term in TERMS:
    print(f"=== search: {term!r} ===")
    try:
        for c in search(term):
            cid = c["id"].split("/")[-1]
            print(f"  {cid:12} L{c.get('level','?')}  {c.get('works_count',0):>8}  "
                  f"{c.get('display_name','')}")
            desc = (c.get("description") or "")[:90]
            if desc:
                print(f"               └ {desc}")
    except Exception as e:
        print(f"  (error: {e})")
    print()
    time.sleep(0.3)
print("Paste this whole block back. We want phenomenon/mechanism concepts —")
print("e.g. Systemic risk, Diffusion of innovations, Reaction-diffusion, Chemical oscillator —")
print("NOT broad topical buckets like 'Finance', 'Sociology', or 'Chemistry'.")
