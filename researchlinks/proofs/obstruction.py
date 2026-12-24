"""Produce self-contained Lean 4 impossibility proofs from validated numeric inputs."""
from hashlib import sha256
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
LEAN = HERE.parent/'.lean-toolchain/lean-4.19.0-darwin_aarch64/bin/lean'
LIBRARY = (HERE/'Obstructions.lean').read_text()+'\nopen Humboldt\n'


def reset_proof(index, maps, certificate):
    pairs = [tuple(p) for p in certificate['closed_pairs']]
    a, b = certificate['initial_pair']
    n = len(maps[0])
    return f'''
def step{index} (symbol : Bool) (x : Nat) : Nat :=
  (if symbol then {list(maps[1])} else {list(maps[0])})[x]?.getD 0
def pairs{index} : List (Nat × Nat) := {pairs}

theorem reset{index} :
    ¬ ∃ word : List Bool, ∀ x y : Nat, x < {n} → y < {n} →
      run step{index} word x = run step{index} word y := by
  rintro ⟨word, same⟩
  have distinct : run step{index} word {a} ≠ run step{index} word {b} := by
    apply pairCertificate step{index} pairs{index}
    · intro p hp
      simp only [pairs{index}, List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with {' | '.join(['rfl']*len(pairs))}
      all_goals simp only [pairRel]
      all_goals decide
    · decide
  exact distinct (same {a} {b} (by decide) (by decide))
#print axioms reset{index}
'''


def assignment_proof(index, matrix, certificate):
    rows = certificate['deficient_rows']
    cols = certificate['neighbor_columns']
    allowed = [[j for j,c in enumerate(row) if c is not None] for row in matrix]
    n = len(matrix)
    return f'''
def allowed{index} : List (List Nat) := {allowed}

theorem assignment{index} :
    ¬ ∃ f : Nat → Nat,
      (∀ a b, a < {n} → b < {n} → f a = f b → a = b) ∧
      (∀ r, r < {n} → f r ∈ (allowed{index}[r]?.getD [])) := by
  rintro ⟨f, inj, legal⟩
  have bounded : ∀ r ∈ {rows}, r < {n} := by decide
  apply noAssignment {rows} {cols} (by decide) (by decide) f
  · intro a ha b hb
    exact inj a b (bounded a ha) (bounded b hb)
  · intro r hr
    have included : ∀ r ∈ {rows}, ∀ j ∈ (allowed{index}[r]?.getD []), j ∈ {cols} := by decide
    exact included r hr (f r) (legal r (bounded r hr))
#print axioms assignment{index}
'''


def check(source, timeout=20):
    result = subprocess.run([str(LEAN),'--stdin','-j1'],input=source,
                            capture_output=True,text=True,timeout=timeout)
    if result.returncode or 'sorryAx' in result.stdout or 'depends on axioms:' not in result.stdout:
        raise ValueError('Lean could not verify the impossibility proof')
    return result.stdout


def prove(request, certificate):
    if request.family=='reset':
        instance = reset_proof(0, request.maps, certificate)
    elif request.family=='minimum_assignment':
        instance = assignment_proof(0, request.costs, certificate)
    else:
        raise ValueError('Unsupported proof family')
    source = LIBRARY+instance
    check(source)
    return {'checker':'Lean 4.19.0','source':source,'sha256':sha256(source.encode()).hexdigest()}
