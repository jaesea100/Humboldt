namespace Humboldt

def run (step : Bool → Nat → Nat) : List Bool → Nat → Nat
  | [], x => x
  | b :: rest, x => run step rest (step b x)

theorem neverMerge (step : Bool → Nat → Nat) (rel : Nat → Nat → Prop)
    (different : ∀ x y, rel x y → x ≠ y)
    (closed : ∀ x y, rel x y → ∀ b, rel (step b x) (step b y))
    (word : List Bool) (x y : Nat) (h : rel x y) :
    run step word x ≠ run step word y := by
  induction word generalizing x y with
  | nil => exact different x y h
  | cons b tail ih => exact ih _ _ (closed x y h b)

theorem subsetLength (xs ys : List Nat) (distinct : xs.Nodup)
    (inside : ∀ x ∈ xs, x ∈ ys) : xs.length ≤ ys.length := by
  induction xs generalizing ys with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨absent, rest⟩ := List.nodup_cons.mp distinct
    have present : x ∈ ys := inside x (by simp)
    have sub : ∀ z ∈ xs, z ∈ ys.erase x := by
      intro z hz
      have ne : z ≠ x := by
        intro eq
        subst z
        exact absent hz
      exact (List.mem_erase_of_ne ne).mpr (inside z (by simp [hz]))
    have smaller := ih (ys.erase x) rest sub
    rw [List.length_erase_of_mem present] at smaller
    have positive : 0 < ys.length := List.length_pos_of_mem present
    simp only [List.length_cons]
    omega

theorem noAssignment (rows jobs : List Nat) (distinct : rows.Nodup)
    (deficit : jobs.length < rows.length) (assign : Nat → Nat)
    (injective : ∀ a ∈ rows, ∀ b ∈ rows, assign a = assign b → a = b)
    (allowed : ∀ r ∈ rows, assign r ∈ jobs) : False := by
  have mapped : (rows.map assign).Nodup := by
    apply List.pairwise_map.mpr
    exact List.Pairwise.imp_of_mem (fun ha hb ne equal => ne (injective _ ha _ hb equal)) distinct
  have inside : ∀ j ∈ rows.map assign, j ∈ jobs := by
    intro j hj
    obtain ⟨r, hr, eq⟩ := List.mem_map.mp hj
    subst j
    exact allowed r hr
  have bound := subsetLength _ _ mapped inside
  rw [List.length_map] at bound
  omega

end Humboldt

namespace Humboldt

def pairRel (pairs : List (Nat × Nat)) (x y : Nat) : Prop :=
  (x,y) ∈ pairs ∨ (y,x) ∈ pairs

theorem pairCertificate (step : Bool → Nat → Nat) (pairs : List (Nat × Nat))
    (h : ∀ p ∈ pairs, p.1 ≠ p.2 ∧
      pairRel pairs (step false p.1) (step false p.2) ∧
      pairRel pairs (step true p.1) (step true p.2))
    (x y : Nat) (initial : (x,y) ∈ pairs) (word : List Bool) :
    run step word x ≠ run step word y := by
  apply neverMerge step (pairRel pairs) _ _ word x y (Or.inl initial)
  · intro a b hab
    cases hab with
    | inl h1 => exact (h (a,b) h1).1
    | inr h1 => exact Ne.symm (h (b,a) h1).1
  · intro a b hab symbol
    cases hab with
    | inl h1 =>
      cases symbol
      · exact (h (a,b) h1).2.1
      · exact (h (a,b) h1).2.2
    | inr h1 =>
      cases symbol
      · exact Or.symm (h (b,a) h1).2.1
      · exact Or.symm (h (b,a) h1).2.2

end Humboldt

open Humboldt

def step0 (symbol : Bool) (x : Nat) : Nat :=
  (if symbol then [0, 1] else [1, 0])[x]?.getD 0
def pairs0 : List (Nat × Nat) := [(0, 1)]

theorem reset0 :
    ¬ ∃ word : List Bool, ∀ x y : Nat, x < 2 → y < 2 →
      run step0 word x = run step0 word y := by
  rintro ⟨word, same⟩
  have distinct : run step0 word 0 ≠ run step0 word 1 := by
    apply pairCertificate step0 pairs0
    · intro p hp
      simp only [pairs0, List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl
      all_goals simp only [pairRel]
      all_goals decide
    · decide
  exact distinct (same 0 1 (by decide) (by decide))
#print axioms reset0
