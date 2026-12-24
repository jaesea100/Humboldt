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

def allowed0 : List (List Nat) := [[1], [1]]

theorem assignment0 :
    ¬ ∃ f : Nat → Nat,
      (∀ a b, a < 2 → b < 2 → f a = f b → a = b) ∧
      (∀ r, r < 2 → f r ∈ (allowed0[r]?.getD [])) := by
  rintro ⟨f, inj, legal⟩
  have bounded : ∀ r ∈ [0, 1], r < 2 := by decide
  apply noAssignment [0, 1] [1] (by decide) (by decide) f
  · intro a ha b hb
    exact inj a b (bounded a ha) (bounded b hb)
  · intro r hr
    have included : ∀ r ∈ [0, 1], ∀ j ∈ (allowed0[r]?.getD []), j ∈ [1] := by decide
    exact included r hr (f r) (legal r (bounded r hr))
#print axioms assignment0
