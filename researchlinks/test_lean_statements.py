import unittest

from lean_statements import declaration_statement


class LeanStatementTests(unittest.TestCase):
    def test_removes_top_level_assignment_but_preserves_defaults_and_qualified_names(self):
        text="theorem Nat.foo (n : Nat := 0) : n = n := by\n  rfl"
        statement,end,reason=declaration_statement(text)
        self.assertEqual(statement,"theorem Nat.foo (n : Nat := 0) : n = n")
        self.assertEqual(text[end:end+2],":=")
        self.assertEqual(reason,"assignment")

    def test_preserves_strings_masks_nested_comments_and_stops_at_where(self):
        text='def demo (s : String := "x := y") : Nat /- note /- nested -/ -/ where\n  value := 1'
        statement,_,reason=declaration_statement(text)
        self.assertIn('"x := y"',statement)
        self.assertNotIn("nested",statement)
        self.assertNotIn("value",statement)
        self.assertEqual(reason,"body_keyword")

    def test_already_statement_and_equation_body(self):
        statement,_,reason=declaration_statement("lemma eq_self (a : Nat) : a = a")
        self.assertEqual(reason,"already_statement")
        self.assertEqual(statement,"lemma eq_self (a : Nat) : a = a")
        statement,_,reason=declaration_statement("def f : Nat → Nat\n  | 0 => 0")
        self.assertEqual(statement,"def f : Nat → Nat")
        self.assertEqual(reason,"equation_body")


if __name__=="__main__":unittest.main()
