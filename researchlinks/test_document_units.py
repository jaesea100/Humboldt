import unittest

from document_units import segment_latex,serialize


SOURCE=r"""\section{Foundations}
We establish the notation used throughout.
\begin{definition}[Stable object]
An object is stable when every admissible perturbation remains bounded.
\end{definition}
\begin{theorem}[Transfer principle]
Every stable object admits a finite transfer map.
\end{theorem}
\begin{proof}
Apply the compactness lemma to the admissible family.
\end{proof}
\subsection{Limits}
\begin{counterexample}
Without boundedness, the conclusion fails.
\end{counterexample}
"""


def row(source=SOURCE,version="v1"):
    return {"document_id":"paper-1","title":"Transfer structures","authors":["Ada Researcher"],
            "source_url":"https://example.org/paper-1","license":"CC-BY-4.0",
            "version":version,"field":"mathematics","source":source}


class DocumentUnitTests(unittest.TestCase):
    def test_preamble_and_commented_environments_are_not_indexed(self):
        source=r"""\newcommand{\fake}{\begin{proof}Macro placeholder.\end{proof}}
\begin{document}
% \begin{theorem}Commented out.\end{theorem}
\section{Main}
\begin{theorem}Actual result with 10\% error.\end{theorem}
\end{document}
\begin{proof}Trailing material.\end{proof}
"""
        _,units=segment_latex(row(source=source))
        self.assertEqual([unit.kind for unit in units],["section","theorem"])
        self.assertIn(r"10\%",units[1].text)
        self.assertEqual(units[1].text,source[units[1].char_start:units[1].char_end])

    def test_latex_units_preserve_exact_offsets_kinds_and_proof_parent(self):
        document,units=segment_latex(row())
        self.assertEqual(document.format,"latex")
        self.assertEqual([u.kind for u in units],
                         ["section","definition","theorem","proof","section","counterexample"])
        for unit in units:self.assertEqual(SOURCE[unit.char_start:unit.char_end],unit.text)
        theorem=next(u for u in units if u.kind=="theorem")
        proof=next(u for u in units if u.kind=="proof")
        self.assertEqual(proof.parent_unit_id,theorem.unit_id)
        self.assertEqual(next(u for u in units if u.kind=="definition").heading,"Stable object")

    def test_algorithm_and_protocol_units_preserve_source_offsets(self):
        source=r"""\newtheorem{protocol}{Protocol}
\begin{document}
\section{Algorithmic method}
\begin{algorithm}Process the input with a finite loop.\end{algorithm}
\begin{protocol}Exchange two authenticated messages.\end{protocol}
\end{document}"""
        _,units=segment_latex(row(source=source))
        self.assertEqual([u.kind for u in units],["section","algorithm","protocol"])
        self.assertTrue(all(source[u.char_start:u.char_end]==u.text for u in units))

    def test_ids_are_stable_but_change_with_version_or_source(self):
        _,first=segment_latex(row())
        _,again=segment_latex(row())
        _,versioned=segment_latex(row(version="v2"))
        _,changed=segment_latex(row(source=SOURCE+"\n% revision"))
        self.assertEqual([u.unit_id for u in first],[u.unit_id for u in again])
        self.assertNotEqual(first[0].unit_id,versioned[0].unit_id)
        self.assertNotEqual(first[0].unit_id,changed[0].unit_id)

    def test_serialization_is_explicit_and_invalid_metadata_is_rejected(self):
        document,units=segment_latex(row())
        payload=serialize(document,units)
        self.assertEqual(payload["schema_version"],1)
        self.assertEqual(payload["document"]["source_sha256"],payload["units"][0]["source_sha256"])
        bad=row();bad["license"]=""
        with self.assertRaises(ValueError):segment_latex(bad)

    def test_newtheorem_aliases_map_to_canonical_kinds(self):
        source=r"""\newtheorem{thm}{Theorem}
\newtheorem*{defn}{Definition}
\section{Main}
\begin{defn}An object.\end{defn}
\begin{thm}[Alias theorem]A result.\end{thm}
\begin{proof}Immediate.\end{proof}
"""
        document,units=segment_latex(row(source=source))
        structural=[unit for unit in units if unit.kind!="section"]
        self.assertEqual([unit.kind for unit in structural],["definition","theorem","proof"])
        self.assertEqual(structural[2].parent_unit_id,structural[1].unit_id)
        self.assertEqual(structural[1].heading,"Alias theorem")
        bad=row();bad["source_url"]="file:///private/paper"
        with self.assertRaises(ValueError):segment_latex(bad)


if __name__=="__main__":unittest.main()
