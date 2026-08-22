// citations.ts — client-side RIS / BibTeX export (§11, professor feedback).
//
// Export only (not a hosted reference-manager integration) — EndNote / Zotero /
// Mendeley all import .ris and .bib, so a plain download is the whole feature.
// Uses the author/journal metadata backfilled from OpenAlex (§8); a citation
// without those would be of little use, which is why this sequences after §8.

export interface Citable {
  title: string;
  authors: string[];
  year: number;
  journal: string;
  doi: string;      // may be a full https://doi.org/… URL or a bare 10.x/… core
  url: string;
}

// Normalise a stored DOI (often "https://doi.org/10.x/…") down to the bare core.
function doiCore(doi: string): string {
  if (!doi) return "";
  const m = doi.match(/10\.\d{4,9}\/\S+/);
  return m ? m[0] : "";
}

export function toRis(items: Citable[]): string {
  return items
    .map(it => {
      const lines = ["TY  - JOUR", `TI  - ${it.title}`];
      it.authors.forEach(a => lines.push(`AU  - ${a}`));
      if (it.year) lines.push(`PY  - ${it.year}`);
      if (it.journal) lines.push(`JO  - ${it.journal}`);
      const dc = doiCore(it.doi);
      if (dc) lines.push(`DO  - ${dc}`);
      if (it.url && it.url !== "#") lines.push(`UR  - ${it.url}`);
      lines.push("ER  - ");
      return lines.join("\n");
    })
    .join("\n\n");
}

// A BibTeX-safe citation key: firstAuthorSurname + year + firstTitleWord.
function bibKey(it: Citable, i: number): string {
  const surname = (it.authors[0]?.split(/\s+/).pop() || "anon").replace(/[^A-Za-z]/g, "");
  const word = (it.title.split(/\s+/).find(w => w.length > 3) || "ref").replace(/[^A-Za-z]/g, "");
  return `${surname}${it.year || ""}${word}`.toLowerCase() || `ref${i}`;
}

export function toBibtex(items: Citable[]): string {
  const seen = new Set<string>();
  return items
    .map((it, i) => {
      let key = bibKey(it, i);
      while (seen.has(key)) key += "a";
      seen.add(key);
      const fields: string[] = [`  title = {${it.title}}`];
      if (it.authors.length) fields.push(`  author = {${it.authors.join(" and ")}}`);
      if (it.year) fields.push(`  year = {${it.year}}`);
      if (it.journal) fields.push(`  journal = {${it.journal}}`);
      const dc = doiCore(it.doi);
      if (dc) fields.push(`  doi = {${dc}}`);
      return `@article{${key},\n${fields.join(",\n")}\n}`;
    })
    .join("\n\n");
}

// Trigger a browser download of `content` as `filename`.
export function downloadText(filename: string, content: string, mime = "text/plain") {
  const blob = new Blob([content], { type: `${mime};charset=utf-8` });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
