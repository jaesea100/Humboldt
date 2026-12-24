"""Provenance-preserving units for full-text scientific and mathematical retrieval."""
from dataclasses import asdict, dataclass
import hashlib
import re
from typing import Literal


Kind=Literal["section","definition","theorem","lemma","proposition","corollary","proof",
             "example","counterexample","assumption","remark","algorithm","protocol","invariant"]
MATH_ENVIRONMENTS=("definition","theorem","lemma","proposition","corollary","proof",
                   "example","counterexample","assumption","remark","algorithm","protocol","invariant")
SECTION=re.compile(r"\\(?P<level>section|subsection|subsubsection)\*?\{(?P<title>[^{}]{1,500})\}")
NEW_THEOREM=re.compile(r"\\newtheorem\*?\{(?P<env>[A-Za-z@*][\w@*-]{0,100})\}"
    r"(?:\[[^\]]+\])?\{(?P<label>[^{}]{1,200})\}",re.IGNORECASE)


def environment_declarations(source: str):
    aliases={name:name for name in MATH_ENVIRONMENTS}
    aliases.update({"algorithm*":"algorithm","algorithm2e":"algorithm","algorithmic":"algorithm"})
    for match in NEW_THEOREM.finditer(source):
        label=re.sub(r"[^a-z]","",match.group("label").lower())
        kind=next((name for name in sorted(MATH_ENVIRONMENTS,key=len,reverse=True) if name in label),None)
        if kind:
            aliases[match.group("env")]=kind;aliases[match.group("env").lower()]=kind
    return aliases


def environment_pattern(aliases):
    names="|".join(sorted(map(re.escape,aliases),key=len,reverse=True))
    return re.compile(r"\\begin\{(?P<environment>"+names+r")\}(?:\[(?P<label>[^\]]{1,500})\])?"
        r"(?P<body>.*?)\\end\{(?P=environment)\}",re.DOTALL|re.IGNORECASE)


def mask_comments(source: str) -> str:
    """Hide TeX comments from structural matching while preserving offsets."""
    return re.sub(r"(?<!\\)(?:\\\\)*%[^\n]*",
                  lambda match: " " * len(match.group()), source)


@dataclass(frozen=True)
class Document:
    document_id: str
    title: str
    authors: tuple[str, ...]
    source_url: str
    license: str
    version: str
    field: str | None
    source_sha256: str
    format: str = "latex"


@dataclass(frozen=True)
class Unit:
    unit_id: str
    document_id: str
    document_version: str
    kind: Kind
    heading: str | None
    text: str
    char_start: int
    char_end: int
    ordinal: int
    parent_unit_id: str | None
    source_sha256: str


def digest(text: str) -> str:return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_metadata(row: dict,source: str) -> Document:
    required=("document_id","title","source_url","license","version")
    if any(not isinstance(row.get(k),str) or not row[k].strip() for k in required):
        raise ValueError("Document metadata requires nonempty ID, title, URL, license and version")
    authors=row.get("authors")
    if not isinstance(authors,list) or not authors or any(not isinstance(x,str) or not x.strip() for x in authors):
        raise ValueError("Document metadata requires authors for attribution")
    if not re.fullmatch(r"https?://\S+",row["source_url"]):raise ValueError("Source URL must be HTTP(S)")
    if not isinstance(source,str) or not source.strip():raise ValueError("Source text required")
    return Document(row["document_id"].strip(),row["title"].strip(),tuple(x.strip() for x in authors),row["source_url"].strip(),
                    row["license"].strip(),row["version"].strip(),
                    row.get("field").strip() if isinstance(row.get("field"),str) and row["field"].strip() else None,
                    digest(source))


def unit_id(document: Document,kind: str,start: int,end: int) -> str:
    raw=f"{document.document_id}\0{document.version}\0{document.source_sha256}\0{kind}\0{start}\0{end}"
    return "u_"+hashlib.sha256(raw.encode()).hexdigest()[:32]


def segment_latex(row: dict) -> tuple[Document,list[Unit]]:
    source=row.get("source");document=validate_metadata(row,source)
    visible=mask_comments(source)
    aliases=environment_declarations(visible);environment=environment_pattern(aliases)
    begin=re.search(r"\\begin\s*\{document\}",visible)
    start_body=begin.end() if begin else 0
    end=re.search(r"\\end\s*\{document\}",visible[start_body:])
    end_body=start_body+end.start() if end else len(visible)
    sections=list(SECTION.finditer(visible,start_body,end_body));specs=[]
    for i,match in enumerate(sections):
        start=match.end();end=sections[i+1].start() if i+1<len(sections) else end_body
        if visible[start:end].strip():specs.append(dict(kind="section",heading=match.group("title"),start=start,end=end))
    for match in environment.finditer(visible,start_body,end_body):
        if not match.group("body").strip():continue
        raw=match.group("environment");kind=aliases.get(raw,aliases.get(raw.lower()))
        specs.append(dict(kind=kind,heading=match.group("label"),
                          start=match.start("body"),end=match.end("body")))
    specs.sort(key=lambda x:(x["start"],0 if x["kind"]=="section" else 1,x["end"]))
    units=[];last_claim=None
    claim_kinds={"definition","theorem","lemma","proposition","corollary","example","counterexample","assumption"}
    for ordinal,spec in enumerate(specs):
        parent=None
        if spec["kind"]=="proof" and last_claim is not None:
            gap=source[last_claim.char_end:spec["start"]]
            if len(gap)<=1000 and not environment.search(gap):parent=last_claim.unit_id
        uid=unit_id(document,spec["kind"],spec["start"],spec["end"])
        unit=Unit(uid,document.document_id,document.version,spec["kind"],spec["heading"],
                  source[spec["start"]:spec["end"]],spec["start"],spec["end"],ordinal,parent,
                  document.source_sha256)
        units.append(unit)
        if unit.kind in claim_kinds:last_claim=unit
        elif unit.kind not in {"section","proof","remark"}:last_claim=None
    validate_units(document,source,units)
    return document,units


def validate_units(document: Document,source: str,units: list[Unit]):
    ids={unit.unit_id for unit in units}
    if len(ids)!=len(units):raise ValueError("Duplicate unit IDs")
    for ordinal,unit in enumerate(units):
        if unit.document_id!=document.document_id or unit.document_version!=document.version:
            raise ValueError("Unit document mismatch")
        if unit.source_sha256!=document.source_sha256 or source[unit.char_start:unit.char_end]!=unit.text:
            raise ValueError("Unit provenance mismatch")
        if unit.ordinal!=ordinal or not 0<=unit.char_start<unit.char_end<=len(source):
            raise ValueError("Invalid unit ordering or offsets")
        if unit.parent_unit_id is not None and unit.parent_unit_id not in ids:
            raise ValueError("Unknown parent unit")


def serialize(document: Document,units: list[Unit]) -> dict:
    return {"schema_version":1,"document":asdict(document),"units":[asdict(unit) for unit in units]}
