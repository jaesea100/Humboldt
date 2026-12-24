"""Token-bounded retrieval passages with exact unit and source provenance."""
from dataclasses import asdict,dataclass
import hashlib

from document_units import Unit


@dataclass(frozen=True)
class Passage:
    passage_id: str
    unit_id: str
    document_id: str
    kind: str
    heading: str | None
    text: str
    unit_char_start: int
    unit_char_end: int
    source_char_start: int
    source_char_end: int
    token_count: int
    source_sha256: str
    document_title: str | None = None
    document_authors: tuple[str, ...] | None = None
    document_version: str | None = None
    source_url: str | None = None
    license: str | None = None
    document_field: str | None = None


def chunk_unit(unit: Unit,tokenizer,*,max_tokens: int = 480,overlap_tokens: int = 32,
               document_title=None,document_authors=None,source_url=None,license=None,document_field=None) -> list[Passage]:
    special=int(tokenizer.num_special_tokens_to_add(pair=False))
    capacity=max_tokens-special
    if capacity < 8 or not 0 <= overlap_tokens < capacity:raise ValueError("Invalid passage token limits")
    encoded=tokenizer(unit.text,add_special_tokens=False,return_offsets_mapping=True,truncation=False)
    offsets=[tuple(pair) for pair in encoded["offset_mapping"] if pair[1]>pair[0]]
    if not offsets:return []
    passages=[];start_token=0
    while start_token < len(offsets):
        end_token=min(start_token+capacity,len(offsets))
        local_start=offsets[start_token][0];local_end=offsets[end_token-1][1]
        text=unit.text[local_start:local_end]
        raw=f"{unit.unit_id}\0{local_start}\0{local_end}\0{unit.source_sha256}"
        passages.append(Passage("p_"+hashlib.sha256(raw.encode()).hexdigest()[:32],unit.unit_id,
            unit.document_id,unit.kind,unit.heading,text,local_start,local_end,
            unit.char_start+local_start,unit.char_start+local_end,end_token-start_token+special,
            unit.source_sha256,document_title,tuple(document_authors) if document_authors else None,
            unit.document_version,source_url,license,document_field))
        if end_token==len(offsets):break
        start_token=end_token-overlap_tokens
    validate_passages(unit,passages,max_tokens)
    return passages


def validate_passages(unit: Unit,passages: list[Passage],max_tokens: int):
    if len({p.passage_id for p in passages})!=len(passages):raise ValueError("Duplicate passages")
    previous_start=-1;covered_end=0
    for passage in passages:
        if passage.unit_id!=unit.unit_id or passage.document_id!=unit.document_id:
            raise ValueError("Passage unit mismatch")
        if passage.source_sha256!=unit.source_sha256 or passage.token_count>max_tokens:
            raise ValueError("Passage model or source limit mismatch")
        if unit.text[passage.unit_char_start:passage.unit_char_end]!=passage.text:
            raise ValueError("Passage unit offsets mismatch")
        if passage.source_char_start!=unit.char_start+passage.unit_char_start or passage.source_char_end!=unit.char_start+passage.unit_char_end:
            raise ValueError("Passage source offsets mismatch")
        if passage.unit_char_start<=previous_start or (passage.unit_char_start>covered_end and
                unit.text[covered_end:passage.unit_char_start].strip()):
            raise ValueError("Passages must advance and cover the unit without gaps")
        previous_start=passage.unit_char_start;covered_end=max(covered_end,passage.unit_char_end)
    if unit.text[covered_end:].strip():raise ValueError("Passages do not cover the end of the unit")


def serialize_passage(passage: Passage) -> dict:return asdict(passage)
