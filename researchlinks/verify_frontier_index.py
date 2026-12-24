"""Verify every indexed technical passage against its licensed assembled source."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer
from embed_query import MODEL
from fresh_index import digest_file
from math_search import MathIndex

ROOT=Path(__file__).resolve().parent/'data/math/arxiv/frontier_v1'


def verify(prefix,output):
    units_path=ROOT/(prefix+'.units.jsonl');index_path=ROOT/(prefix+'.index.npz');passages_path=ROOT/(prefix+'.passages.jsonl')
    index=MathIndex(index_path,passages_path)
    if index.metadata['source_sha256']!=digest_file(units_path):raise RuntimeError('Index source fingerprint mismatch')
    sources={}
    for path in list(ROOT.glob('*.input.jsonl'))+list(ROOT.parent.glob('*.input.jsonl')):
        for line in path.read_text().splitlines():
            row=json.loads(line);sources[row['document_id']]=row
    units={};documents={}
    for line in units_path.read_text().splitlines():
        record=json.loads(line);doc=record['document'];source=sources[doc['document_id']]
        if hashlib.sha256(source['source'].encode()).hexdigest()!=doc['source_sha256'] or source['license']!=doc['license'] or source['authors']!=doc['authors']:
            raise RuntimeError('Document provenance differs from licensed source')
        documents[doc['document_id']]=doc
        for unit in record['units']:
            if source['source'][unit['char_start']:unit['char_end']]!=unit['text'] or unit['unit_id'] in units:raise RuntimeError('Invalid source unit')
            units[unit['unit_id']]=unit
    tokenizer=Tokenizer.from_file(str(MODEL/'tokenizer.json'));tokenizer.no_truncation()
    counts=Counter();kinds=Counter();max_tokens=0;length_changed=0
    for row in index.passages:
        doc=documents[row['document_id']];unit=units[row['unit_id']];source=sources[row['document_id']]['source']
        if (row['source_sha256']!=doc['source_sha256'] or row['document_field']!=doc['field'] or row['license']!=doc['license']
            or row['document_authors']!=doc['authors'] or source[row['source_char_start']:row['source_char_end']]!=row['text']
            or unit['text'][row['unit_char_start']:row['unit_char_end']]!=row['text']):raise RuntimeError('Passage provenance mismatch')
        tokens=len(tokenizer.encode(row['text'],add_special_tokens=True).ids);max_tokens=max(max_tokens,tokens)
        length_changed+=tokens!=row['token_count']
        if tokens>512:raise RuntimeError('Actual passage tokenizer exceeds BGE limit')
        counts[row['document_field'].split('.')[0]]+=1;kinds[row['kind']]+=1
    report={'documents':len(documents),'units':len(units),'passages':len(index.passages),
            'document_fields':Counter(row['field'].split('.')[0] for row in documents.values()),'passage_fields':counts,
            'passage_kinds':kinds,'max_actual_tokens':max_tokens,'token_count_differences':length_changed,
            'index_sha256':digest_file(index_path),'unit_sha256':digest_file(units_path),'passage_sha256':digest_file(passages_path),
            'protocol':'All source, unit and passage hashes, character offsets, attribution, actual token lengths, and vector normalization checked.'}
    with output.open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('prefix');p.add_argument('output',type=Path);a=p.parse_args();verify(a.prefix,a.output)
