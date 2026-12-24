"""Verify all expanded passage offsets and preserve the previously served vectors."""
import json
from pathlib import Path
import hashlib
import numpy as np
from tokenizers import Tokenizer
from embed_query import MODEL
from fresh_index import digest_file
from math_search import MathIndex

ROOT=Path(__file__).resolve().parent
OLD=ROOT/'data/math/arxiv/frontier_v1';FIRST=ROOT/'data/math/technical_expansion_v1';NEW=ROOT/'data/math/technical_focused_v2'


def run():
    sources={}
    for path in list(OLD.glob('*.input.jsonl'))+list(OLD.parent.glob('*.input.jsonl')):
        for line in path.read_text().splitlines():
            row=json.loads(line);sources[row['document_id']]=row['source']
    for directory in (FIRST,NEW):
        for line in (directory/'abstract_sources.jsonl').read_text().splitlines():
            row=json.loads(line);doc=row['document'];assert row['license_location']['license']=='cc-by' and row['license_location']['version']=='publishedVersion';assert doc['source_sha256']==hashlib.sha256(row['source'].encode()).hexdigest();sources[doc['document_id']]=row['source']
    index=MathIndex(NEW/'combined.index.npz',NEW/'combined.passages.jsonl');old=MathIndex(OLD/'frontier_complete.index.npz',OLD/'frontier_complete.passages.jsonl');lookup={p:i for i,p in enumerate(index.ids)}
    assert index.metadata['source_sha256']==digest_file(NEW/'combined.units.jsonl')
    for i,p in enumerate(old.ids):assert np.array_equal(old.vectors[i],index.vectors[lookup[p]]) and old.passages[i]==index.passages[lookup[p]]
    tokenizer=Tokenizer.from_file(str(MODEL/'tokenizer.json'));tokenizer.no_truncation();maximum=0
    for row in index.passages:
        source=sources[row['document_id']];assert row['source_sha256']==hashlib.sha256(source.encode()).hexdigest();assert source[row['source_char_start']:row['source_char_end']]==row['text'];maximum=max(maximum,len(tokenizer.encode(row['text'],add_special_tokens=True).ids))
    assert maximum<=512
    result={'document_count':len({p['document_id'] for p in index.passages}),'abstract_documents':len({p['document_id'] for p in index.passages if p['document_id'].startswith('openalex:')}),'passages':len(index.ids),'original_passages_preserved':len(old.ids),'max_actual_tokens':maximum,'index_sha256':digest_file(NEW/'combined.index.npz'),'passages_sha256':digest_file(NEW/'combined.passages.jsonl')}
    with (NEW/'integrity.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))

if __name__=='__main__':run()
