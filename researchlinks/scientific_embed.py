"""Offline CPU batch caches. Use Mercury for SPECTER2 and Puzzle for BGE."""
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import sys, json, hashlib
from pathlib import Path
import numpy as np
from scientific_inputs import ROOT,inputs

HUB=Path.home()/'.cache/huggingface/hub'
BASE=HUB/'models--allenai--specter2_base/snapshots/3447645e1def9117997203454fa4495937bfbd83'
ADAPTERS={'queries':HUB/'models--allenai--specter2_adhoc_query/snapshots/3f4448817028388648a74349ece07af4518ec5bd',
          'papers':HUB/'models--allenai--specter2/snapshots/2081559630a80fc5851d8f798a05ba81e9468089'}


def key(data):
    return hashlib.sha256(json.dumps(data,ensure_ascii=True).encode()).hexdigest()


def embed(task,kind):
    import torch
    torch.set_num_threads(4)
    questions,papers=inputs(task)
    print(task,len(questions),len(papers),flush=True)
    if kind=='specter':
        from adapters import AutoAdapterModel
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(str(BASE),local_files_only=True)
        model=AutoAdapterModel.from_pretrained(str(BASE),local_files_only=True)
        for name,path in ADAPTERS.items():
            model.load_adapter(str(path),load_as=name,with_head=False,set_active=True)
        model.eval()
        version=str(BASE)+str(ADAPTERS)
    elif kind=='bge':
        from embed_query import QueryEncoder
        with np.load(ROOT.parent/'humboldt_abstract_index.npz',allow_pickle=False) as z:
            meta=json.loads(z['metadata'].item())
        enc=QueryEncoder(meta,device='cpu')
        enc._load()
        model=enc.model
        tok=model.tokenizer
        version=meta['revision']
    else: raise ValueError(kind)
    batches=ROOT/'cache'
    batches.mkdir(exist_ok=True)
    out=dict(fingerprint=key([list(questions.items()),list(papers.items())]),version=version)
    for name in ['queries','papers']:
        if kind=='specter':model.set_active_adapters(name)
        if name=='queries':
            prefix='Represent this sentence for searching relevant passages: ' if kind=='bge' and task=='scholar' else ''
            strings=[prefix+q for q in questions.values()]
        else:
            sep=tok.sep_token if kind=='specter' else '\n'
            strings=[t+sep+a for t,a in papers.values()]
        sizes=[len(tok.encode(s,truncation=False,verbose=False)) for s in strings]
        order=sorted(range(len(strings)),key=sizes.__getitem__)
        v=np.empty((len(strings),768 if kind=='specter' else 1024),dtype=np.float32)
        for start in range(0,len(strings),8):
            batch=order[start:start+8]
            texts=[strings[j] for j in batch]
            cache=batches/(key([name,kind,version,texts])+'.npy')
            if not cache.exists():
                with torch.inference_mode():
                    if kind=='specter':
                        x=tok(texts,padding=True,truncation=True,return_tensors='pt',return_token_type_ids=False,max_length=512)
                        y=model(**x).last_hidden_state[:,0,:].contiguous().numpy()
                    else:
                        y=model.encode(texts,normalize_embeddings=True,show_progress_bar=False)
                tmp=cache.with_suffix('.tmp.npy')
                np.save(tmp,y)
                tmp.replace(cache)
            v[batch]=np.load(cache,allow_pickle=False)
            if start%200==0:print(name,start,len(strings),flush=True)
        assert np.isfinite(v).all() and (np.linalg.norm(v,axis=1)>0).all()
        out[name]=v
        out[name+'_truncated']=sum(n>512 for n in sizes)
    np.savez(ROOT/f'{task}_{kind}.npz',**out)
    print(task,kind,'done',flush=True)


if __name__=='__main__':
    embed(*sys.argv[1:])
