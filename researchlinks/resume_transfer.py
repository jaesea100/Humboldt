"""Rebuild the locked CPU baseline in restartable batches, then score once."""
import json
import numpy as np
from cpr_transfer import LOCK, REPORT, identity, run
from cpr_transfer_split import CACHE, ROOT, digest, load, split, texts
from embed_query import QueryEncoder


def rebuild():
    if identity() != json.loads(LOCK.read_text())['sha256']:
        raise ValueError('Locked files changed')
    rows, docs = load()
    _, fresh = split(rows, docs)
    strings = texts(fresh, docs)
    with np.load(ROOT/'data/humboldt_abstract_index.npz', allow_pickle=False) as z:
        meta = json.loads(z['metadata'].item())
    enc = QueryEncoder(meta, device='cpu')
    enc._load()
    model = enc.model
    lengths = [len(model.tokenizer.encode(t, truncation=False, verbose=False)) for t in strings]
    order = sorted(range(len(strings)), key=lengths.__getitem__)
    vec = np.empty((len(strings),1024), dtype=np.float32)
    folder = CACHE.parent/'transfer_batches'
    folder.mkdir(exist_ok=True)
    for start in range(0,len(strings),8):
        batch = order[start:start+8]
        inputs = [strings[j] for j in batch]
        path = folder/(digest(json.dumps([meta['revision'], inputs]))+'.npy')
        if not path.exists():
            v = model.encode(inputs, normalize_embeddings=True, show_progress_bar=False)
            temp = path.with_suffix('.tmp.npy')
            np.save(temp,v)
            temp.replace(path)
        vec[batch] = np.load(path, allow_pickle=False)
        if (start+8)%80==0 or start+8>=len(strings):
            print(start+len(batch),len(strings),flush=True)
    if not np.allclose(np.linalg.norm(vec,axis=1),1,atol=1e-4):
        raise ValueError('Invalid embeddings')
    temp = CACHE.with_suffix('.tmp.npz')
    np.savez(temp,vectors=vec,lengths=lengths,hashes=[digest(t) for t in strings],revision=meta['revision'])
    temp.replace(CACHE)


if __name__=='__main__':
    if not REPORT.exists():
        if not CACHE.exists():
            rebuild()
        run('score')
    else:
        print(json.loads(REPORT.read_text())['summary'])
