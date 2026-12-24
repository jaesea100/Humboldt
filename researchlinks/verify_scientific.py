"""Independently verify both adapter paths using saved first-query and paper vectors."""
import numpy as np
import torch
from scientific_embed import BASE,ADAPTERS
from scientific_inputs import ROOT,inputs
from adapters import AutoAdapterModel
from transformers import AutoTokenizer


def main():
    torch.set_num_threads(2)
    tok=AutoTokenizer.from_pretrained(str(BASE),local_files_only=True)
    model=AutoAdapterModel.from_pretrained(str(BASE),local_files_only=True)
    for name,p in ADAPTERS.items():
        model.load_adapter(str(p),load_as=name,with_head=False,set_active=True)
    model.eval()
    for task in ('cpr','scholar'):
        qs,ps=inputs(task)
        q=next(iter(qs.values()))
        paper=tok.sep_token.join(next(iter(ps.values())))
        with np.load(ROOT/f'{task}_specter.npz',allow_pickle=False) as z:
            for role,text in [('queries',q),('papers',paper)]:
                x=tok([text],padding=True,truncation=True,return_tensors='pt',return_token_type_ids=False,max_length=512)
                results={}
                with torch.inference_mode():
                    for name in ADAPTERS:
                        model.set_active_adapters(name)
                        assert name in model.active_adapters.flatten()
                        results[name]=model(**x).last_hidden_state[0,0].numpy().copy()
                observed=z[role][0]
                error=np.linalg.norm(observed-results[role])/np.linalg.norm(observed)
                separation=np.linalg.norm(results['papers']-results['queries'])/np.linalg.norm(observed)
                assert error<.001 and separation>.001
                print(task,role,'relative error',error,'adapter difference',separation)


if __name__=='__main__':main()
