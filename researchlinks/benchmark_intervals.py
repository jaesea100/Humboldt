"""Exploratory intervals for stored benchmark pairs. Preserve all locked scores."""
import json
from significance import paired, holm, DATA


def read(name):
    return json.loads((DATA.parent/(name+'.json')).read_text())


def legacy():
    out=[]
    def add(label, metric, a, b, key='query', fields=None):
        assert [x[key] for x in a]==[x[key] for x in b]
        assert len(set(x[key] for x in a))==len(a)
        out.append(dict(name=label,metric=metric,**paired([x[metric] for x in a],[x[metric] for x in b],
                                                         fields or [x[key] for x in a])))
    def view(rows, model):
        return [{'query':r['query'],**r[model]} for r in rows]
    sol=read('SOLVENT/tfidf_dev_results')['views']
    human=read('SOLVENT/human_facet_tfidf_dev_results')['views']
    for label,a,b in [('BGE vs TF-IDF',read('SOLVENT/bge_dev_results'),sol['full_abstract']),
                      ('TF-IDF cues vs full',sol['evidence_cues'],sol['full_abstract']),
                      ('Annotated mechanism vs full',human['human_mechanism_tokens'],human['full_tokens'])]:
        add('SOLVENT · '+label,'known_recall_at_10',a['per_query'],b['per_query'])
    dev=read('CSFCube/bge_fold1_dev_results')['rows']
    tf=read('CSFCube/tfidf_fold1_dev_results')['rows']
    locked=read('CSFCube/bge_fold1_test_locked')['rows']
    for label,x,y in [('dev BGE vs TF-IDF',view(dev,'full'),view(tf,'full')),
                      ('dev BGE full vs cue',view(dev,'full'),view(dev,'cue')),
                      ('locked BGE full vs cue',view(locked,'full'),view(locked,'cue'))]:
        for metric in ['ndcg20','p10_ge2']:
            add('CSFCube · '+label,metric,x,y)
    for mode in ['full','cue']:
        a,b=[read('CPR/'+m+'_subset_dev_results')['results'][mode]['per_query'] for m in ['bge','tfidf']]
        for metric in ['pairwise','top1','rr']:
            add('CPR paper · BGE vs TF-IDF '+mode,metric,a,b,'query_id')
    rows=read('CPR/balanced_train_results')['rows']
    for metric in ['top1','pairwise','rr','q_side','pos_side','other']:
        add('CPR fit sample · BGE vs TF-IDF',metric,*[[dict(query_id=r['query_id'],**r[m]) for r in rows]
                                                     for m in ['bge','tfidf']],'query_id',[r['field'] for r in rows])
    holm(out)
    return out


if __name__=='__main__':
    tests=legacy()
    (DATA.parent/'legacy_intervals.json').write_text(json.dumps(tests,indent=2))
    for t in tests: print(t['name'],t['metric'],round(t['delta'],3),round(t['p'],4),round(t['holm'],4))
