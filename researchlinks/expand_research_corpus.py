"""Acquire licensed math/CS and cross-field TeX documents, with per-source audit records."""
import argparse
import json
from pathlib import Path
import time

import httpx

from prepare_arxiv_math import metadata_record,prepare

ROOT=Path(__file__).resolve().parent/'data/math/arxiv/frontier_v1'
# Selection is by research area and published license evidence before retrieval evaluation.
IDS=('2107.05928','2512.00314','2303.05623','2311.16562','2408.04569','2410.01779','2412.17115',
     '2502.04177','2506.02947','2506.21315','2508.00165','2510.01021','2510.00758','2510.00832',
     '2510.00823','2510.01069','2311.08914','2412.11646','2510.00795','2510.00802','1705.11146',
     '2507.23074','2505.08689')
MAX_ARCHIVE=15_000_000


def download(client,url,path,params=None,limit=MAX_ARCHIVE):
    if path.exists():return
    with client.stream('GET',url,params=params) as response:
        response.raise_for_status()
        data=bytearray()
        for chunk in response.iter_bytes():
            data.extend(chunk)
            if len(data)>limit:raise ValueError('Download exceeds source size limit')
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_bytes(data);temp.replace(path)


def acquire():
    ROOT.mkdir(parents=True,exist_ok=True);raw=ROOT/'raw';raw.mkdir(exist_ok=True)
    plan={'candidate_ids':list(IDS),'selection':'Target mathematics, theoretical CS, optimization, formal reasoning, machine learning, and selected cross-field mathematics/biology/chemistry/physics. Candidate IDs from arXiv search and OAI math/cs records dated 2025-10-01 to 2025-10-03. Exact arXiv CC BY 4.0 or CC0 license required before source download. All outcomes logged; no outcome-based relevance selection.'}
    file=ROOT/'acquisition_plan.json'
    if file.exists() and json.loads(file.read_text())!=plan:raise ValueError('Acquisition plan changed')
    if not file.exists():file.write_text(json.dumps(plan,indent=2))
    rows=[]
    with httpx.Client(timeout=45,follow_redirects=True,headers={'User-Agent':'HumboldtResearchLinks/0.2 (licensed research corpus)'}) as client:
        for identifier in IDS:
            xml=raw/(identifier+'.xml');archive=raw/(identifier+'.tar.gz');output=ROOT/(identifier+'.input.jsonl');manifest=ROOT/(identifier+'.manifest.json')
            try:
                download(client,'https://oaipmh.arxiv.org/oai',xml,{'verb':'GetRecord','identifier':'oai:arXiv.org:'+identifier,'metadataPrefix':'arXiv'},limit=2_000_000)
                meta=metadata_record(xml.read_bytes(),identifier)
                if meta['license'] not in ('CC-BY-4.0','CC0-1.0'):raise PermissionError('Candidate license outside expansion policy')
                if not output.exists() and not manifest.exists():
                    download(client,'https://export.arxiv.org/e-print/'+identifier,archive)
                    prepare(xml,archive,identifier,output,manifest)
                elif not(output.exists() and manifest.exists()):raise RuntimeError('Incomplete preparation artifacts')
                rows.append({'id':identifier,'status':'accepted','field':meta['field'],'title':meta['title'],'license':meta['license']})
                print(identifier,'accepted',meta['field'],meta['title'][:70],flush=True)
            except Exception as exc:
                rows.append({'id':identifier,'status':'rejected','reason':type(exc).__name__+': '+str(exc)[:200]})
                print(identifier,'rejected',type(exc).__name__,str(exc)[:110],flush=True)
            time.sleep(.2)
    report=ROOT/'acquisition_results.json'
    if report.exists():raise FileExistsError(report)
    report.write_text(json.dumps({'selected':len(rows),'accepted':sum(r['status']=='accepted' for r in rows),'rows':rows},indent=2))


if __name__=='__main__':acquire()
