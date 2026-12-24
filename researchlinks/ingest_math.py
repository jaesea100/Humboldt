"""Convert licensed LaTeX JSONL into provenance-preserving mathematical units."""
import argparse
import json
import os
from pathlib import Path

from document_units import segment_latex,serialize


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path,nargs="+");parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    rows=[];seen=set()
    for source_path in args.input:
        for number,line in enumerate(source_path.read_text(encoding="utf-8").splitlines(),1):
            if not line.strip():continue
            raw=json.loads(line)
            document,units=segment_latex(raw)
            identity=(document.document_id,document.version)
            if identity in seen:raise ValueError(f"Duplicate document/version in {source_path}:{number}")
            seen.add(identity);rows.append(serialize(document,units))
    if not rows:raise ValueError("No documents")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temp=args.output.with_name(args.output.name+".tmp")
    with temp.open("x",encoding="utf-8") as out:
        for row in rows:out.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
        out.flush();os.fsync(out.fileno())
    os.replace(temp,args.output)
    print(json.dumps({"documents":len(rows),"units":sum(len(r["units"]) for r in rows),
                      "output":str(args.output)},indent=2))


if __name__=="__main__":main()
