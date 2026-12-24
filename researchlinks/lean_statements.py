"""Derive conservative statement-only Lean text from the pinned declaration corpus."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from fresh_index import digest_file


BOUNDARY=re.compile(r"(?:where\b|termination_by\b|decreasing_by\b)")
OPEN={"(":")","[":"]","{":"}","⟨":"⟩","⦃":"⦄","⟦":"⟧"}


def declaration_statement(text):
    """Mask comments, then stop at a top-level body delimiter.

    This is a lexical approximation, not Lean elaboration; the offset is
    relative to the original source and comments are whitespace-masked.
    """
    visible=list(text);stack=[];i=0;end=len(text);reason="already_statement"
    while i<len(text):
        if text.startswith("--",i):
            j=text.find("\n",i);j=len(text) if j<0 else j
            visible[i:j]=" "*(j-i);i=j;continue
        if text.startswith("/-",i):
            j=i+2;depth=1
            while j<len(text) and depth:
                if text.startswith("/-",j):depth+=1;j+=2
                elif text.startswith("-/",j):depth-=1;j+=2
                else:j+=1
            visible[i:j]=["\n" if c=="\n" else " " for c in text[i:j]];i=j;continue
        c=text[i]
        if c in ('"','«'):
            closing='"' if c=='"' else '»';i+=1
            while i<len(text):
                if closing=='"' and text[i]=='\\':i+=2;continue
                if text[i]==closing:i+=1;break
                i+=1
            continue
        if not stack:
            if text.startswith(":=",i):end=i;reason="assignment";break
            if (i==0 or not (text[i-1].isalnum() or text[i-1] in "_'")) and BOUNDARY.match(text,i):
                end=i;reason="body_keyword";break
            if c=="|" and not text[text.rfind("\n",0,i)+1:i].strip():
                end=i;reason="equation_body";break
        if c in OPEN:stack.append(OPEN[c])
        elif stack and c==stack[-1]:stack.pop()
        i+=1
    statement="".join(visible[:end]).strip()
    return statement,end,reason


def build(source: Path, output: Path, manifest: Path):
    if output.exists() or manifest.exists():raise FileExistsError("Statement artifacts already exist")
    counts={};total=0;source_hash=digest_file(source)
    with source.open(encoding="utf-8") as f,output.open("x",encoding="utf-8") as out:
        for line in f:
            row=json.loads(line);text=row["text"]
            statement,end,reason=declaration_statement(text)
            if not statement:raise ValueError(f"Empty declaration header for {row['_id']}")
            out.write(json.dumps(row|{"text":statement,"original_text_sha256":hashlib.sha256(text.encode()).hexdigest(),
                                     "original_char_end":end,"transformation":reason},ensure_ascii=False)+"\n")
            counts[reason]=counts.get(reason,0)+1;total+=1
    if digest_file(source)!=source_hash:raise ValueError("Source changed during transformation")
    audit={"source_sha256":source_hash,"statement_corpus_sha256":digest_file(output),"count":total,
           "transformation":"lean_statement_lexical_v1","counts":counts,
           "limitations":"Lexical comment masking and top-level body delimiter stripping; not elaborated Lean syntax. Definitions may omit needed bodies. Proof origin IDs are unavailable in the upstream retrieval dataset."}
    with manifest.open("x") as f:json.dump(audit,f,indent=2)
    return audit


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path);parser.add_argument("output",type=Path);parser.add_argument("manifest",type=Path)
    args=parser.parse_args();print(json.dumps(build(args.source,args.output,args.manifest),indent=2))
