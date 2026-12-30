import hashlib,re
from pathlib import Path
from datetime import date
import fitz
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

DOCS=Path(__file__).resolve().parents[1]/"data"/"documents"
def extract(path):
    p=Path(path); ext=p.suffix.lower()
    if ext==".pdf":
        with fitz.open(p) as d: return [{"text":x.get_text(),"page":i+1} for i,x in enumerate(d)]
    if ext==".docx": return [{"text":"\n".join(x.text for x in Document(p).paragraphs),"page":1}]
    if ext==".txt": return [{"text":p.read_text(encoding="utf-8"),"page":1}]
    raise ValueError("Unsupported document type")
def fixed(text,size=512,overlap=50):
    words=text.split(); step=max(1,size-overlap)
    return [" ".join(words[i:i+size]) for i in range(0,len(words),step)]
def sentence_chunks(text):
    sentences=re.split(r"(?<=[.!?])\s+",text.strip()); out=[]; cur=[]
    for s in sentences:
        cur.append(s)
        if len(" ".join(cur).split())>=100: out.append(" ".join(cur)); cur=[]
    if cur: out.append(" ".join(cur))
    return out
def recursive(text,size=512,overlap=50):
    return RecursiveCharacterTextSplitter(chunk_size=size,chunk_overlap=overlap).split_text(text)
def stable_id(source,page,index,text):
    return hashlib.sha256(f"{source}|{page}|{index}|{text}".encode()).hexdigest()
def describe_chunk(m):
    return f"{m['source']} | page {m['page']} | {m['section']} | chunk {m['chunk_index']}"
def load_chunks(size=512,overlap=50):
    records=[]
    for p in sorted(DOCS.iterdir()):
        if p.suffix.lower() not in {".pdf",".docx",".txt"}: continue
        for pg in extract(p):
            for i,part in enumerate(recursive(pg["text"],size,overlap)):
                section=next((x.strip("# ").strip() for x in pg["text"].splitlines() if x.strip() and len(x)<100),"General")
                m={"source":p.name,"page":pg["page"],"section":section,"created_date":date.today().isoformat(),"chunk_index":i,"doc_type":p.suffix[1:].upper()}
                records.append({"id":stable_id(p.name,pg["page"],i,part),"text":part,"metadata":m})
    return records
def main():
    paths=[p for p in DOCS.iterdir() if p.suffix.lower() in {".pdf",".docx",".txt"}]
    print("Source documents:",len(paths))
    alltext="\n".join(pg["text"] for p in paths for pg in extract(p))
    print("Fixed 512/50:",len(fixed(alltext)))
    print("Sentence chunks:",len(sentence_chunks(alltext)))
    print("Recursive 512/50:",len(recursive(alltext)))
    a=load_chunks(); b=load_chunks()
    print("Run 1:",len(a),"Run 2:",len(b),"No growth:",len({x["id"] for x in a})==len({x["id"] for x in b}))
    if a: print("Citation:",describe_chunk(a[0]["metadata"]))
    changed=alltext+"\nAn edited paragraph was added."
    print("One edit changes stable content ID:",stable_id("demo.txt",1,0,alltext)!=stable_id("demo.txt",1,0,changed))
if __name__=="__main__": main()
