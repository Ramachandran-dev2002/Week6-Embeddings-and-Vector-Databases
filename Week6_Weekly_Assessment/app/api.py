import os,tempfile
from pathlib import Path
from fastapi import FastAPI,UploadFile,File,Header,HTTPException,Depends
from pydantic import BaseModel,Field
from sentence_transformers import SentenceTransformer
from app.task2 import extract,recursive,stable_id

app=FastAPI(title="Week 6 Semantic Search")
MODEL=None; RECORDS=[]; API_KEY=os.getenv("SEARCH_API_KEY","change-this-demo-key")
def auth(x_api_key:str=Header(default="")):
    if x_api_key!=API_KEY: raise HTTPException(401,"Invalid or missing API key")
@app.on_event("startup")
def startup():
    global MODEL
    MODEL=SentenceTransformer("all-MiniLM-L6-v2")
class SearchRequest(BaseModel):
    query:str=Field(min_length=1)
    top_k:int=Field(default=5,ge=1,le=20)
    doc_type:str|None=None
    min_score:float|None=Field(default=None,ge=-1,le=1)
def model():
    global MODEL
    if MODEL is None: MODEL=SentenceTransformer("all-MiniLM-L6-v2")
    return MODEL
@app.get("/health")
def health(): return {"status":"ok","indexed_chunks":len(RECORDS)}
@app.post("/documents",dependencies=[Depends(auth)])
async def upload(file:UploadFile=File(...)):
    suffix=Path(file.filename or "").suffix.lower()
    if suffix not in {".pdf",".docx",".txt"}: raise HTTPException(400,"PDF, DOCX or TXT required")
    with tempfile.NamedTemporaryFile(suffix=suffix,delete=False) as f:
        f.write(await file.read()); temp=Path(f.name)
    try:
        new=[]
        for pg in extract(temp):
            for i,txt in enumerate(recursive(pg["text"],512,50)):
                meta={"source":file.filename,"page":pg["page"],"section":"General","chunk_index":i,"doc_type":suffix[1:].upper()}
                new.append({"id":stable_id(file.filename,pg["page"],i,txt),"text":txt,"metadata":meta})
        embeddings=model().encode([x["text"] for x in new],normalize_embeddings=True)
        existing={x["id"]:x for x in RECORDS}
        for item,emb in zip(new,embeddings): item["vector"]=emb; existing[item["id"]]=item
        RECORDS.clear(); RECORDS.extend(existing.values())
        return {"source":file.filename,"indexed_chunks":len(new),"total_chunks":len(RECORDS)}
    finally: temp.unlink(missing_ok=True)
@app.post("/search",dependencies=[Depends(auth)])
def search(req:SearchRequest):
    if not RECORDS: return {"results":[]}
    q=model().encode(req.query,normalize_embeddings=True); out=[]
    for r in RECORDS:
        if req.doc_type and r["metadata"]["doc_type"].lower()!=req.doc_type.lower(): continue
        score=float(q@r["vector"])
        if req.min_score is not None and score<req.min_score: continue
        out.append({"source":r["metadata"]["source"],"page":r["metadata"]["page"],"section":r["metadata"]["section"],"score":score,"text":r["text"]})
    out.sort(key=lambda x:x["score"],reverse=True)
    return {"results":out[:req.top_k]}
