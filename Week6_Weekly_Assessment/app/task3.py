import time
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient,models
from app.task2 import load_chunks

def main():
    print("ANN: Approximate nearest-neighbour search avoids exhaustive comparisons for faster retrieval.")
    print("HNSW: Hierarchical Navigable Small World is a graph-based ANN index.")
    print("It navigates layered proximity graphs to locate likely nearest vectors.")
    print("It trades a small amount of recall for lower search latency.")
    print("efSearch and graph construction parameters tune the speed/recall balance.")
    rng=np.random.default_rng(42); x=rng.random((50000,384),dtype=np.float32); q=rng.random((100,384),dtype=np.float32)
    faiss.normalize_L2(x); faiss.normalize_L2(q)
    exact=faiss.IndexFlatIP(384); exact.add(x); t=time.perf_counter(); _,a=exact.search(q,10); te=time.perf_counter()-t
    h=faiss.IndexHNSWFlat(384,32,faiss.METRIC_INNER_PRODUCT); h.hnsw.efSearch=64; h.add(x)
    t=time.perf_counter(); _,b=h.search(q,10); th=time.perf_counter()-t
    recall=np.mean([len(set(i)&set(j))/10 for i,j in zip(a,b)])
    print(f"Exact: {te*1000:.2f} ms | HNSW: {th*1000:.2f} ms | recall@10: {recall:.4f}")
    chunks=load_chunks()
    if not chunks: print("No chunks available"); return
    model=SentenceTransformer("all-MiniLM-L6-v2"); vec=model.encode([c["text"] for c in chunks],normalize_embeddings=True)
    client=QdrantClient(":memory:"); name="week6_chunks"
    client.create_collection(name,vectors_config=models.VectorParams(size=384,distance=models.Distance.COSINE),hnsw_config=models.HnswConfigDiff(m=16,ef_construct=100))
    points=[models.PointStruct(id=i+1,vector=v.tolist(),payload={**c["metadata"],"text":c["text"],"stable_id":c["id"]}) for i,(c,v) in enumerate(zip(chunks,vec))]
    client.upsert(name,points); n1=client.count(name,exact=True).count
    client.upsert(name,points); n2=client.count(name,exact=True).count
    print("Qdrant points after upsert 1/2:",n1,n2)
    qv=model.encode("employee leave policy",normalize_embeddings=True).tolist()
    res=client.query_points(name,query=qv,limit=5,query_filter=models.Filter(must=[models.FieldCondition(key="doc_type",match=models.MatchValue(value="TXT")),models.FieldCondition(key="page",range=models.Range(gte=1))])).points
    print("Filtered results:",len(res))
    for p in res: print(round(p.score,4),p.payload["source"],p.payload["page"])
    source=chunks[0]["metadata"]["source"]
    client.delete(name,points_selector=models.FilterSelector(filter=models.Filter(must=[models.FieldCondition(key="source",match=models.MatchValue(value=source))])))
    print("Deleted source:",source,"remaining:",client.count(name,exact=True).count)
    print("pgvector vs Qdrant: see README; this run uses Qdrant local in-memory mode.")
if __name__=="__main__": main()
