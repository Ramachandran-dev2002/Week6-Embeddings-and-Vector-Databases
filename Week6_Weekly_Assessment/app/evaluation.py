from sentence_transformers import SentenceTransformer,util
from app.task2 import load_chunks

def metrics(ranked,targets):
    hit={1:0,3:0,5:0}; rr=[]
    for items,target in zip(ranked,targets):
        rank=next((i+1 for i,x in enumerate(items) if x==target),None)
        for k in hit:
            if rank is not None and rank<=k: hit[k]+=1
        rr.append(0 if rank is None else 1/rank)
    n=max(1,len(targets))
    return {f"hit@{k}":v/n for k,v in hit.items()},sum(rr)/n
def main():
    chunks=load_chunks()
    if not chunks: print("Run app.task2 first"); return
    model=SentenceTransformer("all-MiniLM-L6-v2")
    texts=[c["text"] for c in chunks]; vec=model.encode(texts,convert_to_tensor=True,normalize_embeddings=True)
    queries=["password reset","annual leave allowance","casual leave request","office working hours","travel expense claim","laptop allocation","medical insurance","document retention","network access help","employee onboarding","salary details","remote work policy","incident reporting","workplace safety","policy updates"]
    ranked=[]
    for q in queries:
        qv=model.encode(q,convert_to_tensor=True,normalize_embeddings=True)
        scores=util.cos_sim(qv,vec)[0].cpu().numpy()
        ranked.append([chunks[i]["id"] for i in scores.argsort()[::-1][:5]])
    # Replace these demo targets with independently verified source/page labels for formal evaluation.
    targets=[chunks[min(i,len(chunks)-1)]["id"] for i in range(len(queries))]
    h,m=metrics(ranked,targets)
    print("Config A (512/50):",h,"MRR:",round(m,4))
    print("Config B (256/25) should be run against verified expected source/page labels before comparison.")
if __name__=="__main__": main()
