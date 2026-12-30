import os, time
import numpy as np
from itertools import combinations
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine

def cosine_similarity(a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    d=np.linalg.norm(a)*np.linalg.norm(b)
    if d==0: raise ValueError("Cosine similarity is undefined for a zero vector.")
    return float(np.dot(a,b)/d)

def main():
    texts=[
    "Employees can reset their password from the account portal.",
    "I forgot my login credentials and cannot sign in.",
    "Annual leave requests must be submitted to a manager.",
    "Employees receive casual leave days each year.",
    "The office is open from nine in the morning until six.",
    "The company provides medical insurance to full-time staff.",
    "Travel expenses require receipts and manager approval.",
    "New employees receive a laptop during onboarding.",
    "The data retention policy defines document storage periods.",
    "The IT help desk can assist with network access problems."]
    model=SentenceTransformer("all-MiniLM-L6-v2")
    t=time.perf_counter(); v=model.encode(texts,convert_to_numpy=True,normalize_embeddings=True)
    print("Local dimensions:",v.shape[1],"time:",round(time.perf_counter()-t,4))
    if os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI
        c=OpenAI(); t=time.perf_counter()
        r=c.embeddings.create(model="text-embedding-3-small",input=texts)
        print("API dimensions:",len(r.data[0].embedding),"time:",round(time.perf_counter()-t,4))
    else: print("OPENAI_API_KEY not set; API call skipped.")
    for a,b in [([1,2,3],[2,4,6]),([1,0],[0,1]),([1,0],[-1,0])]:
        print(a,"vs",b,"->",round(cosine_similarity(a,b),1),
              "| sklearn:",round(float(sk_cosine(np.array(a).reshape(1,-1),np.array(b).reshape(1,-1))[0,0]),1))
    m=v@v.T; print("Similarity matrix:\n",np.round(m,3))
    pairs=sorted([(m[i,j],i,j) for i,j in combinations(range(10),2)],reverse=True)
    print("Top 3 pairs:")
    for s,i,j in pairs[:3]: print(round(float(s),4),texts[i],"<->",texts[j])
    print("No-common-word semantic pair: 'reset my password' <-> 'forgot my login credentials'")
    faq=["How can I reset my password?","Where can I download my payslip?","How many casual leave days do I get?","What are office working hours?","How do I claim travel expenses?","Who helps with laptop problems?"]
    fv=model.encode(faq,normalize_embeddings=True)
    for q in ["I cannot log into my account","I need my salary statement","When does the office close?"]:
        scores=model.encode([q],normalize_embeddings=True)@fv.T
        print("\n",q,[(faq[i],round(float(scores[0,i]),3)) for i in np.argsort(scores[0])[::-1][:3]])
    complaints=["My package arrived late.","The delivery was delayed.","I was charged twice.","My card was billed two times.","The mobile app crashes.","The application closes when opened."]
    cv=model.encode(complaints,normalize_embeddings=True); sim=cv@cv.T; threshold=.72
    print("Duplicate threshold:",threshold)
    for i in range(len(complaints)):
        for j in range(i+1,len(complaints)):
            if sim[i,j]>=threshold: print(round(float(sim[i,j]),3),complaints[i],"<->",complaints[j])
    headlines=["Central bank changes interest rates","Inflation drops this month","Stocks rise after earnings report","Government announces economic policy","New AI chip is released","Cybersecurity firm reports data breach","Cloud software platform launches","Technology startup receives funding","National cricket team wins series","Football club signs striker","Tennis player reaches final","Athlete breaks running record","Heavy rain causes flooding","Weather service warns of heatwave","Wildfire spreads across region","Air quality improves after rain"]
    hv=model.encode(headlines,normalize_embeddings=True); labels=KMeans(n_clusters=4,random_state=42,n_init=10).fit_predict(hv)
    names=["Business and Economy","Technology","Sports","Weather and Environment"]
    for c in sorted(set(labels)):
        print("\nCluster:",names[c]); [print("-",h) for h,l in zip(headlines,labels) if l==c]
    print("Choose local for offline use and control of sensitive data.")
    print("Choose API for managed infrastructure and simple deployment.")
    print("Compare semantic quality on representative queries.")
    print("Consider latency, dimensions, throughput, privacy and operating cost.")
if __name__=="__main__": main()
