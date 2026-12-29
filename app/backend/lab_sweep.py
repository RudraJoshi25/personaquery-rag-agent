"""Lab only: does always adding core profile passages help?"""
import os
os.environ["LOG_TO_STDOUT"]="0"
from statistics import mean
from src.eval.metrics import evidence_coverage as cov, full_coverage as full
from src.eval.visitor_set import load_set, chunk_label
from src.rag import retrieve_custom as rc
from src.rag.questions import is_broad
S=rc._get_store()
base=load_set(); fresh=load_set("src/eval/fresh_qa.jsonl")
sets={"dev":[r for r in base if r["split"]=="dev"],"held":[r for r in base if r["split"]=="held"],"fresh1":fresh,"fresh2":load_set("src/eval/fresh2_qa.jsonl")}
prof=rc._profile_hits(S,None); print("profile",[chunk_label(h) for h in prof])
memo={}
def top(q,k):
    if q not in memo: memo[q]=rc._search(S,q,20,None)
    return memo[q][:k]
def pinned(q,k,pins):
    got=top(q,k); ids={h["metadata"]["doc_id"] for h in got}
    return got+[h for h in pins if h["metadata"]["doc_id"] not in ids]
def route(f): return lambda q: prof if is_broad(q) else f(q)
P=lambda *i:[prof[j] for j in i if j<len(prof)]
V={"A top8 (now)":route(lambda q:top(q,8)),"B top12":route(lambda q:top(q,12)),"B13 top13":route(lambda q:top(q,13)),
"8+4":route(lambda q:pinned(q,8,P(0,1,2,3))),"8+5":route(lambda q:pinned(q,8,P(0,1,2,3,4))),
"8+7":route(lambda q:pinned(q,8,prof)),"6+5":route(lambda q:pinned(q,6,P(0,1,2,3,4))),"7+5":route(lambda q:pinned(q,7,P(0,1,2,3,4))),
"6+7":route(lambda q:pinned(q,6,prof)),"8+5 no route":lambda q:pinned(q,8,P(0,1,2,3,4)),"8+7 no route":lambda q:pinned(q,8,prof),"6+7 no route":lambda q:pinned(q,6,prof)}
print(f"{'':16}"+"".join(f"{n+' cov/full':>18}" for n in sets)+"   n  chars")
V={k:v for k,v in V.items() if k in ("A top8 (now)","B13 top13","8+7","8+7 no route")}
for name,f in V.items():
    out=[];n=[];ch=[]
    for rows in sets.values():
        sc=[]
        for r in rows:
            h=f(r["question"]); n.append(len(h)); ch.append(sum(len(x["text"]) for x in h))
            if r["evidence"]: sc.append((cov(r["evidence"],h,99),full(r["evidence"],h,99),r["id"]))
        out.append(f"{100*mean(s[0] for s in sc):.1f}/{100*mean(float(s[1]) for s in sc):.0f}")
        if 1: print("   miss",name,[s[2] for s in sc if s[0]<1])
    print(f"{name:16}"+"".join(f"{o:>18}" for o in out)+f"  {mean(n):.1f} {mean(ch):.0f}")
