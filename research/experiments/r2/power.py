"""How wide is the 90% interval of the relative performance for N items, and what does a draw of 30 official items look like?"""
import json,random,os
from collections import defaultdict
L=lambda p:{r["id"]:r for r in map(json.loads,open(p,encoding="utf-8"))} if os.path.exists(p) else {}
P=defaultdict(list); seen=set()
for d in ("home7/anchor_out","c_out"):
    for t in ("doc","full"):
        b=L(f"{d}/{t}-bf16.jsonl")
        for c in ("dm1t","v6_820" if d[0]=="h" else "dm1g"):
            for i,r in L(f"{d}/{t}-{c}.jsonl").items():
                if i in b and (t,i,c[-1]) not in seen: seen.add((t,i,c[-1])); P["ruler" if i.startswith("ruler") else "other"].append((b[i]["score"],r["score"]))
random.seed(0); f=lambda s:100*sum(y for _,y in s)/max(1e-9,sum(x for x,_ in s))
for k,v in P.items(): print(k,len(v),"relative %.1f"%f(v),"items worse %.1f%% better %.1f%%"%(100*sum(y<x-.05 for x,y in v)/len(v),100*sum(y>x+.05 for x,y in v)/len(v)))
for n in (100,234,468,1000,2000,6500):
    z=sorted(f(random.choices(P["ruler"],k=n)) for _ in range(1500)); print("RULER items",n,"90%% interval +-%.1f"%((z[1425]-z[75])/2))
z=[f(random.choices(P["ruler"],k=30)) for _ in range(20000)]; print("30 official items like RULER: +-%.1f"%((sorted(z)[19000]-sorted(z)[1000])/2),"P(>=95) %.2f P(>=90) %.2f"%(sum(x>=95 for x in z)/2e4,sum(x>=90 for x in z)/2e4))
