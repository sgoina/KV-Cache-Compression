import json,os
from collections import defaultdict
L=lambda p:{r["id"]:r for r in map(json.loads,open(p,encoding="utf-8"))} if os.path.exists(p) else {}
T=defaultdict(lambda:[0,0.,0.,0.]); W=[]
for d,cs in (("home8/anchor_out",("dm1t",)),("c_out",("dm1t",))):
    for t in ("doc","full"):
        b=L(f"{d}/{t}-bf16.jsonl")
        for c in cs:
            for i,r in L(f"{d}/{t}-{c}.jsonl").items():
                if i not in b: continue
                k=i.split("/")[0]+("/"+i.split("/")[2] if i.startswith("ruler") else ""); v=T[k]; v[0]+=1; v[1]+=b[i]["score"]; v[2]+=r["score"]; v[3]+=r["kl"]
                if r["score"]<b[i]["score"]-.05: W.append((t,i,round(b[i]["score"],2),round(r["score"],2),round(r["kl"],2),b[i]["answer"][:130].replace("\n"," "),r["answer"][:130].replace("\n"," ")))
for k,v in sorted(T.items(),key=lambda x:(x[1][2]-x[1][1])): print(f"{k:28s} n {v[0]:3d} bf16 {v[1]/v[0]:.2f} dm1t {v[2]/v[0]:.2f} KL {v[3]/v[0]:.2f}")
for w in W: print(w)
