"""MMLU check (post hoc): flips recomputed from the raw logliks without the analysis code, plus base-vs-base flips between every pair of draws, including 0-shot vs 3-shot pairs, which the main noise floors exclude."""
import json,glob,itertools,os,statistics as st
R='/var/tmp/smv5809/qnf/results/mmlu/full'
M={'llama':{'base':'meta-llama__Llama-3.1-8B-Instruct/fp','gptq':'llama3.1-8b-gptq_s0','awq':'llama3.1-8b-awq_s0','bnb4':'meta-llama__Llama-3.1-8B-Instruct/bnb4'},
'qwen':{'base':'Qwen__Qwen2.5-7B-Instruct/fp','gptq':'qwen2.5-7b-gptq_s0','awq':'qwen2.5-7b-awq_s0','bnb4':'Qwen__Qwen2.5-7B-Instruct/bnb4'}}
def load(m,c,d):
    fs=[f for f in glob.glob(f'{R}/{d}/{M[m][c]}/**/logliks_*.jsonl',recursive=True)]
    out={}
    for f in fs:
        for l in open(f):
            r=json.loads(l); ll=r['lls']
            p=max(range(len(ll)),key=lambda i:ll[i]); g=r['target']; out[os.path.basename(f),r['doc_id']]=(p,g)
    return out
D={'t':['t0','t1','t2'],'f':['f0','f1','f2']}
for m in M:
    X={(c,d):load(m,c,d) for c in M[m] for s in D for d in D[s]}
    fl=lambda a,b:100*sum(a[k][0]!=b[k][0] for k in a)/len(a)
    acc=lambda a:100*sum(v[0]==v[1] for v in a.values())/len(a)
    print(m,{len(v) for v in X.values()})
    for a,b in itertools.combinations(D['t']+D['f'],2): print('  base',a,b,round(fl(X['base',a],X['base',b]),2),'dacc',round(acc(X['base',b])-acc(X['base',a]),2))
    for c in ('gptq','awq','bnb4'):
        cf={d:fl(X['base',d],X[c,d]) for s in D for d in D[s]}
        for s in D:
            n=st.median(fl(X['base',a],X['base',b]) for a,b in itertools.combinations(D[s],2)); print('  ',c,s,'comp med',round(st.median(cf[d] for d in D[s]),2),'minus noise',round(st.median(cf[d] for d in D[s])-n,2))
        print('  ',c,'dacc',round(st.mean(acc(X[c,d])-acc(X['base',d]) for d in cf),3), 'comp med6',round(st.median(cf.values()),2))
