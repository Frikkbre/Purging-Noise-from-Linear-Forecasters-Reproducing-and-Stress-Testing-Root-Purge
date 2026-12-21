import re,glob,os,collections,statistics as st
HERE=os.path.dirname(os.path.abspath(__file__))  # writes rerun_all_runs.csv; print the table into summary.txt
R=re.compile(r"Step: (\d+), lr: ([\d.e+-]+) \| Train loss:([\d.]+) mse:([\d.]+) checker:([\d.]+) \| Vali loss: ([\d.]+)/([\d.]+) \| Test loss: ([\d.]+)/([\d.]+)")
rows=[]
for f in sorted(glob.glob(os.path.join(HERE,'logs','*.log'))):
    m=re.search(r'frac0.1_(\w+)_lam([\d.]+)_seed(\d+)',f); mode,lam,seed=m.group(1),float(m.group(2)),int(m.group(3))
    t=open(f).read()
    if 'end_train' not in t: continue
    steps=[tuple(map(float,x)) for x in R.findall(t)]
    best=None
    for s in steps:
        if best is None or s[5]<=best[5]: best=s
    rows.append(dict(mode=mode,lam=lam,seed=seed,step=int(best[0]),val=best[5],test=best[7],test_mae=best[8],tr_mse_best=best[3],chk_best=best[4],tr_mse_final=steps[-1][3],chk_final=steps[-1][4],n=len(steps)))
import csv
with open(os.path.join(HERE,'rerun_all_runs.csv'),'w',newline='') as fh:
    w=csv.DictWriter(fh,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
g=collections.defaultdict(list)
for r in rows: g[(r['mode'],r['lam'])].append(r)
print(f"{'mode':9}{'lam':>6}{'n':>3}{'val':>8}{'test':>8}{'sd':>7}{'mae':>7}{'bestStep':>9}{'trMSE@best':>11}{'chk@best':>9}{'trMSEfin':>9}")
for k in sorted(g):
    v=g[k]; te=[r['test'] for r in v]
    print(f"{k[0]:9}{k[1]:6}{len(v):3}{st.mean(r['val'] for r in v):8.4f}{st.mean(te):8.4f}{(st.stdev(te) if len(te)>1 else 0):7.4f}{st.mean(r['test_mae'] for r in v):7.4f}{st.mean(r['step'] for r in v):9.0f}{st.mean(r['tr_mse_best'] for r in v):11.4f}{st.mean(r['chk_best'] for r in v):9.4f}{st.mean(r['tr_mse_final'] for r in v):9.4f}")
