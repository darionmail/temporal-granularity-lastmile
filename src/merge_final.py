"""Final integer, minimal-split variants: sym5 assignments on non-flagged days + sym6 on flagged days.
Recomputes per depot-day: in band (integer bounds), CV, continuity (eligible-BU overlap), moved share, eligible and retained parcels."""
import pandas as pd, numpy as np, math
deps=['Depot01','Depot02','Depot03','Depot04']; out=[]; allA=[]
for dep in deps:
    A5=pd.read_csv(f'assign_sym5_{dep}.csv.gz'); A6=pd.read_csv(f'assign_sym6_{dep}.csv.gz'); s5=pd.read_csv(f'sym5_{dep}.csv')
    flag=set(zip(A6.date,A6.design)); A5=A5[[ (d,g) not in flag for d,g in zip(A5.date,A5.design)]]
    A=pd.concat([A5,A6]).sort_values(['design','date']); allA.append(A)
    home=pd.read_csv(f'assign_sym_{dep}.csv.gz'); home=home[home.design=='FIX'].set_index(['date','bu']).k
    meta=s5[['date','K','V','cert']].drop_duplicates().set_index('date')
    for des,G in A.groupby('design'):
        last={}; cur_month=None
        for day,a in G.groupby('date'):
            mo=day[:7]
            if mo!=cur_month: last={}; cur_month=mo
            K=int(meta.loc[day,'K']); V=meta.loc[day,'V']; mu=V/K; lo=math.ceil(mu*6/7-1e-9); hi=math.floor(mu*8/7+1e-9)
            L=np.zeros(K); np.add.at(L,a.k.values,a.n.values)
            w=a.groupby('bu').n.sum(); Y={b:dict(zip(g.k,g.f)) for b,g in a.groupby('bu')}
            el=[b for b in w.index if b in last]
            ov={b:sum(min(Y[b].get(k,0),last[b].get(k,0)) for k in set(Y[b])|set(last[b])) for b in el}
            ret=sum(w[b]*ov[b] for b in el); elig=w[el].sum()
            hk=home.reindex([(day,b) for b in a.bu]).values
            moved=a.n[a.k.values!=hk].sum()/V
            for b in w.index: last[b]=Y[b]
            out.append(dict(depot=dep,date=day,design=des,K=K,V=V,cert=bool(meta.loc[day,'cert']),inband=((L>=lo)&(L<=hi)).mean(),viol=int(((L<lo)|(L>hi)).sum()),
                            cv=L.std()/L.mean(),cont=ret/elig if elig>0 else np.nan,elig=elig,retained=ret,moved=moved,
                            n_shared=int((a.groupby('bu').k.nunique()>1).sum()),max_dist_per_bu=int(a.groupby('bu').k.nunique().max())))
    A.to_csv(f'assign_final_{dep}.csv.gz',index=False)
R=pd.DataFrame(out); R.to_csv('final_int_metrics.csv',index=False)
print(R.groupby('design')[['inband','viol','cv','cont','moved','n_shared','max_dist_per_bu']].agg(['mean','max']).round(4).to_string())
print('eligible parcels equal across designs:',R.groupby(['depot','date']).elig.nunique().max()==1)
