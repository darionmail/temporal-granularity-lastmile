"""Road routing for sym5 assignments (integer parcel splits of hotspot BUs). A split BU is visited by every district that holds a share;
its within-BU term is scaled by the share (BHH ~ sqrt(nA); splitting n and A by f gives f*sqrt(nA)). Designs restricted by argv[2:] if given."""
import pickle, numpy as np, pandas as pd, sys, time
from routing import route_multi, intra
dep=sys.argv[1]; keep=sys.argv[2:]
M=pickle.load(open('road_mats.pkl','rb'))[dep]; D=M['D']; T=M['T']; circ=M['circ']; bix={b:i+1 for i,b in enumerate(M['bu'])}
A=pd.read_csv(f'assign_final_{dep}.csv.gz')
if keep: A=A[A.design.isin(keep)]
d=pd.read_pickle('deliv.pkl'); d=d[(d.depot==dep)&(d.dow<5)]; d['dstr']=d.date.dt.strftime('%Y-%m-%d')
ib={k:intra(g[['x','y']].values)*circ for k,g in d.groupby(['dstr','bu'])}
rows=[]; t0=time.time(); cache={}
for (day,des,k),g in A.groupby(['date','design','k']):
    key=(day,tuple(sorted(g.bu)))
    if key not in cache: cache[key]=route_multi([0]+[bix[b] for b in g.bu],D,T)[:2]
    km,mn=cache[key]
    rows.append((day,des,k,g.n.sum(),len(g),km,mn,sum(ib.get((day,b),0.0)*f for b,f in zip(g.bu,g.f))))
R=pd.DataFrame(rows,columns=['date','design','k','parcels','stops','route_km','route_min','intra_km']); R.to_csv(f'road_final_{dep}.csv',index=False)
print(dep,len(R),'routes',len(cache),'unique',round(time.time()-t0),'s',flush=True)
