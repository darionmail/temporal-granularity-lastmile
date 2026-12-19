"""Exploratory familiarity analysis (Section 6.4). Input: deliv.pkl from prep.py (urban depots, weekdays).
Unit: consecutive scans of the same courier on the same day, in the same BU, at different addresses (>20 m apart),
interval 5 s - 20 min. Outcome: log interval. Familiarity: number of distinct days in the previous 28 days on which the
courier delivered in that BU (bins 0, 1-2, 3-5, 6-10, 11+). Controls: log(distance+1), log(parcels of the courier in the BU that day).
Fixed effects: courier-day and BU-month (alternating demeaning, 25 iterations). SE clustered by courier."""
import pandas as pd, numpy as np, sys
d=pd.read_pickle(sys.argv[1] if len(sys.argv)>1 else 'deliv.pkl'); d=d[(d.depot!='Depot05')&(d.dow<5)].sort_values(['cid','t']).reset_index(drop=True)
G=d.groupby(['cid','date']); d['gap']=G.t.diff().dt.total_seconds(); d['dist']=np.hypot(d.x-G.x.shift(),d.y-G.y.shift()); d['prevbu']=G.bu.shift()
cb=d.groupby(['cid','bu','date']).size().rename('kday').reset_index().sort_values(['cid','bu','date']); cb['dn']=(cb.date-pd.Timestamp('2025-01-01')).dt.days
fam=np.zeros(len(cb),int); key=(cb.cid.astype(str)+'|'+cb.bu).values; dn=cb.dn.values; j=0
for i in range(len(cb)):
    if i==0 or key[i]!=key[i-1]: j=i
    while dn[j]<dn[i]-28: j+=1
    fam[i]=i-j
cb['fam']=fam; d=d.merge(cb[['cid','bu','date','fam','kday']],on=['cid','bu','date'])
w=d[(d.gap>=5)&(d.gap<=1200)&(d.prevbu==d.bu)&(d.dist>20)].copy(); w['lg']=np.log(w.gap); w['m']=w.date.dt.month
w['fb']=pd.cut(w.fam,[-1,0,2,5,10,28],labels=['0','1-2','3-5','6-10','11+'])
X=np.column_stack([pd.get_dummies(w.fb,drop_first=True).values.astype(float),np.log(w.dist+1),np.log(w.kday)])
g1=w.groupby(['cid','date']).ngroup().values; g2=w.groupby(['bu','m']).ngroup().values
def dm(v):
    v=v.astype(float).copy()
    for _ in range(25):
        v-=np.bincount(g1,v)[g1]/np.bincount(g1)[g1]; v-=np.bincount(g2,v)[g2]/np.bincount(g2)[g2]
    return v
yd=dm(w.lg.values); Xd=np.column_stack([dm(X[:,k]) for k in range(X.shape[1])])
b=np.linalg.lstsq(Xd,yd,rcond=None)[0]; e=yd-Xd@b; XtX=np.linalg.inv(Xd.T@Xd)
cl=pd.factorize(w.cid)[0]; U=np.zeros((cl.max()+1,Xd.shape[1])); np.add.at(U,cl,Xd*e[:,None]); se=np.sqrt(np.diag(XtX@(U.T@U)@XtX))
names=['familiarity 1-2 days','familiarity 3-5 days','familiarity 6-10 days','familiarity 11+ days','log(distance+1)','log(parcels in BU that day)']
R=pd.DataFrame(dict(term=names,coef=b,se=se,pct_effect=100*(np.exp(b)-1),ci_lo_pct=100*(np.exp(b-1.96*se)-1),ci_hi_pct=100*(np.exp(b+1.96*se)-1)))
R['n_intervals']=len(w); R['n_couriers']=len(np.unique(cl)); R['reference']='familiarity 0 days'
R.round(4).to_csv('familiarity_results.csv',index=False); print(R.round(3).to_string())
counts=w.groupby('fb',observed=True).gap.agg(['size','median']); print(counts)
