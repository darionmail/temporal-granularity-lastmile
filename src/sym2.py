"""Symmetric-balancing experiment (reviewer 2, point 1).
Re-runs FIX, PEN(1 km), DWS, DCS exactly as in the paper (same BU order, rng seed 42 sequence),
and adds: DWS-H / DCS-H = daily re-optimised centres + the same hard-band integer programme as PEN (lambda=0),
          PEN-LP = PEN objective with the same LP-relaxation + largest-share rounding and eps=0.05 target as FIX/DWS/DCS.
Metrics per design-day: in-band share (+-14%, 1e-6 tol), workload CV, continuity, moved share, Proposition-1 flag, solver status."""
import numpy as np, pandas as pd, lzma, sys, datetime as dt
from scipy.optimize import linear_sum_assignment
import engine as E
DELTA=1/7; LAM=1000; TARGET=70; BU=250; S3=np.sqrt(3)
def hex_center(q,r,s): return s*S3*(q+r/2), s*1.5*r
def load(path,depot):
    rows=[]; cur=None
    for line in lzma.open(path,'rt'):
        line=line.rstrip('\n')
        if line.startswith('#'):
            p=line[1:].split(';'); cur=p[0]; bus=[tuple(map(int,x.split(','))) for x in p[1:]]; continue
        if cur!=depot: continue
        doy,rest=line.split(':',1); date=dt.date(2025,1,1)+dt.timedelta(int(doy)-1)
        for x in rest.split(';'):
            i,n=map(int,x.split(',')); q,r=bus[i]; rows.append((date,f'{q}_{r}',n))
    d=pd.DataFrame(rows,columns=['date','bu','n']); d['m']=pd.to_datetime(d.date).dt.month; return d
def bu_xy(ids):
    q,r=np.array([list(map(int,b.split('_'))) for b in ids]).T; return np.c_[hex_center(q,r,BU)]
def ip(X,w,C,home=None,lam=0.0):
    n0=len(E.LOG); l=E.assign_lp(X,w,C,eps=DELTA,home=home,lam=lam,integer=True); return l,E.LOG[n0]['status']
def run(depot,path):
    d=load(path,depot); rng=np.random.default_rng(seed=42); out=[]; asg=[]
    for t in range(1,12):
        tr=d[d.m==t]; te=d[d.m==t+1]
        ids=sorted(set(tr.bu)|set(te.bu)); bpos={b:i for i,b in enumerate(ids)}; X=bu_xy(ids)
        wtr=np.zeros(len(ids)); c=tr.groupby('bu').n.sum(); wtr[[bpos[b] for b in c.index]]=c.values/tr.date.nunique()
        K=max(2,int(round(tr.n.sum()/tr.date.nunique()/TARGET)))
        m=wtr>0; labF,CF=E.cap_kmeans(X[m],wtr[m],K,rng=rng)
        labFix=np.argmin(((X[:,None]-CF[None])**2).sum(2),1); labFix[np.where(m)[0]]=labF
        Cw=CF.copy(); Cc_prev=None; last={}
        for day,g in te.groupby('date'):
            wd=np.zeros(len(ids)); wd[[bpos[b] for b in g.bu]]=g.n.values; act=wd>0; mu=wd.sum()/K
            cert=bool(wd.max()>mu*(1+DELTA)); labs={}; st={}
            labs['FIX']=labFix
            l,s=ip(X[act],wd[act],CF,home=labFix[act],lam=LAM); tmp=labFix.copy(); tmp[act]=l; labs['PEN']=tmp; st['PEN']=s
            l=E.assign_lp(X[act],wd[act],CF,eps=0.05,home=labFix[act],lam=LAM,integer=False); tmp=labFix.copy(); tmp[act]=l; labs['PEN-LP']=tmp
            l,Cw=E.cap_kmeans(X[act],wd[act],K,C0=Cw,rng=rng); tmp=labFix.copy(); tmp[act]=l; labs['DWS']=tmp
            l,s=ip(X[act],wd[act],Cw); tmp=labFix.copy(); tmp[act]=l; labs['DWS-H']=tmp; st['DWS-H']=s
            l,Cc=E.cap_kmeans(X[act],wd[act],K,rng=rng)
            if Cc_prev is not None:
                r_,c_=linear_sum_assignment(np.linalg.norm(Cc[:,None]-Cc_prev[None],axis=2)); perm=np.empty(K,int); perm[r_]=c_; l=perm[l]; Cc=Cc[np.argsort(perm)]
            Cc_prev=Cc; tmp=np.full(len(ids),-1); tmp[act]=l; labs['DCS']=tmp
            l,s=ip(X[act],wd[act],Cc); tmp=np.full(len(ids),-1); tmp[act]=l; labs['DCS-H']=tmp; st['DCS-H']=s
            ia=np.where(act)[0]; wa=wd[ia]
            for name,lab in labs.items():
                asg.append(pd.DataFrame(dict(depot=depot,date=str(day),design=name,bu=[ids[b] for b in ia],k=lab[ia],n=wa.astype(int))))
                L=np.bincount(lab[ia],weights=wa,minlength=K)
                prev=last.setdefault(name,{}); pl=np.array([prev.get(b,-9) for b in ia]); has=pl!=-9
                cont=(wa[has]*(pl[has]==lab[ia][has])).sum()/wa[has].sum() if has.any() else np.nan
                for b in ia: prev[b]=lab[b]
                out.append(dict(depot=depot,test=t+1,date=str(day),design=name,K=K,V=wd.sum(),cert=cert,status=st.get(name,np.nan),
                    inband=((L>=mu*(1-DELTA)-1e-6)&(L<=mu*(1+DELTA)+1e-6)).mean(),cv=L.std()/L.mean(),cont=cont,
                    moved=(wa*(lab[ia]!=labFix[ia])).sum()/wa.sum()))
        print(depot,t,flush=True)
    pd.DataFrame(out).to_csv(f'sym_{depot}.csv',index=False); pd.concat(asg,ignore_index=True).to_csv(f'assign_sym_{depot}.csv.gz',index=False)
if __name__=='__main__': run(sys.argv[1],sys.argv[2])
