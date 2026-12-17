"""Hotspot splitting + lambda frontier. Same plans/centres/rng as the paper.
PEN-S(l): PEN integer programme where Proposition-1 hotspot BUs (w_bd > mu_d(1+delta)) may be split fractionally.
DWS-HS: DWS centres + same split programme with lambda=0. Also PEN-H(l) (no split) for the frontier."""
import numpy as np, pandas as pd, lzma, sys, datetime as dt, scipy.sparse as sp
from scipy.optimize import linear_sum_assignment, milp, LinearConstraint, Bounds, linprog
import engine as E
DELTA=1/7; TARGET=70; BU=250; S3=np.sqrt(3); LAMS=[0,250,500,1000,2000,5000]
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
def band_ip(X,w,C,home,lam,split):
    n,K=len(X),len(C); W=w.sum(); lo,hi=W/K*(1-DELTA),W/K*(1+DELTA)
    Dm=np.sqrt(((X[:,None]-C[None])**2).sum(2))
    if home is not None: Dm=Dm+lam*(np.arange(K)[None,:]!=home[:,None])
    cost=(Dm*w[:,None]).ravel(); rows=np.repeat(np.arange(n),K); cols=np.arange(n*K); kk=np.tile(np.arange(K),n)
    Aeq=sp.csr_matrix((np.ones(n*K),(rows,cols)),shape=(n,n*K)); Aw=sp.csr_matrix((w[rows],(kk,cols)),shape=(K,n*K))
    integ=np.repeat((~split).astype(int),K)
    r=milp(cost,constraints=[LinearConstraint(Aeq,1,1),LinearConstraint(Aw,lo,hi)],integrality=integ,bounds=Bounds(0,1),options=dict(time_limit=10,mip_rel_gap=1e-3))
    if r.x is not None:
        Y=r.x.reshape(n,K); ns=~split; Y[ns]=np.eye(K)[Y[ns].argmax(1)]; Y[Y<1e-6]=0; Y/=Y.sum(1,keepdims=True); return Y,r.status
    r=linprog(cost,A_ub=sp.vstack([Aw,-Aw]),b_ub=np.r_[np.full(K,hi),np.full(K,-lo)],A_eq=Aeq,b_eq=np.ones(n),bounds=(0,None),method='highs')
    lab=r.x.reshape(n,K).argmax(1) if r.status==0 else Dm.argmin(1)
    return np.eye(K)[lab],2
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
            ia=np.where(act)[0]; wa=wd[ia]; hot=wa>mu*(1+DELTA); cert=bool(hot.any()); Ys={}; st={}
            for lam in LAMS:
                Ys[f'PEN-H{lam}'],st[f'PEN-H{lam}']=band_ip(X[ia],wa,CF,labFix[ia],lam,np.zeros(len(ia),bool))
                if cert: Ys[f'PEN-S{lam}'],st[f'PEN-S{lam}']=band_ip(X[ia],wa,CF,labFix[ia],lam,hot)
                else: Ys[f'PEN-S{lam}'],st[f'PEN-S{lam}']=Ys[f'PEN-H{lam}'],st[f'PEN-H{lam}']
            l,Cw=E.cap_kmeans(X[act],wd[act],K,C0=Cw,rng=rng)
            Ys['DWS-HS'],st['DWS-HS']=band_ip(X[ia],wa,Cw,None,0,hot)
            l,Cc=E.cap_kmeans(X[act],wd[act],K,rng=rng)   # keeps the rng sequence identical to the paper
            if Cc_prev is not None:
                r_,c_=linear_sum_assignment(np.linalg.norm(Cc[:,None]-Cc_prev[None],axis=2)); perm=np.empty(K,int); perm[r_]=c_; Cc=Cc[np.argsort(perm)]
            Cc_prev=Cc
            H=np.eye(K)[labFix[ia]]
            for name,Y in Ys.items():
                L=(Y*wa[:,None]).sum(0); prev=last.setdefault(name,{})
                has=np.array([b in prev for b in ia])
                if has.any():
                    P=np.array([prev[b] for b in ia[has]]); cont=(wa[has]*np.minimum(Y[has],P).sum(1)).sum()/wa[has].sum()
                else: cont=np.nan
                for j,b in enumerate(ia): prev[b]=Y[j]
                out.append(dict(depot=depot,test=t+1,date=str(day),design=name,K=K,cert=cert,status=st[name],nsplit=int(((Y>0).sum(1)>1).sum()),
                    inband=((L>=mu*(1-DELTA)-1e-6)&(L<=mu*(1+DELTA)+1e-6)).mean(),cv=L.std()/L.mean(),cont=cont,moved=(wa*(1-(Y*H).sum(1))).sum()/wa.sum()))
                jj,kk=np.nonzero(Y)
                asg.append(pd.DataFrame(dict(depot=depot,date=str(day),design=name,bu=[ids[ia[j]] for j in jj],k=kk,f=Y[jj,kk],n=wa[jj]*Y[jj,kk])))
        print(depot,t,flush=True)
    pd.DataFrame(out).to_csv(f'sym3_{depot}.csv',index=False); pd.concat(asg,ignore_index=True).to_csv(f'assign_sym3_{depot}.csv.gz',index=False)
if __name__=='__main__': run(sys.argv[1],sys.argv[2])
