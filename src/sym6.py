"""Minimal integer hotspot splitting (final version). As sym5, but a flagged BU may be shared by at most m_b districts,
m_b = ceil(w_bd / floor(mu_d(1+delta))) (the minimum number of districts that can hold it); if proven infeasible, m_b is raised by 1 (up to +3).
Only flagged days are solved here; on all other days the programme is identical to sym5 (no flagged BU)."""
import numpy as np, pandas as pd, sys, time, math, scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds, linprog
import engine as E
from sym3_helpers import load, bu_xy, DELTA, TARGET
LAMS=[0,250,500,1000,2000,5000]
def band_min(X,w,C,home,lam,split,extra,time_limit=10):
    n,K=len(X),len(C); W=w.sum(); lo,hi=W/K*(1-DELTA),W/K*(1+DELTA); lo_i,hi_i=math.ceil(lo-1e-9),math.floor(hi+1e-9)
    Dm=np.sqrt(((X[:,None]-C[None])**2).sum(2))
    if home is not None: Dm=Dm+lam*(np.arange(K)[None,:]!=home[:,None])
    coef=np.where(split,1.0,w); ub=np.where(split,w,1.0); N=n*K; S=np.where(split)[0]; ns=len(S)
    # variables: x (N) then u (ns*K binary: district k used for split BU s)
    cost=np.r_[(Dm*coef[:,None]).ravel(),np.zeros(ns*K)]
    rows=np.repeat(np.arange(n),K); cols=np.arange(N); kk=np.tile(np.arange(K),n)
    Aeq=sp.hstack([sp.csr_matrix((np.ones(N),(rows,cols)),shape=(n,N)),sp.csr_matrix((n,ns*K))]); beq=np.where(split,w,1.0)
    Aw=sp.hstack([sp.csr_matrix((coef[rows],(kk,cols)),shape=(K,N)),sp.csr_matrix((K,ns*K))])
    # link z_sk <= w_s u_sk ; sum_k u_sk <= m_s
    r1=[];c1=[];v1=[]; r2=[];c2=[];v2=[]
    for i,b in enumerate(S):
        for k in range(K):
            row=i*K+k; r1+= [row,row]; c1+=[b*K+k,N+i*K+k]; v1+=[1.0,-w[b]]
            r2.append(i); c2.append(N+i*K+k); v2.append(1.0)
    Al=sp.csr_matrix((v1,(r1,c1)),shape=(ns*K,N+ns*K)); Am=sp.csr_matrix((v2,(r2,c2)),shape=(ns,N+ns*K))
    m=np.array([math.ceil(w[b]/hi_i) for b in S])+extra
    t0=time.perf_counter()
    r=milp(cost,constraints=[LinearConstraint(Aeq,beq,beq),LinearConstraint(Aw,lo_i,hi_i),LinearConstraint(Al,-np.inf,0),LinearConstraint(Am,0,m)],
           integrality=np.ones(N+ns*K),bounds=Bounds(0,np.r_[np.repeat(ub,K),np.ones(ns*K)]),options=dict(time_limit=time_limit,mip_rel_gap=1e-3))
    sec=time.perf_counter()-t0
    return (np.rint(r.x[:N].reshape(n,K)) if r.x is not None else None),r.status,getattr(r,'mip_gap',np.nan),sec,m
def solve(X,w,C,home,lam,split):
    tot=0
    for extra in range(4):
        Z,st,gap,sec,m=band_min(
            X,w,C,home,lam,split,extra,time_limit=10)
        tot+=sec

        # Retry at the same sharing bound after a solver limit.
        if st==1:
            Z,st,gap,sec,m=band_min(
                X,w,C,home,lam,split,extra,time_limit=60)
            tot+=sec

        if Z is not None and st==0:
            return Z,st,gap,tot,extra,m

        # Increase the sharing bound only if proven infeasible.
        if st!=2:
            return Z,st,gap,tot,extra,m

    return Z,st,gap,tot,extra,m
def run(depot,path):
    d=load(path,depot); rng=np.random.default_rng(seed=42); out=[]; asg=[]
    for t in range(1,12):
        tr=d[d.m==t]; te=d[d.m==t+1]
        ids=sorted(set(tr.bu)|set(te.bu)); bpos={b:i for i,b in enumerate(ids)}; X=bu_xy(ids)
        wtr=np.zeros(len(ids)); c=tr.groupby('bu').n.sum(); wtr[[bpos[b] for b in c.index]]=c.values/tr.date.nunique()
        K=max(2,int(round(tr.n.sum()/tr.date.nunique()/TARGET)))
        mm=wtr>0; labF,CF=E.cap_kmeans(X[mm],wtr[mm],K,rng=rng)
        labFix=np.argmin(((X[:,None]-CF[None])**2).sum(2),1); labFix[np.where(mm)[0]]=labF
        Cw=CF.copy()
        for day,g in te.groupby('date'):
            wd=np.zeros(len(ids)); wd[[bpos[b] for b in g.bu]]=g.n.values; act=wd>0; mu=wd.sum()/K
            ia=np.where(act)[0]; wa=wd[ia]; hot=wa>mu*(1+DELTA)
            l,Cw=E.cap_kmeans(X[act],wd[act],K,C0=Cw,rng=rng)
            E.cap_kmeans(X[act],wd[act],K,rng=rng)
            if not hot.any(): continue
            res={f'PEN-SI{lam}':solve(X[ia],wa,CF,labFix[ia],lam,hot) for lam in LAMS}
            res['DWS-HSI']=solve(X[ia],wa,Cw,None,0,hot)
            for name,(Z,st,gap,sec,extra,m) in res.items():
                if Z is None or st!=0:
                    raise RuntimeError(
                        f"Unresolved solve: {depot}, {day}, "
                        f"{name}, status={st}, extra={extra}")
                Y=Z/np.where(hot,wa,1.0)[:,None]

                # Compute district loads using integer parcel counts.
                Q=np.rint(Z).astype(np.int64)*np.where(
                    hot,1,wa).astype(np.int64)[:,None]
                L=Q.sum(axis=0)
                ns=[(Z[j]>0).sum() for j in np.where(hot)[0]]
                out.append(dict(depot=depot,date=str(day),design=name,status=st,gap=gap,sec=sec,extra_districts=extra,m_min=list(m-extra),
                    districts_per_split=ns,conserved=bool(np.array_equal(Q.sum(axis=1),wa.astype(np.int64))),viol=int(((L<math.ceil(mu*(1-DELTA)-1e-9))|(L>math.floor(mu*(1+DELTA)+1e-9))).sum())))
                jj,kk=np.nonzero(Z)
                asg.append(pd.DataFrame(dict(depot=depot,date=str(day),design=name,bu=[ids[ia[j]] for j in jj],k=kk,f=Y[jj,kk],n=Q[jj,kk])))
        print(depot,t,flush=True)
    pd.DataFrame(out).to_csv(f'sym6_{depot}.csv',index=False); pd.concat(asg,ignore_index=True).to_csv(f'assign_sym6_{depot}.csv.gz',index=False)
if __name__=='__main__': run(sys.argv[1],sys.argv[2])
