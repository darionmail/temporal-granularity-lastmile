"""Integer hotspot splitting (checklist 2.1). Same plans/centres/rng as the paper.
Flagged BUs (Proposition 1: w_bd > mu_d(1+delta)) get integer parcel counts z_bk in {0..w_bd} with sum_k z_bk = w_bd;
all other BUs binary. Cost per allocated parcel = distance (+ lambda if k != home). District loads are integers, so the band
[mu(1-d), mu(1+d)] is equivalent to [ceil(mu(1-d)), floor(mu(1+d))].
Designs: PEN-SI<lambda> (fixed centres, lambda = 0..5 km), DWS-HSI (warm-start centres from the unchanged DWS trajectory, lambda = 0).
Also records: solver status/gap/time, split BUs, districts per split BU, parcel conservation, eligible parcels for continuity."""
import numpy as np, pandas as pd, sys, time, math, scipy.sparse as sp
from scipy.optimize import linear_sum_assignment, milp, LinearConstraint, Bounds, linprog
import engine as E
from sym3_helpers import load, bu_xy, DELTA, TARGET
LAMS=[0,250,500,1000,2000,5000]
def band_int(X,w,C,home,lam,split):
    n,K=len(X),len(C); W=w.sum(); lo,hi=W/K*(1-DELTA),W/K*(1+DELTA)
    Dm=np.sqrt(((X[:,None]-C[None])**2).sum(2))
    if home is not None: Dm=Dm+lam*(np.arange(K)[None,:]!=home[:,None])
    coef=np.where(split,1.0,w)            # load per unit of variable: 1 parcel for z, w_b for binary y
    ub=np.where(split,w,1.0)
    cost=(Dm*coef[:,None]).ravel(); rows=np.repeat(np.arange(n),K); cols=np.arange(n*K); kk=np.tile(np.arange(K),n)
    Aeq=sp.csr_matrix((np.ones(n*K),(rows,cols)),shape=(n,n*K)); beq=np.where(split,w,1.0)
    Aw=sp.csr_matrix((coef[rows],(kk,cols)),shape=(K,n*K))
    lo_i,hi_i=math.ceil(lo-1e-9),math.floor(hi+1e-9)
    t0=time.perf_counter()
    r=milp(cost,constraints=[LinearConstraint(Aeq,beq,beq),LinearConstraint(Aw,lo_i,hi_i)],integrality=np.ones(n*K),
           bounds=Bounds(0,np.repeat(ub,K)),options=dict(time_limit=10,mip_rel_gap=1e-3))
    sec=time.perf_counter()-t0; gap=getattr(r,'mip_gap',np.nan)
    if r.x is not None:
        Z=np.rint(r.x.reshape(n,K)); return Z,r.status,gap,sec,False
    lr=linprog((Dm*w[:,None]).ravel(),A_ub=sp.vstack([sp.csr_matrix((w[rows],(kk,cols)),shape=(K,n*K)),-sp.csr_matrix((w[rows],(kk,cols)),shape=(K,n*K))]),
               b_ub=np.r_[np.full(K,hi),np.full(K,-lo)],A_eq=Aeq,b_eq=np.ones(n),bounds=(0,None),method='highs')
    lab=lr.x.reshape(n,K).argmax(1) if lr.status==0 else Dm.argmin(1)
    Z=np.eye(K)[lab]*np.where(split,w,1.0)[:,None]; return Z,r.status,gap,sec,True
def run(depot,path):
    d=load(path,depot); rng=np.random.default_rng(seed=42); out=[]; asg=[]
    for t in range(1,12):
        tr=d[d.m==t]; te=d[d.m==t+1]
        ids=sorted(set(tr.bu)|set(te.bu)); bpos={b:i for i,b in enumerate(ids)}; X=bu_xy(ids)
        wtr=np.zeros(len(ids)); c=tr.groupby('bu').n.sum(); wtr[[bpos[b] for b in c.index]]=c.values/tr.date.nunique()
        K=max(2,int(round(tr.n.sum()/tr.date.nunique()/TARGET)))
        m=wtr>0; labF,CF=E.cap_kmeans(X[m],wtr[m],K,rng=rng)
        labFix=np.argmin(((X[:,None]-CF[None])**2).sum(2),1); labFix[np.where(m)[0]]=labF
        Cw=CF.copy(); last={}; seen=set()
        for day,g in te.groupby('date'):
            wd=np.zeros(len(ids)); wd[[bpos[b] for b in g.bu]]=g.n.values; act=wd>0; mu=wd.sum()/K
            ia=np.where(act)[0]; wa=wd[ia]; hot=wa>mu*(1+DELTA)
            elig=np.array([b in seen for b in ia]); seen.update(ia.tolist())
            lo_i,hi_i=math.ceil(mu*(1-DELTA)-1e-9),math.floor(mu*(1+DELTA)+1e-9)
            agg_ok=K*lo_i<=wa.sum()<=K*hi_i
            res={}
            for lam in LAMS: res[f'PEN-SI{lam}']=band_int(X[ia],wa,CF,labFix[ia],lam,hot)
            l,Cw=E.cap_kmeans(X[act],wd[act],K,C0=Cw,rng=rng)        # unchanged DWS trajectory
            res['DWS-HSI']=band_int(X[ia],wa,Cw,None,0,hot)
            E.cap_kmeans(X[act],wd[act],K,rng=rng)                    # DCS draw keeps rng sequence identical
            H=np.eye(K)[labFix[ia]]
            for name,(Z,status,gap,sec,fb) in res.items():
                assert np.all(Z>=0) and np.allclose(Z,np.rint(Z))
                rowsum=Z.sum(1); target=np.where(hot,wa,1.0)
                Y=Z/np.where(hot,wa,1.0)[:,None]                      # shares
                L=(Y*wa[:,None]).sum(0)                                  # integer parcel loads
                prev=last.setdefault(name,{}); has=np.array([b in prev for b in ia])
                ov=np.array([np.minimum(Y[j],prev[b]).sum() for j,b in enumerate(ia) if b in prev])
                for j,b in enumerate(ia): prev[b]=Y[j]
                sb=np.where(hot)[0]; ns=[(Z[j]>0).sum() for j in sb]
                out.append(dict(depot=depot,test=t+1,date=str(day),design=name,K=K,V=wa.sum(),cert=bool(hot.any()),status=status,gap=gap,sec=sec,fallback=fb,
                    n_flagged=int(hot.sum()),n_split=int(sum(x>1 for x in ns)),max_districts_per_split=int(max(ns)) if ns else 0,
                    parcels_conserved=bool(np.allclose(rowsum,target)),loads_integer=bool(np.allclose(L,np.rint(L))),
                    lo_i=lo_i,hi_i=hi_i,agg_int_feasible=agg_ok,viol=int(((L<lo_i-1e-9)|(L>hi_i+1e-9)).sum()),
                    inband=((L>=lo_i-1e-9)&(L<=hi_i+1e-9)).mean(),cv=L.std()/L.mean(),
                    elig_parcels=wa[has].sum(),retained=(wa[has]*ov).sum() if has.any() else 0.0,
                    cont=(wa[has]*ov).sum()/wa[has].sum() if has.any() else np.nan,moved=(wa*(1-(Y*H).sum(1))).sum()/wa.sum()))
                jj,kk=np.nonzero(Z)
                asg.append(pd.DataFrame(dict(depot=depot,date=str(day),design=name,bu=[ids[ia[j]] for j in jj],k=kk,f=Y[jj,kk],n=Z[jj,kk]*np.where(hot,1.0,wa)[jj])))
        print(depot,t,flush=True)
    pd.DataFrame(out).to_csv(f'sym5_{depot}.csv',index=False); pd.concat(asg,ignore_index=True).to_csv(f'assign_sym5_{depot}.csv.gz',index=False)
if __name__=='__main__': run(sys.argv[1],sys.argv[2])
