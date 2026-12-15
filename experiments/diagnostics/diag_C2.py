import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stage2_identifiability"))
import numpy as np, sys
from scipy.optimize import least_squares
from scipy.special import expit
from stage2_identifiability import *
from stage2_structured import Model, tensor_angle_error

L=build_lattice(20); c_true,crosses=true_conductances(L)
K=4; J=int(sys.argv[1]); noise=float(sys.argv[2]); lam=float(sys.argv[3]); starts=int(sys.argv[4])
res=[]
for seed in (0,1):
    rng=np.random.default_rng(1000+seed)
    kappa=np.exp(rng.uniform(np.log(5),np.log(200),size=J)); S=make_sources(L,J,rng)
    W=forward(L,c_true,kappa,np.ones(J),S); Wobs=W*(1+noise*rng.standard_normal(W.shape))
    tb=np.where(crosses)[0]; dec=rng.choice(np.where(~crosses)[0],size=len(tb),replace=False)
    cand=np.concatenate([tb,dec]); lab=np.r_[np.ones(len(tb),bool),np.zeros(len(dec),bool)]
    m=Model(L,K,cand,J); ws=np.abs(Wobs).max(0); nb=m.nb; o=3*nb
    def resid(p):
        r=((m.predict(p,S)-Wobs)/(np.abs(Wobs)+0.01*ws)).ravel()
        return np.r_[r, np.sqrt(lam)*(1-expit(p[o:o+len(cand)]))]  # sparsity prior: barrier only if needed
    best=None
    for st in range(starts):
        r2=np.random.default_rng(seed*100+st); p0=np.zeros(m.P)
        p0[:nb]=0.3*r2.standard_normal(nb); p0[nb]=np.log(1.5); p0[2*nb]=np.log(.75)
        p0[o:o+len(cand)]=2.0   # start mostly open (b~0.88)
        p0[o+len(cand):o+len(cand)+J]=np.log(20)
        s=least_squares(resid,p0,method='trf',x_scale='jac',max_nfev=600)
        if best is None or s.cost<best.cost: best=s
    ch,Dh,bh=m.conductances(best.x)
    k=np.exp(best.x[o+len(cand):o+len(cand)+J])
    res.append((tensor_angle_error(L,Dh,crosses),auroc(-bh[cand],lab),np.median(np.abs(k-kappa)/kappa)))
r=np.array(res)
print(f"J={J} noise={noise} lam={lam} starts={starts}: angle {np.round(r[:,0],1).tolist()} deg, "
      f"barrier AUROC {np.round(r[:,1],3).tolist()}, kappa rel err {np.round(r[:,2],3).tolist()}",flush=True)
