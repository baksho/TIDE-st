import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stage2_identifiability"))
import numpy as np
from scipy.optimize import least_squares
from scipy.special import logit
from stage2_identifiability import *
from stage2_structured import Model, cos_basis, tensor_angle_error

L=build_lattice(20); c_true,crosses=true_conductances(L)
J,K,seed=8,4,0
for noise in (0.0,0.05):
    rng=np.random.default_rng(1000+seed)
    kappa=np.exp(rng.uniform(np.log(5),np.log(200),size=J)); S=make_sources(L,J,rng)
    W=forward(L,c_true,kappa,np.ones(J),S); Wobs=W*(1+noise*rng.standard_normal(W.shape))
    tb=np.where(crosses)[0]; dec=rng.choice(np.where(~crosses)[0],size=len(tb),replace=False)
    cand=np.concatenate([tb,dec]); m=Model(L,K,cand,J); ws=np.abs(Wobs).max(0)
    resid=lambda p:((m.predict(p,S)-Wobs)/(np.abs(Wobs)+0.01*ws)).ravel()
    # best-in-class parameters: project truth onto basis
    x,y=L['mid'][:,0],L['mid'][:,1]; _,_,_,th,ratio=tensor_field(x,y)
    P=m.Phi; pr=lambda f: np.linalg.lstsq(P,f,rcond=None)[0]
    lam2=0.5*np.ones_like(x)
    pt=np.concatenate([pr(th),pr(np.log(lam2*ratio)),pr(np.log(lam2)),
                       np.r_[np.full(len(tb),logit(0.02)),np.full(len(dec),7.0)],np.log(kappa),np.zeros(J-1)])
    c0=0.5*np.sum(resid(pt)**2)
    # (a) fit from projected truth (local refinement)  (b) fit from the generic init used in expC
    sa=least_squares(resid,pt,method='trf',x_scale='jac',max_nfev=600)
    r2=np.random.default_rng(seed*100); p0=np.zeros(m.P); nb=m.nb
    p0[:nb]=0.3*r2.standard_normal(nb); p0[nb]=np.log(1.5); p0[2*nb]=np.log(.75); p0[3*nb+len(cand):3*nb+len(cand)+J]=np.log(20)
    sb=least_squares(resid,p0,method='trf',x_scale='jac',max_nfev=600)
    for name,s in (('from truth-proj',sa),('generic init',sb)):
        ch,Dh,bh=m.conductances(s.x)
        print(f"noise={noise} {name:16s} cost={s.cost:10.3f} (truth-proj cost {c0:10.3f}) "
              f"angle={tensor_angle_error(L,Dh,crosses):5.1f} deg  b_true med={np.median(bh[tb]):.3f} b_decoy med={np.median(bh[dec]):.3f}")

# barrier distribution, generic init, noise 0.05 (last loop state)
ch,Dh,bh=m.conductances(sb.x)
from stage2_identifiability import auroc
et=L['etype']
print("true-barrier b quantiles:",np.round(np.quantile(bh[tb],[.1,.25,.5,.75,.9]),3))
print("decoy b quantiles:      ",np.round(np.quantile(bh[dec],[.1,.25,.5,.75,.9]),3))
print("true b by edge type:",{t:np.round(np.median(bh[tb][et[tb]==t]),3) for t in range(4) if (et[tb]==t).any()},
      "counts",{t:int((et[tb]==t).sum()) for t in range(4)})
lab=np.r_[np.ones(len(tb),bool),np.zeros(len(dec),bool)]
print("AUROC:",auroc(-bh[cand],lab))
