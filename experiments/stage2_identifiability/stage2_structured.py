"""
TIDE stage 2, experiment C: structured OUTPUT-error fit (how TIDE would actually be trained).

Model: D(x) = Q(theta(x)) diag(lam1(x), lam2(x)) Q^T with theta, log lam1, log lam2 each a
linear combination of a 2D cosine basis (generic; ground truth is NOT exactly in its span).
Barriers: one logit per *candidate* edge from a mock "histology" mask = true barrier edges
+ an equal number of decoy edges. Unknown per-ligand kappa_j, gamma_j (gamma_1 = 1 fixes gauge).
Fit: minimise relative residual between observed w_j and forward-model w_j.
Question: does a structured (smooth + sparse candidate) model make the problem stable
under realistic noise, and how many ligands J does it need?
"""
import argparse
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import least_squares
from scipy.special import expit
from stage2_identifiability import (build_lattice, tensor_field, true_conductances,
                                    make_sources, forward, auroc)


def cos_basis(x, y, K):
    return np.stack([np.cos(k * np.pi * x) * np.cos(l * np.pi * y)
                     for k in range(K) for l in range(K)], axis=1)


def stencil(D11, D12, D22, etype, h):
    c = np.where(etype == 0, D11 - np.abs(D12),
        np.where(etype == 1, D22 - np.abs(D12),
        np.where(etype == 2, np.maximum(D12, 0.0), np.maximum(-D12, 0.0))))
    return np.maximum(c, 1e-3) / h**2


class Model:
    def __init__(self, L, K, cand_idx, J):
        self.L, self.K, self.cand, self.J = L, K, cand_idx, J
        self.Phi = cos_basis(L["mid"][:, 0], L["mid"][:, 1], K)  # E x K^2
        self.nb = K * K
        self.P = 3 * self.nb + len(cand_idx) + J + (J - 1)

    def split(self, p):
        nb = self.nb
        a_th, a_l1, a_l2 = p[:nb], p[nb:2 * nb], p[2 * nb:3 * nb]
        o = 3 * nb
        blog = p[o:o + len(self.cand)]; o += len(self.cand)
        logk = p[o:o + self.J]; o += self.J
        logg = np.concatenate([[0.0], p[o:o + self.J - 1]])
        return a_th, a_l1, a_l2, blog, logk, logg

    def conductances(self, p):
        a_th, a_l1, a_l2, blog, _, _ = self.split(p)
        th = self.Phi @ a_th
        l1, l2 = np.exp(self.Phi @ a_l1), np.exp(self.Phi @ a_l2)
        c, s = np.cos(th), np.sin(th)
        D11, D22, D12 = l1 * c**2 + l2 * s**2, l1 * s**2 + l2 * c**2, (l1 - l2) * c * s
        cond = stencil(D11, D12, D22, self.L["etype"], self.L["h"])
        b = np.ones(self.L["E"])
        b[self.cand] = expit(blog)
        return cond * b, (D11, D12, D22), b

    def predict(self, p, S):
        c, _, _ = self.conductances(p)
        _, _, _, _, logk, logg = self.split(p)
        return forward(self.L, c, np.exp(logk), np.exp(logg), S)


def tensor_angle_error(L, D_hat, crosses):
    """Median principal-axis angle error (deg) at edge midpoints away from barriers, anisotropy >= 1.5."""
    D11, D12, D22 = D_hat
    _, _, _, th_true, ratio = tensor_field(L["mid"][:, 0], L["mid"][:, 1])
    mask = (~crosses) & (ratio >= 1.5)
    errs = []
    for e in np.where(mask)[0]:
        vals, vecs = np.linalg.eigh(np.array([[D11[e], D12[e]], [D12[e], D22[e]]]))
        v = vecs[:, -1]
        d = (np.arctan2(v[1], v[0]) - th_true[e]) % np.pi
        errs.append(np.degrees(min(d, np.pi - d)))
    return np.median(errs)


def run(L, c_true, crosses, J, noise, seed, K, n_starts):
    rng = np.random.default_rng(1000 + seed)
    kappa = np.exp(rng.uniform(np.log(5), np.log(200), size=J))
    S = make_sources(L, J, rng)
    W = forward(L, c_true, kappa, np.ones(J), S)
    Wobs = W * (1 + noise * rng.standard_normal(W.shape))
    # mock histology candidates: all true barrier edges + equal number of random decoys
    true_b = np.where(crosses)[0]
    decoys = rng.choice(np.where(~crosses)[0], size=len(true_b), replace=False)
    cand = np.concatenate([true_b, decoys])
    is_true = np.concatenate([np.ones(len(true_b), bool), np.zeros(len(decoys), bool)])
    m = Model(L, K, cand, J)
    wscale = np.abs(Wobs).max(axis=0)

    def resid(p):
        Wp = m.predict(p, S)
        # relative error, floored so near-zero regions don't dominate
        return ((Wp - Wobs) / (np.abs(Wobs) + 0.01 * wscale)).ravel()

    best = None
    for st in range(n_starts):
        r2 = np.random.default_rng(seed * 100 + st)
        p0 = np.zeros(m.P)
        nb = m.nb
        p0[:nb] = 0.3 * r2.standard_normal(nb)             # angle coeffs
        p0[nb] = np.log(1.5); p0[2 * nb] = np.log(0.75)     # break isotropy
        p0[3 * nb:3 * nb + len(cand)] = 0.0                 # b = 0.5 on candidates
        p0[3 * nb + len(cand):3 * nb + len(cand) + J] = np.log(20.0)
        sol = least_squares(resid, p0, method="trf", x_scale="jac", max_nfev=600)
        if best is None or sol.cost < best.cost:
            best = sol
    p = best.x
    c_hat, D_hat, b_hat = m.conductances(p)
    _, _, _, _, logk, _ = m.split(p)
    nb_mask = ~crosses
    relc = np.linalg.norm(c_hat[nb_mask] - c_true[nb_mask]) / np.linalg.norm(c_true[nb_mask])
    relk = np.median(np.abs(np.exp(logk) - kappa) / kappa)
    auc = auroc(-b_hat[cand], is_true)
    ang = tensor_angle_error(L, D_hat, crosses)
    return relc, relk, auc, ang, float(best.status > 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=20)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--starts", type=int, default=2)
    ap.add_argument("--Js", type=str, default="1,2,4,8")
    ap.add_argument("--noises", type=str, default="0,0.05,0.2")
    a = ap.parse_args()
    L = build_lattice(a.N)
    c_true, crosses = true_conductances(L)
    print(f"[C] structured output-error fit, N={a.N}, basis {a.K}x{a.K} per field, "
          f"{a.seeds} seeds x {a.starts} starts")
    print(f"{'J':>3} {'noise':>6} {'c relL2(non-barrier)':>21} {'kappa med rel':>14} "
          f"{'barrier AUROC':>14} {'angle err deg':>14}", flush=True)
    for J in map(int, a.Js.split(",")):
        for noise in map(float, a.noises.split(",")):
            out = np.array([run(L, c_true, crosses, J, noise, s, a.K, a.starts) for s in range(a.seeds)])
            o = out.mean(0)
            print(f"{J:>3} {noise:>6.2f} {o[0]:>21.3f} {o[1]:>14.3f} {o[2]:>14.3f} {o[3]:>14.1f}"
                  f"   (per-seed angle: {np.round(out[:,3],1).tolist()}, converged {int(out[:,4].sum())}/{len(out)})", flush=True)


if __name__ == "__main__":
    main()
