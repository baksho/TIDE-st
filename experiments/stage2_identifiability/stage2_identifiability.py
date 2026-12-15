"""
TIDE stage 2: identifiability of edge conductances + per-ligand decay from
interior steady-state observations on a 2D lattice.

Discrete model (graph / finite-volume form of  -div(D grad u_j) + kappa_j u_j = gamma_j s_j,
no-flux boundary):
    (L_c + kappa_j I) w_j = gamma_j s_j ,   j = 1..J
    L_c = B diag(c) B^T   (weighted graph Laplacian, c_e >= 0 edge conductances)
Observed: sources s_j (ligand mRNA) and w_j (= beta_j * u_j, receiver readout up to scale).
Unknown: c (shared across ligands), kappa_j, gamma_j.

The system is LINEAR in theta = (c, kappa, gamma):
    B diag(B^T w_j) c + kappa_j w_j - gamma_j s_j = 0
so identifiability (up to the global scale gauge) <=> null space of M has dimension 1.
"""
import argparse
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import lsq_linear


# ---------------------------------------------------------------- lattice
def build_lattice(N):
    """8-neighbour lattice on [0,1]^2. Returns coords, incidence B (n x E), edge info."""
    idx = lambda i, j: i * N + j
    h = 1.0 / (N - 1)
    xs = np.array([[j * h for j in range(N)] for i in range(N)]).ravel()
    ys = np.array([[i * h for j in range(N)] for i in range(N)]).ravel()
    edges, etype = [], []
    for i in range(N):
        for j in range(N):
            if j + 1 < N:
                edges.append((idx(i, j), idx(i, j + 1))); etype.append(0)  # horizontal, d=(1,0)
            if i + 1 < N:
                edges.append((idx(i, j), idx(i + 1, j))); etype.append(1)  # vertical, d=(0,1)
            if i + 1 < N and j + 1 < N:
                edges.append((idx(i, j), idx(i + 1, j + 1))); etype.append(2)  # diag d=(1,1)
                edges.append((idx(i, j + 1), idx(i + 1, j))); etype.append(3)  # diag d=(1,-1)
    edges = np.array(edges); etype = np.array(etype)
    n, E = N * N, len(edges)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([np.arange(E), np.arange(E)])
    vals = np.concatenate([np.ones(E), -np.ones(E)])
    B = sp.csr_matrix((vals, (rows, cols)), shape=(n, E))
    mid = 0.5 * (np.c_[xs[edges[:, 0]], ys[edges[:, 0]]] + np.c_[xs[edges[:, 1]], ys[edges[:, 1]]])
    return dict(N=N, h=h, xs=xs, ys=ys, edges=edges, etype=etype, B=B, mid=mid, n=n, E=E)


def tensor_field(x, y):
    """Ground-truth SPD diffusion tensor: rotating principal axis, anisotropy ratio in [1,4]."""
    theta = np.pi / 4 * np.sin(2 * np.pi * x) + np.pi / 6 * np.cos(np.pi * y)
    lam2 = 0.5 * np.ones_like(x)
    lam1 = lam2 * (1.0 + 3.0 * (0.5 + 0.5 * np.sin(np.pi * x) * np.sin(np.pi * y)))
    c, s = np.cos(theta), np.sin(theta)
    D11 = lam1 * c**2 + lam2 * s**2
    D22 = lam1 * s**2 + lam2 * c**2
    D12 = (lam1 - lam2) * c * s
    return D11, D12, D22, theta, lam1 / lam2


def barrier_curve(x):
    return 0.5 + 0.15 * np.sin(2 * np.pi * x)


def true_conductances(L, barrier_b=0.02):
    """Positive 9-point stencil: sum_dir c_dir d d^T = D (grid units), scaled by 1/h^2."""
    mx, my = L["mid"][:, 0], L["mid"][:, 1]
    D11, D12, D22, _, _ = tensor_field(mx, my)
    t = L["etype"]
    c = np.where(t == 0, D11 - np.abs(D12),
        np.where(t == 1, D22 - np.abs(D12),
        np.where(t == 2, np.maximum(D12, 0.0), np.maximum(-D12, 0.0))))
    # diagonal edges with exactly zero conductance are not edges physically; keep a tiny floor
    c = np.maximum(c, 1e-3)
    assert np.all(c > 0)
    c = c / L["h"] ** 2
    # barrier: edges whose segment crosses the curve, for x in [0.2, 0.8] (wall with gaps)
    e = L["edges"]
    x1, y1, x2, y2 = L["xs"][e[:, 0]], L["ys"][e[:, 0]], L["xs"][e[:, 1]], L["ys"][e[:, 1]]
    f1, f2 = y1 - barrier_curve(x1), y2 - barrier_curve(x2)
    crosses = (np.sign(f1) != np.sign(f2)) & (mx > 0.2) & (mx < 0.8)
    b = np.where(crosses, barrier_b, 1.0)
    return c * b, crosses


def make_sources(L, J, rng, blobs=3, width=0.05):
    S = np.zeros((L["n"], J))
    for j in range(J):
        for _ in range(blobs):
            cx, cy = rng.uniform(0.1, 0.9, size=2)
            S[:, j] += np.exp(-((L["xs"] - cx) ** 2 + (L["ys"] - cy) ** 2) / (2 * width**2))
    return S


def forward(L, c, kappa, gamma, S):
    Lc = (L["B"] @ sp.diags(c) @ L["B"].T).tocsc()
    W = np.zeros_like(S)
    for j in range(S.shape[1]):
        W[:, j] = spla.spsolve(Lc + kappa[j] * sp.identity(L["n"], format="csc"), gamma[j] * S[:, j])
    return W


def build_M(L, W, S):
    """Rows: J blocks of n equations. Columns: [c (E) | kappa (J) | gamma (J)]."""
    n, E, J = L["n"], L["E"], W.shape[1]
    B = L["B"]
    blocks = []
    for j in range(J):
        gw = B.T @ W[:, j]                              # (E,)
        Mc = B @ sp.diags(gw)                           # n x E
        Mk = sp.csr_matrix((W[:, j], (np.arange(n), np.full(n, j))), shape=(n, J))
        Mg = sp.csr_matrix((-S[:, j], (np.arange(n), np.full(n, j))), shape=(n, J))
        blocks.append(sp.hstack([Mc, Mk, Mg]))
    return sp.vstack(blocks).tocsr()


def null_dim(M, rel_tol=1e-9):
    A = M.toarray()
    A = A / np.maximum(np.linalg.norm(A, axis=0), 1e-300)  # column scaling (does not change null space)
    s = np.linalg.svd(A, compute_uv=False)
    k = A.shape[1]
    s_full = np.concatenate([s, np.zeros(max(0, k - len(s)))])
    nd = int(np.sum(s_full < rel_tol * s_full[0]))
    # second-smallest singular value / largest = conditioning of the gauge-fixed problem
    s_sorted = np.sort(s_full)
    return nd, s_sorted[1] / s_full[0], s_sorted[0] / s_full[0]


def recover(M, J, E):
    """Gauge-fix gamma_1 = 1, bounded least squares with theta >= 0."""
    A = M.toarray()
    g1 = E + J  # column of gamma_1
    rhs = -A[:, g1]
    A2 = np.delete(A, g1, axis=1)
    scale = np.maximum(np.linalg.norm(A2, axis=0), 1e-300)
    res = lsq_linear(A2 / scale, rhs, bounds=(0, np.inf), method="trf", tol=1e-12, max_iter=5000)
    th = res.x / scale
    th = np.insert(th, g1, 1.0)
    return th[:E], th[E:E + J], th[E + J:]


def auroc(score, label):
    from scipy.stats import rankdata
    r = rankdata(score)
    npos, nneg = label.sum(), (~label).sum()
    return (r[label].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def orientation_error(L, c_hat, crosses):
    """Principal-axis angle error (deg) at cell centres, away from barriers, where anisotropy >= 1.5."""
    N, h = L["N"], L["h"]
    e = L["edges"]; t = L["etype"]
    key = {(a, b): k for k, (a, b) in enumerate(map(tuple, e))}
    idx = lambda i, j: i * N + j
    errs = []
    for i in range(N - 1):
        for j in range(N - 1):
            eh = [key[(idx(i, j), idx(i, j + 1))], key[(idx(i + 1, j), idx(i + 1, j + 1))]]
            ev = [key[(idx(i, j), idx(i + 1, j))], key[(idx(i, j + 1), idx(i + 1, j + 1))]]
            ep = key[(idx(i, j), idx(i + 1, j + 1))]
            em = key[(idx(i, j + 1), idx(i + 1, j))]
            cell = eh + ev + [ep, em]
            if crosses[cell].any():
                continue
            cx, cy = (j + 0.5) * h, (i + 0.5) * h
            _, _, _, th_true, ratio = tensor_field(np.array([cx]), np.array([cy]))
            if ratio[0] < 1.5:
                continue
            ch, cv = c_hat[eh].mean(), c_hat[ev].mean()
            cp, cm = c_hat[ep], c_hat[em]
            Dh = np.array([[ch + cp + cm, cp - cm], [cp - cm, cv + cp + cm]])
            vals, vecs = np.linalg.eigh(Dh)
            v = vecs[:, -1]
            th_hat = np.arctan2(v[1], v[0])
            d = (th_hat - th_true[0]) % np.pi
            errs.append(np.degrees(min(d, np.pi - d)))
    return np.median(errs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--skipA", action="store_true")
    args = ap.parse_args()
    L = build_lattice(args.N)
    c_true, crosses = true_conductances(L)
    print(f"lattice {args.N}x{args.N}: n={L['n']} nodes, E={L['E']} edges, barrier edges={crosses.sum()}")

    # ---- Experiment A: null-space dimension vs number of ligands (noise-free)
    print("\n[A] noise-free identifiability: dim null(M) (1 = identifiable up to scale gauge)")
    print(f"{'J':>3} {'rows':>6} {'cols':>6} {'null_dim':>9} {'sigma_2/sigma_max':>18} {'resid(true)':>12}")
    for J in ([] if args.skipA else [1, 2, 3, 4, 5, 6, 8]):
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            kappa = np.exp(rng.uniform(np.log(5), np.log(200), size=J))
            gamma = np.ones(J)
            S = make_sources(L, J, rng)
            W = forward(L, c_true, kappa, gamma, S)
            M = build_M(L, W, S)
            theta = np.concatenate([c_true, kappa, gamma])
            resid = np.linalg.norm(M @ theta) / np.linalg.norm(np.abs(M) @ np.abs(theta))
            nd, cond2, s1 = null_dim(M)
            if seed == 0 or True:
                print(f"{J:>3} {M.shape[0]:>6} {M.shape[1]:>6} {nd:>9} {cond2:>18.2e} {resid:>12.1e}  (seed {seed})")

    # ---- Experiment B: recovery under multiplicative observation noise
    print("\n[B] recovery with noise on w (gauge fixed gamma_1=1, theta>=0)")
    print(f"{'J':>3} {'noise':>6} {'c relL2':>8} {'kappa med rel':>14} {'barrier AUROC':>14} {'angle err deg':>14}")
    for J in [4, 8]:
        for noise in [0.0, 0.001, 0.01, 0.05]:
            out = []
            for seed in range(args.seeds):
                rng = np.random.default_rng(100 + seed)
                kappa = np.exp(rng.uniform(np.log(5), np.log(200), size=J))
                gamma = np.ones(J)
                S = make_sources(L, J, rng)
                W = forward(L, c_true, kappa, gamma, S)
                Wn = W * (1 + noise * rng.standard_normal(W.shape))
                M = build_M(L, Wn, S)
                c_hat, k_hat, g_hat = recover(M, J, L["E"])
                relc = np.linalg.norm(c_hat - c_true) / np.linalg.norm(c_true)
                relk = np.median(np.abs(k_hat - kappa) / kappa)
                # barrier detection on axis-aligned edges only (diagonal edges can have
                # near-zero conductance from the stencil itself when D12 ~ 0)
                aucs = [auroc(-c_hat[L["etype"] == t], crosses[L["etype"] == t]) for t in (0, 1)]
                ang = orientation_error(L, c_hat, crosses)
                out.append((relc, relk, np.mean(aucs), ang))
            o = np.mean(out, axis=0)
            print(f"{J:>3} {noise:>6.3f} {o[0]:>8.3f} {o[1]:>14.3f} {o[2]:>14.3f} {o[3]:>14.1f}")


if __name__ == "__main__":
    main()
