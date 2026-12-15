# Theory notes (stage 2)

Status: **short arguments, not formal proofs.** Each item notes how it is supported. Check before citing.

## Setup

Graph with `n` nodes, `E` edges, incidence matrix `B` (n x E). Edge conductances `c ∈ R^E_{≥0}` (these absorb the diffusion tensor and the barrier factor: `c_e = b_e · g(D at midpoint)`). Laplacian `L_c = B diag(c) Bᵀ`.

For ligand `j = 1..J`, steady state:

    (L_c + κ_j I) w_j = γ_j s_j

Observed: sources `s_j` and readouts `w_j` (proportional to the ligand concentration). Unknown: `c` (shared), `κ_j`, `γ_j`.

## Linearity

Because `L_c w = B diag(Bᵀ w) c`, the equations are linear in `θ = (c, κ, γ)`:

    B diag(Bᵀ w_j) c + κ_j w_j − γ_j s_j = 0 ,   j = 1..J

Stack into `M(w, s) θ = 0`. Identifiability from exact data is the statement `dim ker M = 1` (see gauge below). Code: `build_M`, `null_dim` in `experiments/stage2_identifiability/stage2_identifiability.py`.

## 1. Scale gauge (argument)

If `θ` solves `Mθ = 0` then so does `αθ` for any `α > 0`. So absolute rates are not identifiable, but ratios are: decay length `sqrt(D/κ_j)`, anisotropy direction and anisotropy ratio. Fixing `γ_1 = 1` removes the gauge (used in the recovery code). **Support:** direct from linearity; numerics show null-space dimension exactly 1 once enough ligands are used.

## 2. Barrier / low-diffusivity ambiguity (argument)

Data depend on `c_e = b_e · g(D)`, so barriers and locally small diffusivity are indistinguishable from the data alone. Separation needs structure, e.g. smooth `D` (low-dimensional basis) and sparse barrier support from histology. **Support:** direct from the model; consistent with the weak barrier AUROC (0.6-0.8) in the structured fits.

## 3. Counting bound (argument)

`M` has `nJ` rows and `E + 2J` columns, and a one-dimensional null space is needed, so `nJ ≥ E + 2J − 1`. For a graph with a cycle, `E ≥ n`, so `J = 1` fails. On the 20x20 8-neighbour lattice (`n = 400`, `E = 1482`) this gives `J ≥ 3.72`, i.e. `J ≥ 4`.

**Not shown:** that `J = 4` (or any particular `J`) is *sufficient* for every graph and field. The numerics show `dim ker M = 1` from `J = 4` on one lattice and two seeds only. A general sufficiency statement would need conditions on the sources `s_j` (e.g. rank / genericity), which is open.

## 4. Why the interior-data setting differs from the anisotropic Calderón problem

Classical anisotropic Calderón non-uniqueness (conductivity determined only up to boundary-fixing diffeomorphism) concerns **boundary** measurements. TIDE observes interior quantities, which is closer to the hybrid inverse problems of Bal & Uhlmann (reconstruction from several interior solutions). But TIDE does **not** observe the concentration field `u_j` directly: it observes source mRNA and an indirect receiver response. So neither classical result transfers; identifiability under TIDE's actual observation model is open (Stage 3).

## Open questions

- Sufficiency conditions on `s_j` and on the graph for `dim ker M = 1`.
- Stability: condition number growth vs. grid size (the noise-free `sigma_2/sigma_max` was 1e-6 to 1e-4 at `n = 400`).
- Identifiability with partial (receptor-positive-only) and pooled readouts, and nonlinear / count readouts.
- Whether a diffeomorphism-type gauge appears when the mesh itself is unknown or when positions are noisy.
