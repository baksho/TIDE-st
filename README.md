# TIDE: Tissue-Informed Diffusion-operator Estimation

> Learning anisotropic transport fields, barriers and signalling decay lengths of tissue from spatial-omics snapshots.

![status](https://img.shields.io/badge/status-work%20in%20progress-orange)
![stage](https://img.shields.io/badge/stage-2%20of%204%20(theory%20%2B%20synthetic%20checks)-blue)
![license](https://img.shields.io/badge/license-MIT-green)
![python](https://img.shields.io/badge/python-3.13%20tested-blue)

**Work in progress.** This is a research project at an early stage. So far there is a literature/novelty check, a formalisation of the inverse problem, and a synthetic identifiability study. There is **no TIDE neural model yet and no real-data result yet**. The checklist below says exactly what is done and what is not.

---

## 1. The idea

Spatial transcriptomics measures gene expression at known positions in a tissue slice. Standard spatial GNNs pass information between nearby spots with one rule everywhere ("average your neighbours", isotropic kNN or radius aggregation). Real tissue is not like that. Signals spread faster along some directions (e.g. along fibres or vessels), are blocked by structures (vessel walls, membranes), and fade at different rates in different places.

TIDE replaces generic neighbour averaging with the solution operator of a **learned, spatially varying, anisotropic reaction-diffusion PDE** over the tissue. Three fields are learned:

| Field | Meaning | Interpretable readout |
|---|---|---|
| `D(x)` | symmetric positive-definite diffusion tensor over tissue coordinates | principal anisotropy axis = candidate signalling/transport direction; anisotropy ratio |
| `b(e)` | barrier conductance on graph edges, conditioned on histology | `{e : b(e) ≈ 0}` = candidate transport barriers |
| `κ(x)` | decay / reaction field (non-negative) | signalling decay length `ℓ(x) ≈ sqrt(D̄(x) / κ(x))` |

**The learned fields are the scientific output, not a means to better clustering.** Downstream tasks (domain identification, spatially variable genes, ligand-target prediction) are used to *validate* the fields.

### Continuous model

On a tissue domain Ω, a ligand concentration `u_j(x, t)` obeys

```
∂u_j/∂t = ∇·( b(x) D(x) ∇u_j ) − κ_j(x) u_j + γ_j s_j(x)        (no-flux boundary at barriers)
```

where `s_j` is the measured source (ligand expression). `D` and `b` describe the **medium** and are shared by all ligands. The decay `κ_j` and the source scale `γ_j` are per ligand.

### Discretisation (what the code uses)

A proximity graph is only a *numerical mesh* for the PDE; it does not define the diffusion law. With a weighted graph Laplacian `L_c = B diag(c) Bᵀ` (`B` = node-edge incidence, `c_e ≥ 0` edge conductances built from `D` at the edge midpoint and `b_e`), the steady state satisfies

```
(L_c + κ_j I) w_j = γ_j s_j ,   j = 1..J
```

`w_j` is a receiver readout proportional to the ligand concentration. For the planned full model, propagation is `X(T) = exp(−T (L_θ + diag κ_θ)) X_0` with learnable diffusion time `T`.

### Key identifiability observation (the reason for the multi-ligand design)

The steady-state system is **linear** in the unknowns `(c, κ_1..κ_J, γ_1..γ_J)`, because `L_c w = B diag(Bᵀw) c`. Hence identifiability is a rank question. Main consequences (stated as short arguments, see [`docs/theory_notes.md`](docs/theory_notes.md); *not yet written up as formal proofs*):

1. **Scale gauge.** Multiplying `c, κ, γ` by one constant leaves the data unchanged. Decay lengths, anisotropy direction and anisotropy ratio are gauge-invariant.
2. **Barrier / low-diffusivity ambiguity.** Data depend only on the product `b·D` per edge. Separating barriers from slow diffusion needs structure (smooth `D`, sparse histology-supported `b`).
3. **One ligand is never enough.** The counting bound `n·J ≥ |E| + 2J − 1` fails for `J = 1` on any graph with a cycle. Using many ligands as probes of one shared medium is therefore necessary.

---

## 2. Architecture

```mermaid
flowchart LR
    subgraph IN[Inputs]
        X[Spot / cell coordinates]
        H[Histology image]
        G[Expression matrix<br/>ligands, receivers]
    end

    subgraph EST[Learned field estimators]
        Q["MLP on position<br/>D(x) = Q Λ Qᵀ<br/>(rotation + positive eigenvalues)"]
        K["κ(x) ≥ 0<br/>decay field"]
        B["CNN on histology<br/>b(e) ∈ [0,1]<br/>barrier conductances"]
    end

    MESH[Proximity graph<br/>numerical mesh only]
    ASM["Operator assembly<br/>finite-volume anisotropic<br/>graph Laplacian L_θ + diag κ_θ"]
    PROP["Propagation<br/>exp(−T(L_θ + diag κ_θ)) X₀<br/>Chebyshev / Krylov, learnable T"]

    subgraph OUT[Outputs]
        HEAD[Task head<br/>domains, SVGs, imputation,<br/>ligand to receiver response]
        PHYS[["Interpretable physics fields<br/>(main scientific output)<br/>axes · barriers · decay lengths"]]
    end

    X --> Q
    X --> K
    H --> B
    X --> MESH
    Q --> ASM
    K --> ASM
    B --> ASM
    MESH --> ASM
    ASM --> PROP
    G --> PROP
    PROP --> HEAD
    Q -.-> PHYS
    B -.-> PHYS
    K -.-> PHYS

    style PHYS fill:#fef3c7,stroke:#d97706,stroke-width:2px
```

Planned design points:

- **Shared medium, per-ligand decay.** One `D`, `b` for all ligands; per-ligand `κ_j`. One snapshot then acts as many experiments on one medium (this is what makes the inverse problem well-posed in the synthetic study).
- **Diffuse ligands, not abstract embeddings.** Diffuse ligand expression and predict the downstream response in receptor-expressing cells, so the physical claim is falsifiable.
- **Rotation-equivariant tensor parameterisation** so `D` rotates with the tissue.
- **Uncertainty over the fields** (ensembles or Bayesian) so unidentifiable directions show up as uncertain rather than confidently wrong.

---

## 3. Status and checklist

Research workflow: (1) literature / novelty → (2) theory → (3) small experiments → (4) aggressive tests on realistic data. If a stage fails we backtrack.

### Stage 1: novelty check
- [x] Compare two candidate directions; select TIDE
- [x] Literature search: GRAND, BLEND, neural sheaf diffusion, COMMOT, SCILD, stMLnet, SpaFlow, SpaGRD, PearlST (see [`docs/related_work.md`](docs/related_work.md))
- [x] Position against reaction-diffusion cell-cell communication methods (they use global, isotropic, fixed parameters and no barriers)
- [ ] Deeper search of 2025-26 physics-informed spatial-omics work before any novelty claim

### Stage 2: theory and synthetic identifiability
- [x] Formalise the inverse problem (shared medium, per-ligand decay, scale gauge)
- [x] Numerical rank test: exact data are identifiable up to scale gauge from J = 4 ligands on a 20x20 lattice; J = 1, 2, 3 are not
- [x] Show naive per-edge inversion is unstable under noise
- [x] Structured model (smooth tensor basis + barrier candidates) fitted by output error; tested at 0 / 5 / 20 % noise
- [x] Smoke tests
- [ ] Formal write-up and proofs (gauge, barrier ambiguity, counting bound, sufficiency of J ligands)
- [ ] Identifiability under realistic observation models (see Stage 3)
- [ ] Larger grids, more seeds, more ground-truth fields

### Stage 3: stress tests (next, go/no-go)
- [ ] Partial readouts (receptor-positive cells only)
- [ ] Readouts pooled across several ligands
- [ ] Poisson / count noise
- [ ] Barriers as coherent curves or regions from histology segmentation
- [ ] Better optimiser (multi-start, fit `D` before barriers, data-driven orientation init)

### Stage 4: full model and real data
- [ ] Implement TIDE (field estimators, operator assembly, propagation) in PyTorch
- [ ] Unsupervised training objective (reconstruction + spatial contrastive)
- [ ] Baselines: isotropic diffusion, SpaFlow, SpaGRD, SCILD, COMMOT, GRAND, BLEND
- [ ] Ablations: remove `D`, `b`, `κ` one at a time
- [ ] Real data (Visium-scale) and validation against independent biology (vasculature, ligand-receptor co-localisation, held-out ligand-target prediction)
- [ ] Paper draft

---

## 4. Results so far (synthetic only)

All results are on a **synthetic 20x20 lattice** (n = 400 nodes, E = 1482 edges, 8-neighbour) with one ground-truth field (rotating anisotropic tensor, curved barrier with gaps) and **2 seeds per setting**. Treat them as indicative, not final. Raw logs are in [`experiments/stage2_identifiability/results/`](experiments/stage2_identifiability/results/).

**Exact data, null-space dimension of the linear system** (1 = identifiable up to scale gauge):

| Ligands J | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| dim null | 1084 | 686 | 289 | **1** | 1 | 1 | 1 |

**Naive per-edge inversion degrades fast with noise** (J = 8): relative conductance error 28 % at 0.1 % noise, and orientation error about 32° at 5 % noise.

**Structured output-error fit** (smooth tensor + barrier candidates), median principal-axis angle error, mean of 2 seeds:

| J | 0 % noise | 5 % noise | 20 % noise |
|---|---|---|---|
| 1 | 25.0° | 25.0° | 30.7° |
| 4 | 8.2° | 8.4° | 9.2° |
| 8 | 7.2° | 8.8° | 9.7° |

Diagnostics (`experiments/diagnostics/`): started from the truth-projected parameters the fit reaches ~2.3° at 5 % noise with lower cost, so most of the remaining 7-10° error comes from the optimiser, not from the data.

**Open problems found**
- Barrier recovery is weak (AUROC about 0.6-0.8 against decoys). Per-edge barrier values are close to unidentifiable; barriers should be modelled as coherent structures from histology.
- The study assumes a clean readout proportional to ligand concentration at every location for every ligand. Real readouts exist only in receptor-expressing cells, mix ligands, respond nonlinearly and are counts. Whether recovery survives this is the Stage 3 question.

---

## 5. Repository layout

```
tide-st/
├── README.md
├── LICENSE
├── requirements.txt
├── docs/
│   ├── theory_notes.md        # formalisation + short arguments (not yet formal proofs)
│   └── related_work.md        # positioning against prior work
├── experiments/
│   ├── stage2_identifiability/
│   │   ├── stage2_identifiability.py   # exact identifiability + naive inversion
│   │   ├── stage2_structured.py        # structured output-error fit
│   │   └── results/                    # raw logs
│   └── diagnostics/                    # optimiser vs identifiability diagnostics
├── src/tide/                  # package for the full model (placeholder, Stage 4)
└── tests/test_smoke.py
```

## 6. Reproducing the synthetic experiments

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                                   # fast smoke tests

cd experiments/stage2_identifiability
python stage2_identifiability.py --N 20 --seeds 2          # slowest: dense SVD in experiment A
python stage2_identifiability.py --N 20 --seeds 2 --skipA  # noisy naive inversion only
python stage2_structured.py --N 20 --seeds 2 --starts 1 --Js 1,2,4,8 --noises 0,0.05,0.2
```

CPU only; each command takes minutes on a laptop-class machine (the dense SVD in experiment A is the slowest part).

## 7. Limitations (by design)

- Descriptive, not causal: learned fields are hypotheses consistent with a static snapshot; there is no intervention.
- No real time axis: diffusion time `T` is a model length scale, not biological time.
- Diffusion is a proxy for signalling: advection, active transport and long-range ligand bursts are not modelled.
- Barrier quality is bounded by histology / segmentation quality.
- Geometry in the identifiability study is idealised (regular lattice, steady state, scalar readout).

## 8. References

Verified against search results at the time of writing, but **check authors, years and venues against the originals before citing**.

**Learned diffusion / geometry on graphs**
- Chamberlain, Rowbottom, Eynard, Di Giovanni, Dong, Bronstein. *Beltrami Flow and Neural Diffusion on Graphs (BLEND)*. NeurIPS 2021. arXiv:2110.09443
- Chamberlain et al. *GRAND: Graph Neural Diffusion*. ICML 2021. arXiv:2106.10934
- Bodnar, Di Giovanni, Chamberlain, Liò, Bronstein. *Neural Sheaf Diffusion*. NeurIPS 2022. arXiv:2202.04579
- *From Continuous Dynamics to Graph Neural Networks: Neural Diffusion and Beyond* (survey). arXiv:2310.10121
- Perona & Malik. *Scale-space and edge detection using anisotropic diffusion*. IEEE TPAMI, 1990.

**Spatial omics: cell-cell communication and diffusion**
- Cang et al. *Screening cell-cell communication in spatial transcriptomics via collective optimal transport (COMMOT)*. Nature Methods 20, 218-228 (2023). doi:10.1038/s41592-022-01728-4
- *SCILD: Spatial Cellular communication Inference with Ligand Diffusion and transport model*. Communications Biology (2025). doi:10.1038/s42003-025-09413-w
- *stMLnet: modeling spatial intercellular communication and multilayer signaling regulations*. bioRxiv 2022.06.27.497696
- Chen et al. *SpaFlow: dynamics of ligand-receptor interaction in spatial transcriptomics data*. bioRxiv 2026. doi:10.64898/2026.04.17.719264
- Liu et al. *SpaGRD: signaling architectures via graph reaction-diffusion systems*. bioRxiv 2026. doi:10.64898/2026.06.28.735031
- *PearlST: Dissecting Spatiotemporal Structures in Spatial Transcriptomics via Diffusion-Based Adversarial Learning*. Research (2024). doi:10.34133/research.0390
- *Calibrating tissue level PDE models of ligand dynamics using single cell and spatial transcriptomics data*. npj Systems Biology and Applications (2026). doi:10.1038/s41540-026-00657-8 (full text could not be retrieved; only a search snippet was read)

**Inverse problems / identifiability**
- Bal & Uhlmann. *Reconstruction of coefficients in scalar second-order elliptic equations from knowledge of their solutions*. Comm. Pure Appl. Math. (2013). arXiv:1111.5051
- Greenleaf, Lassas, Uhlmann. *On nonuniqueness for Calderón's inverse problem*. arXiv:math/0302258

## 9. License

MIT, see [`LICENSE`](LICENSE).
