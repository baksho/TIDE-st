# Related work and positioning

Search date: 1 Dec 2026 (web search; full texts were not read except where noted). A negative search result is not proof of absence: re-check before any novelty claim.

## Closest spatial-omics methods (reaction-diffusion / ligand transport)

| Method | What it does | Diffusion / decay parameters | Anisotropy | Barriers / histology in model | Learned? |
|---|---|---|---|---|---|
| COMMOT (Nat. Methods 2023) | collective optimal transport for ligand-receptor communication | distance constraint, not a PDE field | no | no | no |
| stMLnet | distance-dependent ligand diffusion + mass action | global | no | no | partly (downstream targets) |
| SCILD (Commun. Biol. 2025) | ligand diffusion decay + competitive binding | global decay function | no | not read | optimisation-based |
| SpaFlow (bioRxiv 2026) | graph reaction-diffusion: diffusion, binding, production, degradation | constant global values | no (its limitations section says anisotropic transport barriers are not included) | histology only for validation | no, fixed |
| SpaGRD (bioRxiv 2026) | PDEs from Fick's law and mass action on a graph | `alpha`, `beta` fixed by grid search | no | none (cell morphology effect noted as not captured) | no, fixed |
| PearlST (Research 2024) | PDE-based diffusion inside an adversarial graph autoencoder to sharpen domain boundaries | feature augmentation | effectively isotropic | no | no interpretable field |

The SpaFlow / SpaGRD facts come from page-level reads of their bioRxiv pages by a summarising tool, not from full-text review. Verify against the papers.

## Closest ML methods (learned diffusion on graphs)

- **GRAND**: GNN as discretised diffusion PDE; diffusivity is feature-similarity attention, not a physical tensor over coordinates; no barriers or decay-length field; not applied to omics.
- **BLEND (Beltrami flow)**: adds positional coordinates to the diffusion, but diffusivity is still attention over joint position-feature space.
- **Neural sheaf diffusion**: learns edge restriction/transport maps from incident node features; geometry is feature-derived, not a physical medium.
- Reaction-diffusion / advection-diffusion GNN variants (e.g. Allen-Cahn message passing): generic-graph remedies for over-smoothing, not tissue-field inference.

## Gap TIDE targets

Spatially varying, anisotropic, histology-conditioned diffusion fields with barriers and per-location decay, learned from spatial-omics data and validated against independent biology. Existing ligand-diffusion methods assume one global isotropic constant; ML diffusion models learn attention, not physical fields.

## Main risks to novelty

- Reads as incremental ("make the constants learnable fields") unless backed by (a) an identifiability result and (b) validation that beats global-parameter models on held-out ligand-target prediction.
- Other groups may be working on the same gap (the SpaFlow / SpaGRD limitation sections name it).
- Not yet searched in depth: 2025-26 physics-informed spatial-omics methods, neural PDE/operator learning for coefficient inference, tissue-biomechanics / diffusion-MRI-style tensor methods in histology.
