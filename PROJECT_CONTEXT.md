# Project context — QM9 Molecular GNN

## 1. Purpose and scope

**Accepted scope:** develop a learning-oriented, scientifically justified molecular property prediction project using QM9, PyTorch and PyTorch Geometric (PyG). The core architectures are GCN and GAT for graph-level regression. The intended outcome is a professional GitHub research portfolio with reproducible experiments, interpretable results and clear documentation.

Proposed central research question: **How do chemically and geometrically informed molecular representations influence GNN performance on molecular property prediction?**

The developer has studied GCN/GAT foundations and has Python, PyTorch and machine learning experience. Essential chemistry preparation is complete; practical QM9 exploration is next. Detailed quantum chemistry is outside the initial scope. ChatGPT is used for theory and scientific discussion; Codex supports implementation, notebooks, testing and documentation. Significant decisions remain collaborative.

**Environment decision:** use the existing `requirements.txt` and separate virtual environments on laptop and desktop. No additional dependency manager or `pyproject.toml` is required at present. Verify actual dependencies and hardware compatibility locally; do not assume both environments have identical versions.

Status terminology: **Fact** = established relationship or verified source; **Decision** = agreed approach; **Hypothesis** = proposed effect to test; **Open** = not yet decided; **Finding** = supported by recorded experiments. No model results exist at this starting point.

## 2. Dataset and representation

QM9 contains approximately 134,000 original small organic molecules with at most nine heavy atoms (C, N, O, F) and explicit hydrogen atoms. The standard processed PyG dataset has about 130,831 graphs. Labels are quantum-chemical calculations, and coordinates are computationally optimized geometries, not experimental measurements.

The following describes the expected standard PyG representation. Verify the installed version, dataset length, preprocessing, target conversion factors and ordering against official documentation/source and real samples before relying on them.

| Field | Shape per graph | Meaning |
|---|---|---|
| `data.x` | `(N, 11)` | Node attributes |
| `data.z` | `(N,)` | Atomic numbers |
| `data.edge_index` | `(2, E)` | Directed source/destination indices |
| `data.edge_attr` | `(E, 4)` | Bond type one-hot encoding |
| `data.pos` | `(N, 3)` | Cartesian coordinates in angstroms |
| `data.y` | `(1, 19)` | Graph-level targets |

N counts all atoms including hydrogen. E counts directed edges: each chemical bond normally contributes two opposing edges, regardless of bond order. Edge attribute row k corresponds to edge index column k. A batch contains multiple independent graphs and a node-to-graph assignment vector `batch`.

### Node features (zero-based indexing)

| Indices | Meaning |
|---|---|
| 0–4 | One-hot H, C, N, O, F |
| 5 | Atomic number |
| 6 | Aromatic atom indicator |
| 7–9 | sp, sp², sp³ indicators |
| 10 | Number of attached hydrogen neighbors |

Examples: `data.x[:, :5]`, `data.x[:, 6]`, `data.x[:, 7:10]`. An all-zero hybridization vector means none of the three encoded categories, not a physical absence of hybridization. Atomic identity and atomic number encode related information. Molecular composition can be obtained by summing the first five columns.

**Verified preprocessing limitation:** both the PyG 2.8.1 download and stock RDKit route have all-zero aromaticity/hybridization node columns and aromatic bond labels. The installed loader uses `sanitize=False`. Explicit sanitization alone passes for 129,012 graphs, but many passing SDF interpretations have unrepresented hydrogens or nonzero net formal charge. Do not equate sanitization success with full input consistency.

**Decision (2026-12-01, user delegated policy selection):** use `qm9_rdkit_curated_v1` for the project's chemically annotated exploration and controlled experiments. Retain only molecules that fully sanitize, are neutral and connected, and have no unrepresented hydrogens or radical electrons. Require exact identity, atom-order, coordinate and connectivity agreement with the source graph. Retain 102,832 molecules; preserve the full 130,831-graph stock cache unchanged. No bond, charge or coordinate repairs. Only aromaticity/hybridization node columns and aligned bond labels are replaced on clones. See `docs/qm9_preprocessing.md`, the preparation script and the CSV/JSON artifacts under `results/`.

**Comparison rule:** all model and feature comparisons use the same retained identifiers and later the same recorded splits. The curated subset excludes 21.4% of stock QM9, with chemically nonrandom selection; it is not the standard benchmark. No targets or prediction errors determine inclusion. Report this restriction, avoid direct claims against published full-QM9 errors, and do not describe the subset as universally chemically correct. Broader structural repairs are deferred. No model results exist.

### Edge features

Single `[1,0,0,0]`, double `[0,1,0,0]`, triple `[0,0,1,0]`, aromatic `[0,0,0,1]`. Check actual processed data and any alternative PyG preprocessing paths. Aromatic edges must not be interpreted as ordinary localized single/double bonds.

### Targets (expected PyG order)

| Index | Symbol / property | Expected unit |
|---:|---|---|
| 0 | μ — dipole moment magnitude | D |
| 1 | α — isotropic polarizability | a₀³ |
| 2 | HOMO energy | eV |
| 3 | LUMO energy | eV |
| 4 | HOMO–LUMO gap | eV |
| 5 | ⟨R²⟩ — electronic spatial extent | a₀² |
| 6 | ZPVE — zero-point vibrational energy | eV |
| 7 | U₀ — internal energy at 0 K | eV |
| 8 | U — internal energy at 298.15 K | eV |
| 9 | H — enthalpy at 298.15 K | eV |
| 10 | G — free energy at 298.15 K | eV |
| 11 | Cv — heat capacity at 298.15 K | cal/(mol K) |
| 12 | U₀ atomization | eV |
| 13 | U atomization | eV |
| 14 | H atomization | eV |
| 15 | G atomization | eV |
| 16–18 | A, B, C — rotational constants | GHz |

The detailed target study is pending. Verify definitions (including atomization-energy sign conventions) and units against the installed dataset. Initial candidates: dipole moment, HOMO, LUMO, gap and possibly heat capacity. **No final target selection yet.** Investigate distributions, correlations, extensive vs. intensive properties and simple physics-based baselines before selection. In particular, rotational constants can be related directly to moments of inertia from atomic masses and geometry; check assumptions and numerical agreement rather than automatically using ML.

## 3. Completed theory: essential facts and connections to code

### Atomic structure and bonding

| Element | Z | Neutral ground-state valence electrons | Typical valence |
|---|---:|---:|---:|
| H | 1 | 1 | 1 |
| C | 6 | 4 | 4 |
| N | 7 | 5 | 3 |
| O | 8 | 6 | 2 |
| F | 9 | 7 | 1 |

An orbital can accommodate at most two electrons; a subshell may contain several orbitals. The octet/duet rules and typical valences are useful heuristics, not universal laws. Graph degree counts neighbors; chemical valence/bond-order sum need not equal degree. Covalent single, double and triple bonds correspond to one, two and three shared electron pairs in the localized picture. Atomic composition alone does not distinguish structural isomers. Connectivity and bond type carry complementary information.

### Electronegativity and polarity

Electronegativity describes the tendency of a bonded atom to attract electrons. Pauling values: H 2.20, C 2.55, N 3.04, O 3.44, F 3.98. Absolute electronegativity difference is a bond-polarity proxy, not a partial charge or bond dipole magnitude. Molecular dipole depends on charge distribution and spatial arrangement: water has a net dipole, while symmetric linear CO₂ has cancellation. QM9 stores dipole magnitude. A simplified point-charge expression is μ⃗ = Σᵢ qᵢ p⃗ᵢ; true electronic density is more complex. Electronegativity is not explicitly provided in standard `data.x` or `data.edge_attr`.

### Atomic and molecular orbitals

s orbitals are spherical; p orbitals are directional. Atomic orbitals can combine to form molecular orbitals extending over multiple atoms. Occupied bonding orbitals generally stabilize bonds; occupied antibonding orbitals weaken them. Sigma overlap is along the internuclear axis; pi overlap is sideways. Ordinary single/double/triple bonds contain 1σ+0π, 1σ+1π, 1σ+2π respectively. Bond order already encodes these counts for ordinary bonds; adding pi counts is not a priority. Orbital wavefunctions are not provided as inputs.

HOMO is the highest occupied molecular orbital; LUMO is the lowest unoccupied molecular orbital. Their energies relate to electron donation/acceptance and electronic behavior, but are not exact ionization energies or electron affinities. Gap = LUMO − HOMO; smaller orbital gaps are often associated with easier excitation but do not equal exact excitation energies. Relevant targets: `data.y[:, 2:5]`.

### Hybridization

Hybridization is a local orbital model explaining preferred bonding directions. sp combines one s and one p orbital (two hybrids, ideal 180°); sp² combines one s and two p (three hybrids, ideal 120°); sp³ combines one s and three p (four hybrids, ideal 109.5°). Remaining unhybridized p orbitals can form pi bonds. Lone pairs and molecular environment change actual bond angles: methane, ammonia and water are commonly described using sp³ at their central atoms but have different shapes. `data.x[:, 7:10]` encodes hybridization. Actual geometry is not fully determined by these flags.

### Aromaticity and resonance

Resonance describes electronic structures not adequately represented by one localized bonding arrangement; resonance forms are not alternating physical states. Aromaticity involves cyclic delocalization satisfying particular electronic and structural conditions; not all rings or sp² atoms are aromatic. Benzene has six equivalent aromatic C–C bonds and six single C–H bonds: 12 nodes, 24 directed edges, 6 aromatic nodes and 12 aromatic directed edges in the usual representation. Aromaticity is encoded in `data.x[:, 6]` and `data.edge_attr[:, 3]`. Delocalization motivates studying electronic targets and receptive fields, but GNN depth is not a direct simulation of electrons.

### Molecular geometry and symmetry

Topology describes connectivity; geometry describes actual 3D positions. Pairwise distances depend on two atoms, bond angles on three, torsion angles on four. Typical C–C lengths: single ~1.54 Å, aromatic benzene ~1.39 Å, double ~1.34 Å, triple ~1.20 Å; actual values vary.

For `src, dst = data.edge_index`, bond distances are `torch.linalg.vector_norm(data.pos[src] - data.pos[dst], dim=-1)` with shape `(E,)`. A bond angle i–j–k is arccos of the normalized dot product of vectors pᵢ−pⱼ and pₖ−pⱼ. Clamp cosine numerically; guard invalid zero-length vectors. Angles naturally belong to triplets, not single edges. Nonbonded atoms can also interact spatially.

Rigid transformations p′ = Rp + t preserve distances and bond angles. Scalar molecular properties should not change under rotation and translation, nor under atom reindexing. Raw Cartesian coordinates in ordinary GCN/GAT do not guarantee geometric invariance. Prefer distances initially. Bond distances alone do not generally specify complete geometry.

## 4. Research hypotheses and feature engineering roadmap

All effects below are untested hypotheses unless explicitly identified as facts. Add features one at a time; compare matched baselines. Do not implement advanced ideas before foundational experiments.

### F1 — Electronegativity (high priority)

**Accepted experimental direction, not implemented.** Map `data.z` to Pauling values above to obtain χ of shape `(N,)`. Append χ to node attributes: `(N,11) → (N,12)`. Calculate `abs(chi[src] - chi[dst])` per edge and append to bond attributes: `(E,4) → (E,5)`.

Motivation: explicitly express chemical electron-attraction and bond-polarity relationships, particularly for dipole prediction. Limitation: both features are deterministic from atomic identity and graph connectivity; they add inductive bias, not independent data or actual charges.

Validation: four configurations using the same edge-aware model and matched settings: original, node χ only, edge Δχ only, both. Node-only experiments can also be performed using standard GCN. Compare errors and variability across seeds.

### F2 — Bond distances (high priority)

Append actual bond distances computed from `data.pos` as `(E,1)` to obtain `(E,5)`. Distances introduce geometry beyond topology, influence orbital overlap and preserve rigid-motion invariance. Compare original edge-aware model vs. distance-augmented model on identical splits. Report geometry availability explicitly.

### F3 — Combined chemistry and geometry (high priority)

Node matrix `(N,12)` = original + χ. Edge matrix `(E,6)` = original + Δχ + distance. Hypothesis: polarity proxies and geometric information together help predict dipole and electronic properties. Compare each component independently and in combination; simple bond lengths do not capture all directional cancellation. Use a staged factorial ablation if resources permit.

### F4 — Spatial connectivity (medium/high, later)

Compare chemical graph with chemical graph plus nonbonded radius edges; optional k-nearest or fully connected graphs for small molecules. A 3 Å cutoff was only an illustrative example, not a chosen hyperparameter. Preserve chemical bonds, deduplicate, label nonbonded edges explicitly, align all attributes and prevent cross-molecule edges. Consider neighbor caps and graph density. Compare connectivity independently of other feature changes. Hypothesis: shorter communication paths capture spatial interactions; denser graphs also alter computation and aggregation.

### F5 — Angles and torsions (advanced, optional)

Actual angles contain information beyond hybridization. Consider aggregated node/edge angular descriptors or explicit triplet-aware message passing, with a justified architecture comparison. Torsions and conformational effects are lower priority. Do not add ideal angles or pi counts simply to inflate feature dimensions; these are largely redundant with existing encodings.

### F6 — Hybridization and aromaticity ablations (medium)

Remove hybridization via `torch.cat([x[:, :7], x[:, 10:]], dim=1)` → `(N,8)`. Remove node aromaticity via `torch.cat([x[:, :6], x[:, 7:]], dim=1)` → `(N,10)`. These test explicit feature contribution, not removal of all related chemical information. A deleted aromatic edge column leaves an identifiable all-zero category; design edge ablations carefully and state what information remains. Possible global aromatic fraction among heavy atoms; handle empty masks. Optional aromatic/non-aromatic subgroup error analysis.

### F7 — Global descriptors and pooling (optional/high depending on target)

Composition, atom counts, mass, valence-electron counts and aromatic fractions may be useful for non-graph baselines or concatenation after pooling. Most are deterministic from existing inputs. Compare sum/mean/max pooling with target-dependent motivation: extensive properties may favor sum aggregation, but this is empirical, not a guarantee. Keep graph-size information in mind when using means.

### F8 — Physically consistent HOMO/LUMO/gap learning (later)

Compare independent target models, multitask outputs, predicting HOMO and LUMO then deriving gap, or adding a consistency penalty `(gap_hat - (lumo_hat - homo_hat))**2`. Enforce consistency in compatible physical units when targets are normalized separately. Deriving gap guarantees algebraic consistency, not lower error. Verify label rounding and compare against a direct gap baseline. Never use true target values as predictor inputs.

### F9 — Message-passing depth and explainability (later)

Delocalization and global molecular effects motivate comparing receptive fields, but deeper GNNs can oversmooth or oversquash and aromaticity is already supplied. Tune depth fairly. Explore node/edge attribution, perturbations, GNNExplainer or alternatives and attention visualization with validation. Attention weights alone are not causal importance. Avoid chemically invalid perturbations where possible or acknowledge limitations.

## 5. Architecture roadmap

1. Non-graph MLP: simple composition or aggregated descriptors. Establish predictive power without connectivity.
2. Standard GCN: original x + chemical edge_index; global pooling and MLP regression head.
3. Standard GAT: same input information as GCN. Compare architecture before edge-aware changes.
4. Edge-aware GAT: original edge_attr and `GATConv(..., edge_dim=4)`, then feature experiments. Standard PyG GAT edge features affect attention coefficients, not arbitrary edge-conditioned message vectors; verify self-loop edge handling.
5. Geometry-aware GAT: distances, chemistry/geometry combination, optional spatial edges.
6. Optional extensions after baseline study: GATv2, GINE, NNConv, SchNet, directional/equivariant molecular models. Do not turn the initial project into an uncontrolled architecture sweep.

Standard `GCNConv` accepts scalar edge weights, not multidimensional edge attributes. A fair edge-aware comparison may require a distinct layer or explicitly designed scalar weighting, not silently passing edge_attr to GCNConv.

For this roadmap, baseline node features mean the 11 columns of `qm9_rdkit_curated_v1`, including its populated chemical annotations. The untouched stock-cache features are a separate representation condition on the same retained IDs; do not silently substitute them. The subset manifest records inclusion, not a train/validation/test assignment.

Core pipeline: node features → message passing → node embeddings → graph pooling using batch assignments → MLP → molecular scalar or multi-target prediction. Verify batch shapes and target dimensions; avoid accidental broadcasting in losses.

## 6. Evaluation and reproducibility

**Decisions:** controlled experiments, recorded splits/configs/seeds, no test-set tuning, original-unit errors, meaningful baselines. **Open:** exact target set, split sizes, seeds, training budgets, search procedure, pooling and normalization details.

- Consider a reproducible random split consistent with a documented QM9 protocol; optionally later assess scaffold/structure-based generalization. Match published protocols before comparing results.
- Store split indices and dataset/version metadata. Fit feature and target normalization on training set only. Inspect dataset-wide descriptive EDA separately from model-selection decisions; avoid selecting features using test outcomes.
- Use validation for tuning/early stopping; reserve test for final protocol. Compare matched data, compute/tuning budgets and seeds. Record parameters and runtime when informative.
- MAE is the main proposed metric; RMSE and R² can supplement it where appropriate. Report physical units and seed-level variation. For multitask training choose justified loss scaling; do not average raw incompatible units as a single score.
- Record negative results, uncertainty, limitations and rejected approaches. Store structured results (CSV/JSON or agreed equivalent), not exhaustive logs in context files.
- Test feature dimensions, invariance, atom reindexing, data leakage risks, graph batching, and train/eval smoke runs when relevant.

## 7. Implementation pipeline

The stages are ordered but can be refined with approval. Actual completion belongs in `PROGRESS.md`.

| Phase | Deliverable |
|---|---|
| 1 | Initial chemistry theory (completed) |
| 2 | Inspect workspace/environment; load QM9 and notebook 01 on molecular representation |
| 3 | Notebook 02 EDA: graph size, elements, degrees, bond types, aromaticity, hybridization, H counts, distances and polarity distributions |
| 4 | Notebook 03 target study: physical meaning, units, distributions, correlations, physics baselines and target selection |
| 5 | Notebook 04 graph-level learning: batching, pooling, loss, normalization, splits, metrics |
| 6 | Notebook 05 / reusable modules: MLP, GCN, standard GAT baselines |
| 7 | Notebook 06: edge-aware GAT, bond attributes and electronegativity ablations |
| 8 | Notebook 07: distance features, combined chemistry/geometry, optional spatial graph |
| 9 | Notebook 08: comparisons, pooling/depth studies, selected additional hypotheses |
| 10 | Notebook 09: explainability, error analysis, limitations and final GitHub presentation |

First notebook should use real QM9 molecules and inspect every tensor with clear shapes, encodings and chemical interpretation; include 2D and 3D visualization and a small demonstration of χ, Δχ and bond distance calculations. These demonstrations do not commit us to a final feature set. No model training in phase 2.

## 8. Repository design and continuity

Root files: `AGENTS.md` (instructions), this file (durable rationale), `PROGRESS.md` (handoff), `README.md` (public presentation), existing `requirements.txt`, `.gitignore`. Reuse current repository layout where reasonable. Create `notebooks/` as needed, and later `src/` modules for data/features/models/training/evaluation/visualization, `configs/`, `scripts/`, `tests/`, `results/`, `figures/`, and possibly `docs/`. Do not create empty scaffolding or assume the suggested layout already exists. License and publication decisions remain open.

Architecture implementation decision: use a separate Python module for each architecture under `src/models/`; the initial monolithic `models.py` has been removed.

Notebooks are the learning narrative; reusable logic should move into modules as the project grows. Keep machine-readable results and config references. Ignore downloaded dataset, local virtual environments, caches, temporary files, credentials and large checkpoints by default. Exact dependency versions should be reviewed in the existing requirements file; hardware-specific builds may differ.

Git synchronizes only committed and pushed files, not chat sessions, ignored local data, running jobs or uncommitted changes. Before switching machines, review and synchronize with approval; avoid concurrent edits to the same notebooks/context files. Keep this file updated for durable decisions and `PROGRESS.md` for current state. Source code and actual artifacts are the implementation evidence.

## 9. Limitations and references

QM9 covers small molecules and computational labels, not general biological or experimental chemistry. Optimized geometry may require expensive calculations in a real deployment; report topology-only vs. geometry-assisted tasks separately. High predictive performance does not imply transferable chemistry or mechanistic understanding. Feature redundancy, target size effects, split choice and hyperparameter budget can confound conclusions.

Starting references (verify details before formal citation):

- Ramakrishnan et al., *Quantum chemistry structures and properties of 134 kilo molecules*, Scientific Data (2014), https://doi.org/10.1038/sdata.2014.22
- Gilmer et al., *Neural Message Passing for Quantum Chemistry* (2017), https://proceedings.mlr.press/v70/gilmer17a.html
- Kipf and Welling, *Semi-Supervised Classification with Graph Convolutional Networks* (2017), https://arxiv.org/abs/1609.02907
- Veličković et al., *Graph Attention Networks* (2018), https://arxiv.org/abs/1710.10903
- PyG QM9 documentation/source: https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.QM9.html
- PyTorch and RDKit official documentation as needed.
