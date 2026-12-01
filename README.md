# QM9 Molecular Property Prediction with Graph Neural Networks

**Status: early development — QM9 preprocessing complete on the desktop; the first scientific notebook is next.**

A research-oriented learning project investigating graph neural networks for molecular property prediction on QM9. The project aims to connect chemical and physical intuition with graph representation learning, controlled experimental comparisons and reproducible implementation in PyTorch Geometric.

## Research objective

How do chemically and geometrically informed molecular representations influence the predictive performance of graph neural networks?

The initial focus is on comparing Graph Convolutional Networks (GCNs) and Graph Attention Networks (GATs), then studying the contribution of chemical bond attributes, electronegativity and three-dimensional geometric information. Additional complexity will be introduced only when motivated by a clear research question.

## Dataset

QM9 contains small organic molecules composed of hydrogen, carbon, nitrogen, oxygen and fluorine, with up to nine heavy atoms per molecule. It provides computed molecular properties and optimized 3D geometries. Molecules are represented as graphs with atoms as nodes and chemical bonds as bidirectional edges.

| Representation | Expected PyG shape |
|---|---|
| Atomic attributes | `(N, 11)` |
| Atomic numbers | `(N,)` |
| Graph connectivity | `(2, E)` |
| Bond attributes | `(E, 4)` |
| Atomic coordinates | `(N, 3)` |
| Molecular targets | `(1, 19)` |

N is the number of atoms and E the number of directed edges. Verified preprocessing uses PyG 2.8.1 and RDKit 2026.9.3. Target order and units are recorded in PROJECT_CONTEXT.md; detailed target analysis is pending.

## Planned research

- Explore the dataset and physical meaning of molecular targets.
- Establish non-graph MLP, GCN and GAT regression baselines.
- Evaluate edge-aware GAT using chemical bond attributes.
- Test electronegativity at node and edge levels through controlled ablations.
- Investigate invariant geometric features, starting with bond distances.
- Compare model performance, analyze limitations and explore explainability.

The feature improvements are research hypotheses, not established results. More advanced spatial, angular and multitask models may be considered after the core experiments.

## Development roadmap

| Stage | Status |
|---|---|
| Essential chemistry preparation | Complete |
| Repository and molecular representation | In progress; preprocessing audit recorded |
| Exploratory analysis and target selection | Planned |
| Baseline models and evaluation | Planned |
| Chemical and geometric feature experiments | Planned |
| Explainability and final analysis | Planned |

## Environment

The project uses Python, PyTorch and PyTorch Geometric. Dependencies are managed through the existing `requirements.txt`, with a separate local virtual environment on each machine.

With the appropriate project environment activated, the intended installation workflow is:

```bash
python -m pip install -r requirements.txt
```

PyTorch builds and optional PyG extensions may require platform-specific installation steps. The verified desktop environment uses Python 3.13.7 and PyTorch 2.15.0 CPU. Dataset setup and reproduction commands are documented in [the preprocessing guide](docs/qm9_preprocessing.md); a fresh installation on another computer has not yet been verified. Downloaded datasets and virtual environments should not be committed.

## Repository guide

- `AGENTS.md` — development and research working instructions.
- `PROJECT_CONTEXT.md` — scientific rationale, dataset notes and research roadmap.
- `PROGRESS.md` — current state and next steps.
- `requirements.txt` — project dependencies.
- `notebooks/` — planned reproducible learning and analysis notebooks.

The preprocessing script is in `scripts/`, regression checks are in `tests/`, and curation reports plus the inclusion manifest are in `results/`. Reusable model modules and experiment configurations will follow as implementation progresses.

## Evaluation and limitations

Planned experiments will use consistent dataset splits, training-only normalization, validation-based model selection and target-specific error metrics in physical units. Results will be reported only after execution and verification.

QM9 contains small molecules and computationally generated labels. Findings should not be assumed to generalize to larger molecules, biological systems or experimental measurements. Geometry-assisted and topology-only prediction settings will be distinguished explicitly.

## References

- Ramakrishnan et al. (2014). [Quantum chemistry structures and properties of 134 kilo molecules](https://doi.org/10.1038/sdata.2014.22).
- Gilmer et al. (2017). [Neural Message Passing for Quantum Chemistry](https://proceedings.mlr.press/v70/gilmer17a.html).
- Kipf and Welling (2017). [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907).
- Veličković et al. (2018). [Graph Attention Networks](https://arxiv.org/abs/1710.10903).
- [PyTorch Geometric QM9 documentation](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.QM9.html).

## QM9 preprocessing

The project uses an explicitly documented subset of 102,832 QM9 molecules for chemical feature studies. Molecules must pass RDKit sanitization and consistency checks for neutrality, explicit hydrogens, connectivity and radical electrons. The original 130,831-graph stock dataset is preserved.

This policy excludes 21.4% of stock QM9 and changes its chemical coverage. All controlled comparisons will use identical retained molecule IDs and recorded splits; results will describe this subset rather than claim direct standard-benchmark equivalence. See [the preprocessing policy and reproduction commands](docs/qm9_preprocessing.md) and [the preparation script](scripts/prepare_qm9_rdkit.py). No targets or model errors enter inclusion decisions.
