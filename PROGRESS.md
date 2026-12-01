# Project progress — QM9 Molecular GNN

## Handoff snapshot

- Date: 2026-12-01
- Current phase: **Phase 2 — repository/environment inspection and molecular representation**.
- Initial theory preparation: complete. This does not mean all QM9 targets or GNN experiments have been studied.
- The user reports an existing Git-based project, `requirements.txt` and a virtual environment on each PC. Actual repository contents, environment versions, branch and working tree have not yet been inspected in this session.
- No QM9 notebook, feature implementation, model training or experimental result has been confirmed yet. Verify existing files before creating anything.

## Completed (conceptual / planning)

- Atomic structure, valence, covalent bonds and bond polarity.
- Electronegativity, atomic/molecular orbitals, sigma/pi bonds, HOMO/LUMO/gap.
- Hybridization, aromaticity, resonance and molecular geometry.
- Expected PyG QM9 input representation and preliminary target index mapping.
- Proposed experimental roadmap, with electronegativity and bond distances as high-priority features.
- Agreement to maintain four Markdown files for project continuity and public presentation, and retain the existing requirements/venv workflow.

## Immediate next steps (in order)

1. Read `AGENTS.md`, `PROJECT_CONTEXT.md`, this file and `README.md`.
2. Inspect Git status, workspace structure, existing files and active Python environment. Identify installed torch/PyG versions and available CPU/GPU support. Do not modify dependencies or overwrite files without review.
3. Check `.gitignore` and requirements; propose only necessary changes. Establish portable local dataset paths.
4. Verify the installed QM9 implementation: field shapes, dataset length, feature indices and target units/order. Propose a minimal repo layout and notebook outline before substantial implementation.
5. After agreeing on the outline, create or extend `notebooks/01_molecular_representation.ipynb`: load QM9, inspect representative real molecules, explain node/edge encodings, visualize 2D/3D geometry and demonstrate electronegativity and bond-distance calculations.
6. Validate the notebook, document findings and update this file. Then proceed to EDA and target analysis.

**Current boundary:** no model training yet. Do not implement all proposed models or advanced feature experiments in the initial session.

## Pending phases

- Dataset EDA and detailed study of all 19 targets.
- Target selection, graph batching/pooling, splits and evaluation protocol.
- MLP, GCN and standard GAT baselines; edge-aware GAT.
- Controlled electronegativity, bond-distance and combined-feature experiments.
- Optional spatial connectivity, angular features, feature ablations, depth/pooling and physically consistent multitask learning.
- Explainability, final experiments and public documentation.

## Open decisions / blockers

- Actual workspace state and installed dependencies: not verified.
- Exact target selection, split protocol, normalization, hyperparameters, seeds and compute budget: undecided.
- Final repository structure, license and publication: undecided.
- No confirmed technical blocker yet; initial environment and data checks are pending.

## Experimental results

None confirmed. Future entries should reference result files, configuration, target units and evaluation protocol, and distinguish preliminary observations from validated findings.

## Handoff maintenance

After meaningful work, replace the snapshot and next steps with the actual current state; include changed files, validation performed, unresolved issues and any local-only artifacts needed to resume. Keep durable rationale in `PROJECT_CONTEXT.md`, not here. Commit/push only with user approval.
