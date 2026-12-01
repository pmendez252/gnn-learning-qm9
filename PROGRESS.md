# Project progress - QM9 Molecular GNN

## Handoff snapshot

- Date: 2026-12-01. Phase 2: molecular representation; essential theory is complete. No models trained, splits selected or predictive results produced.
- Branch `main`, tracking `origin/main`; no fetch, pull, commit or push performed. Notebook deletion predates this work and is intentional: `notebooks/01_dataset_testing.ipynb` remains empty for incremental rebuilding.
- Desktop `.venv`: Python 3.13.7; torch 2.15.0 CPU (CUDA unavailable); torch-geometric 2.8.1; RDKit 2026.9.3; numpy 2.5.4; matplotlib 3.11.2. RDKit is pinned in the existing UTF-16 requirements file. `pip check` passed. Laptop versions remain unverified; bare desktop `python` resolves to WindowsApps, so invoke `.venv/Scripts/python.exe` explicitly.
- Existing directories and `.gitkeep` files remain. No architecture modules implemented; separate files per architecture are the agreed design.

## Dataset preparation decision and evidence

The user delegated selection of the preprocessing policy. Selected **qm9_rdkit_curated_v1**, a conservative subset for chemically annotated exploration and controlled comparisons. Full rationale, alternatives and commands are in [docs/qm9_preprocessing.md](docs/qm9_preprocessing.md); durable comparison rules are in PROJECT_CONTEXT.md.

- Preserve stock QM9: 130,831 graphs in ignored `data/QM9/processed/data_v3.pt`. Stock shapes/dtypes match the documented schema, but aromaticity/hybridization node columns and aromatic bond labels are all zero.
- Stock RDKit processing in ignored `data/QM9_rdkit_raw/` produces identical tensors, slice boundaries and graph identities. PyG 2.8.1 uses `sanitize=False`. Evidence: `results/qm9_stock_rdkit_comparison.json`.
- Explicit sanitization alone: 129,012 pass, 1,819 fail. All failures are carbon-valence errors (1,403 report valence 5; 416 report valence 4). Passing sanitization is insufficient: among passing molecules, 25,906 have unrepresented H counts, 24,234 have nonzero net formal charge, and 11 have radical electrons (overlapping groups). Historical sanitization-only report: `results/qm9_rdkit_comparison.json`; its word "verified" refers to the original alignment checks, not the later complete curation criteria.
- Selected policy: full sanitization, zero net formal charge, no unrepresented H, no radical electrons, one connected component, exact source identity/atom order/geometry/connectivity. No guessed bond/charge repairs and no zero-filled failure fallbacks.
- Successfully built **102,832 graphs** at ignored `data/QM9_rdkit_curated_v1/processed/data.pt` (about 259 MB). Only x[:,6:10] and aligned bond labels change on cloned objects. Source IDs/names, geometry, targets, connectivity and other features remain intact.
- `results/qm9_curated_v1_manifest.csv` accounts for every stock molecule: original ID, baseline position, curated position if retained, inclusion/reasons and sanitization errors. This is not a training split.
- `results/qm9_curated_v1.json` records versions, hashes, rules, overlapping exclusions, annotation counts and input group statistics. Local cache provenance is also stored beside data.pt. Regeneration preserves the recorded manifest/report and requires matching inclusion decisions; an existing cache is never overwritten.

## Scientific limits

- Excluded 27,999 molecules (21.4% of stock QM9). Nitrogen-containing fractions: excluded 95.44%, retained 51.69%. The restriction is chemically nonrandom, not merely a small random reduction.
- Use the same retained IDs for all model/feature comparisons and later identical recorded splits. Restrict stock inputs to these IDs for representation comparisons. Do not compare full-stock errors against curated errors as evidence of feature improvement.
- Inclusion uses structural criteria, never target values or model errors. Checks do not prove unique chemical correctness or independently validate labels. Describe results as a project-specific subset, not a standard QM9 benchmark. Structural reconstruction is deferred.
- Methane remains gdb_1 (original index 0); benzene remains gdb_214 (original index 213). Dataset positions can change after filtering; use the manifest rather than assuming old positions.

## Implementation and validation

- `scripts/prepare_qm9_rdkit.py`: trusted cache loading, stock comparison, annotation/alignment checks, explicit chemical policy, versioned subset/manifest generation. Unexpected programming errors propagate rather than being classified as chemical failures.
- `tests/test_qm9_preprocessing.py`: six tests pass with `.venv/Scripts/python.exe -m unittest discover -s tests -v`. Covers methane, benzene, edge ordering, preservation, inconsistent H/charge/radical/fragment handling, alignment rejection, and regeneration without changing committed metadata.
- Full curation completed successfully. Construction checked every retained graph against the source. Independent reload checks passed for all retained IDs/names/targets, manifest accounting, recorded hashes, aggregate aromaticity, sampled geometry/connectivity, and real QM9 benzene annotations.
- Original notebook remains empty. No model or entire learning notebook implemented. `git diff --check` passes (Git reports the existing notebook LF/CRLF notice).

## First notebook outline (not implemented)

Rebuild `notebooks/01_dataset_testing.ipynb` section by section; renaming is optional.

1. Questions, environment, portable paths and preprocessing provenance.
2. Load the curated cache and inspect one Data object and its tensor shapes/dtypes.
3. Decode atoms: elements, composition, degree versus valence, attached H, hybridization/aromaticity.
4. Decode edges: directed pairs, chemical bonds, one-hot encodings and row alignment.
5. Indexed 2D chemical views and stored 3D geometry with units.
6. Bond lengths, one actual bond angle and rigid-transform invariance.
7. Electronegativity, edge differences and distances on clones; no final feature selection.
8. Brief target interpretation, units and HOMO/LUMO/gap consistency; detailed target analysis later.
9. Small batching demonstration and interpretation questions.

## Exact next action

The chosen policy and its coverage limitation have been explained to the user. On resume, read the root handoff documents, inspect Git/environment, and confirm the local cache is present (regenerate only if missing). Then implement only section 1 of the existing notebook: learning questions, environment versions, a portable project root, and curated-dataset provenance. Review that section with the user before continuing. Load the curated cache directly using InMemoryDataset.load rather than constructing QM9 at the custom cache path. Do not train models or implement the full notebook.

## Continuity

Source, manifests and reports can be synchronized through Git with user approval; ignored caches and virtual environments cannot. Reproduce using the pinned environment and documented commands on the next computer. Target selection, splits, normalization, seeds, budgets and evaluation details remain open. No Git synchronization actions have been taken.

## Session-end review

- Re-ran all six tests and pip check successfully. Rechecked all curated-report hashes, CSV accounting and exclusion reasons, contiguous curated positions, reloaded IDs/names/targets, annotation totals, the empty notebook, and the RDKit-only dependency change. No full dataset rebuild was needed for handoff.
- Documentation now distinguishes the historical sanitization-only audit from the selected curated policy and identifies stock versus curated molecule positions. No evidence of model performance or improved accuracy exists.
- Unverified: a full regeneration on the laptop/another computer or a fresh environment. The preservation/regeneration mechanism is tested on two synthetic molecules; the full desktop cache was built once and independently reloaded. Hardware/environment compatibility elsewhere remains to be checked.
- Unfinished: notebook sections, dataset/target EDA, target choice, split indices, normalization, model implementation/training and evaluation. Excluded structures are not repaired, and quantum labels have not been independently recalculated or validated. No known technical blocker prevents starting the notebook on this desktop.
- Git at handoff: five modified tracked files (PROGRESS.md, PROJECT_CONTEXT.md, README.md, requirements.txt, and the intentionally emptied notebook); seven new files (preprocessing document, script, test module, and four CSV/JSON result artifacts). The notebook's deletion was the user's existing intentional change. Nothing staged, committed or pushed; remote freshness has not been checked by fetching.
- Suggested commit title: `feat(data): audit QM9 and add reproducible chemical curation`.
- Suggested commit scope: include the script, tests, RDKit pin, preprocessing document, four result/manifest artifacts, root documentation and intentional notebook reset. Keep all dataset caches, virtual environments and bytecode ignored. The manifest is approximately 6.5 MB; data.pt is local-only.
