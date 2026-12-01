# QM9 preprocessing audit

The original `data/QM9/processed/data_v3.pt` is the untouched PyG preprocessed
download. Load it directly with `InMemoryDataset.load` when auditing: constructing
`QM9` after installing RDKit can also trigger a download of the RDKit raw files.

The installed PyG 2.8.1 implementation reads SDF molecules with
`removeHs=False, sanitize=False`. Its atom aromaticity and hybridization features
are read before `MolToSmiles` is called. Installing RDKit alone therefore does not
guarantee populated chemical annotations.

## Reproduce on another machine

Use the project virtual environment and install the pinned dependencies. From the
repository root, download/process the original structures in a separate cache:

```powershell
python -c "from torch_geometric.datasets import QM9; QM9('data/QM9_rdkit_raw')"
python scripts/prepare_qm9_rdkit.py --stock-only
python scripts/prepare_qm9_rdkit.py
```

The audit also requires the original preprocessed cache at
`data/QM9/processed/data_v3.pt`. Preserve that cache from the initial download;
it is local data and is not included in Git. These audit commands do not replace it. The command without flags is the historical sanitization-only audit and is expected to exit nonzero after recording failures; use `--build-curated` below for the selected project dataset.

The script uses original SDF indices (`data.idx`) and molecule names to identify
the retained molecules. It explicitly calls `Chem.SanitizeMol`, verifies atom
order, atomic numbers, coordinates and connectivity against the original cache,
then prepares cloned graphs with only `x[:,6:10]` and the aligned bond one-hot
labels replaced. Targets are copied unchanged; this does not independently
validate their quantum-chemical accuracy or units.

The report `results/qm9_rdkit_comparison.json` records versions, input hashes,
annotation counts, examples, and every sanitization failure. Counts of changed
features refer only to molecules that passed sanitization and verification.

A complete cache at `data/QM9_rdkit_sanitized/processed/data.pt` is written only
if every retained molecule passes. Existing output caches are never overwritten.
An audit with sanitization failures writes the report and exits with an error;
this intentionally prevents silently dropping molecules or creating partial
annotations. Selecting a subset, repairing bonds, or relaxing sanitization
requires a separate scientific decision.

## Findings on 2026-12-01

With PyG 2.8.1 and RDKit 2026.9.3, the stock RDKit route reproduces all
compared tensors, graph boundaries and molecule identifiers exactly. Chemical
annotation columns remain zero. See `results/qm9_stock_rdkit_comparison.json`.

Explicit sanitization passes for 129,012 of 130,831 retained molecules and fails
for 1,819. All passing molecules preserve atom order, coordinates, connectivity,
targets, identity encodings and attached H counts. Across passing molecules,
1,134,646 node rows and 228,084 directed bond labels change. These counts do not
include rejected molecules. No full sanitized cache was saved.

Real QM9 examples: methane (`gdb_1`, dataset index 0) gains one sp3 carbon;
benzene (`gdb_214`, stock dataset index 208; original index 213) gains six aromatic/sp2 carbons and twelve
directed aromatic edges. The first rejection is `gdb_106` (original index 105):
RDKit reports carbon valence 5. This is a failure of these supplied structures
under RDKit's rules, not proof that the underlying quantum calculation is invalid.

The audit above is historical. Sanitization success is not the final inclusion
criterion; the selected policy below adds explicit representation checks.

Chemical sanitization assigns annotations using RDKit's valence and aromaticity
rules. These annotations are useful representations, not quantum-chemical
measurements, and do not imply improved prediction performance. All caches are
ignored local artifacts; the script, dependency pin and report provide continuity.

## Selected project policy: curated v1

The user delegated selection of the preprocessing approach. Use the conservative
`qm9_rdkit_curated_v1` subset for the learning notebooks and later controlled
model/feature experiments. Preserve full stock QM9 as the reference. This is a
project-specific subset, not the standard QM9 benchmark.

| Approach | Assessment for this project |
|---|---|
| Stock QM9, 130,831 graphs | Useful reference, but zero annotation columns cannot support the planned chemical feature study |
| Sanitization alone, 129,012 graphs | Insufficient: some accepted structures imply additional H atoms or carry nonzero net formal charge |
| Relax validation / repair graphs | Adds assumptions about bonds, charges or geometry-to-structure matching; beyond the initial GCN/GAT study |
| Strict curated subset, 102,832 graphs | Selected: explicit, reproducible chemical criteria; sufficient scale for the planned learning study |

Each retained molecule must pass full RDKit sanitization, have zero net formal
charge, no radical electrons, one connected component, and no atom-level
implicit or explicit H counts outside the explicit atom list. Zero net charge
does not prohibit internal charge separation. Atom identity/order, coordinates,
connectivity and labels must match the source exactly; only node chemical
annotations and corresponding bond categories change. No bonds are guessed,
charges neutralized, hydrogens added, or geometries optimized.

The deeper audit found 25,906 sanitized molecules with unrepresented hydrogens,
24,234 with nonzero net formal charge, and 11 with radical electrons. These
groups overlap. For example, `gdb_45` contains an N with three explicit carbon
neighbors and formal charge +1; RDKit assigns an additional H absent from the
stored coordinates. Passing sanitization therefore does not establish that the
sanitized interpretation describes the explicit QM9 sample.

RDKit sanitization includes valence checks, aromaticity assignment and
hybridization assignment. See the [official RDKit Book](https://rdkit.org/docs/RDKit_Book.html#molecular-sanitization).
The stock loader behavior can be checked in the [official PyG source](https://pytorch-geometric.readthedocs.io/en/latest/_modules/torch_geometric/datasets/qm9.html),
with the installed version taking precedence for reproducibility.

Build the selected cache once with the pinned environment:

```powershell
python scripts/prepare_qm9_rdkit.py --build-curated
python -m unittest discover -s tests -v
```

The cache is `data/QM9_rdkit_curated_v1/processed/data.pt`. The CSV manifest
`results/qm9_curated_v1_manifest.csv` accounts for every stock molecule, its
original identifier, baseline position, inclusion status/reasons, and new
position if retained. Positions change after filtering; `data.idx` and `name`
retain their original meanings. This manifest is not a train/validation/test
split. The JSON summary `results/qm9_curated_v1.json` records versions, hashes,
counts, overlapping exclusion reasons and input-composition statistics.
An existing cache is never overwritten. If the cache is absent but the tracked manifest/report exist (for example on another computer), regeneration requires the recorded versions, matching SDF hash and identical inclusion manifest. Tracked metadata is preserved; regenerated cache hashes are written to local `provenance.json`.

To inspect this cache without triggering PyG downloads:

```python
from torch_geometric.data import InMemoryDataset

dataset = InMemoryDataset()
dataset.load(str(project_root / "data/QM9_rdkit_curated_v1/processed/data.pt"))
```

On a new machine, regenerate the ignored caches. If the stock preprocessed cache
is unavailable, `QM9('data/QM9')` with the pinned RDKit/PyG environment can produce
the stock tensors locally; the stock-route comparison verified their equality
in this environment. Serialization hashes can differ between regenerated files;
check identifiers, inclusion decisions and tensor contents as well as versions.

### Comparison protocol and limitations

All MLP, GCN, GAT and feature ablations must use the same retained molecule IDs
and, later, identical recorded splits. When comparing stock and annotated input
features, restrict both to the same manifest IDs. Do not compare full-stock
errors with curated errors as evidence of feature improvement.

The policy excludes 27,999 molecules (21.4% of stock QM9). This is a substantial,
chemically nonrandom restriction; inspect the saved input statistics and report
it prominently. No target values or model errors enter inclusion decisions.
Sanitization and these checks do not prove unique chemical correctness or
validate the quantum labels. Resolving the excluded cases from authoritative
structures is a possible later project, not part of this initial implementation.

The selected subset contains 1,860,411 explicit atoms and 3,823,242 directed edges. Nitrogen-containing molecule fractions are 51.69% in the retained group and 95.44% in the excluded group. This illustrates the selection effect even though mean heavy-atom counts are similar (8.781 versus 8.848).

Cross-computer reproduction of the full dataset remains unverified. The full desktop build and saved cache were checked; automated regeneration tests use a two-molecule fixture. Future setup should verify the recorded environment and inclusion manifest rather than assume that a successful installation guarantees identical preprocessing.
