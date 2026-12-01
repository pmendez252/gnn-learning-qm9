"""Compare sanitized SDF annotations with the untouched PyG QM9 cache.

Run from any directory: python scripts/prepare_qm9_rdkit.py
Requires the original SDF in data/QM9_rdkit_raw/raw (downloaded by QM9).
"""

import argparse
import csv
import hashlib
import json
import platform
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch
from rdkit import Chem, rdBase
from torch_geometric.data import Data, InMemoryDataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]


def load_cache(path: Path) -> InMemoryDataset:
    """Load a trusted local PyG cache without triggering downloads."""
    dataset = InMemoryDataset()
    dataset.load(str(path))
    return dataset


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def chemical_issues(mol: Chem.Mol) -> list[str]:
    """Check a sanitized molecule against the explicit, neutral graph policy.

    Atom-level H counts describe hydrogens absent from the explicit atom list.
    Sanitization success alone does not ensure this representation is consistent.
    """
    issues = []
    if any(atom.GetNumImplicitHs() or atom.GetNumExplicitHs()
           for atom in mol.GetAtoms()):
        issues.append('unrepresented_hydrogens')
    if Chem.GetFormalCharge(mol) != 0:
        issues.append('nonzero_net_formal_charge')
    if any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()):
        issues.append('radical_electrons')
    if len(Chem.GetMolFrags(mol)) != 1:
        issues.append('disconnected')
    return issues


def annotate_graph(original: Data, mol: Chem.Mol) -> Data:
    """Copy sanitized SDF annotations after checking identity and atom alignment.

    Only x[:,6:10] and edge_attr may change. Geometry and targets are copied,
    never recalculated. Call Chem.SanitizeMol before this function.
    """
    if mol.GetProp('_Name') != original.name:
        raise ValueError(f'Molecule identity mismatch: {original.name}')
    z = torch.tensor([atom.GetAtomicNum() for atom in mol.GetAtoms()])
    pos = torch.tensor(mol.GetConformer().GetPositions(), dtype=torch.float32)
    if not torch.equal(z, original.z) or not torch.equal(pos, original.pos):
        raise ValueError(f'Atom order or coordinates differ: {original.name}')
    bond_types = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE,
                  Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]
    hybrids = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2,
               Chem.HybridizationType.SP3]
    bonds = {}
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        category = bond_types.index(bond.GetBondType())
        bonds[u, v] = bonds[v, u] = category
    pairs = list(zip(*original.edge_index.tolist()))
    if len(pairs) != len(bonds) or set(pairs) != set(bonds):
        raise ValueError(f'Connectivity mismatch: {original.name}')
    graph = original.clone()
    graph.x[:, 6:10] = torch.tensor([
        [int(atom.GetIsAromatic())] +
        [int(atom.GetHybridization() == h) for h in hybrids]
        for atom in mol.GetAtoms()], dtype=graph.x.dtype)
    categories = torch.tensor([bonds[pair] for pair in pairs])
    graph.edge_attr = torch.nn.functional.one_hot(categories, 4).float()
    if not graph.validate() or not graph.is_undirected():
        raise ValueError(f'Invalid annotated graph: {original.name}')
    for key in ['z', 'pos', 'y', 'edge_index']:
        if not torch.equal(graph[key], original[key]):
            raise ValueError(f'Unexpected change to {key}: {original.name}')
    unchanged = [0, 1, 2, 3, 4, 5, 10]
    if not torch.equal(graph.x[:, unchanged], original.x[:, unchanged]):
        raise ValueError(f'Unexpected node feature change: {original.name}')
    return graph


def build_curated() -> None:
    """Build the versioned project subset and an explicit inclusion manifest."""
    baseline_path = ROOT / 'data/QM9/processed/data_v3.pt'
    sdf_path = ROOT / 'data/QM9_rdkit_raw/raw/gdb9.sdf'
    output = ROOT / 'data/QM9_rdkit_curated_v1/processed/data.pt'
    manifest_path = ROOT / 'results/qm9_curated_v1_manifest.csv'
    report_path = ROOT / 'results/qm9_curated_v1.json'
    if output.exists():
        raise FileExistsError('Preserving the existing curated v1 cache.')
    if manifest_path.exists() != report_path.exists():
        raise FileExistsError('Incomplete existing curation metadata; inspect before rebuilding.')
    previous_report = None
    if report_path.exists():
        previous_report = json.loads(report_path.read_text(encoding='utf-8'))
        installed = {p: version(p) for p in ['torch', 'torch-geometric', 'rdkit']}
        if previous_report['versions'] != installed:
            raise ValueError('Use the recorded versions to regenerate curated v1.')
        sdf_key = str(sdf_path.relative_to(ROOT))
        # JSON created on Windows may contain backslashes; paths are portable.
        expected_sdf = next(value for key, value in
                            previous_report['artifacts_sha256'].items()
                            if key.replace('\\', '/') == sdf_key.replace('\\', '/'))
        if digest(sdf_path) != expected_sdf:
            raise ValueError('SDF hash differs from the recorded curation input.')
    baseline = load_cache(baseline_path)
    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
    graphs, rows = [], []
    reason_counts, sanitized_issue_counts, error_counts = Counter(), Counter(), Counter()
    annotation_counts = torch.zeros(4, dtype=torch.int64)
    bond_counts = torch.zeros(4, dtype=torch.int64)
    group_stats = {}
    for i in tqdm(range(len(baseline)), desc='Curate and verify', mininterval=5):
        original = baseline[i]
        idx = int(original.idx)
        mol = supplier[idx]
        error = ''
        try:
            if mol is None:
                raise ValueError('SDF parsing returned None')
            # Errors are preserved in the manifest instead of flooding stderr.
            with rdBase.BlockLogs():
                Chem.SanitizeMol(mol)
        except (ValueError, Chem.rdchem.MolSanitizeException) as exc:
            reasons = ['sanitization_failed']
            error = str(exc)
            error_counts[error.split(' C, ')[-1]] += 1
        else:
            reasons = chemical_issues(mol)
            sanitized_issue_counts.update(reasons)
        curated_index = ''
        if not reasons:
            graph = annotate_graph(original, mol)
            curated_index = len(graphs)
            graphs.append(graph)
            annotation_counts += graph.x[:, 6:10].sum(0).long()
            bond_counts += graph.edge_attr.sum(0).long()
        reason_counts.update(reasons)
        group = 'excluded' if reasons else 'retained'
        stats = group_stats.setdefault(group, {
            'graphs': 0, 'nodes': 0, 'heavy_atoms': 0, 'directed_edges': 0,
            'containing_N': 0, 'containing_O': 0, 'containing_F': 0,
            'heavy_atom_histogram': Counter()})
        heavy_atoms = int((original.z != 1).sum())
        stats['graphs'] += 1
        stats['nodes'] += original.num_nodes
        stats['heavy_atoms'] += heavy_atoms
        stats['directed_edges'] += original.num_edges
        stats['heavy_atom_histogram'][heavy_atoms] += 1
        for symbol, z in [('N', 7), ('O', 8), ('F', 9)]:
            stats['containing_' + symbol] += int((original.z == z).any())
        rows.append({'curated_index': curated_index, 'baseline_index': i,
                     'original_idx': idx, 'name': original.name, 'status': group,
                     'reasons': ';'.join(reasons), 'error': error})
    if not graphs or len(rows) != len(baseline):
        raise ValueError('Invalid curation accounting; no artifacts saved.')
    if len({int(graph.idx) for graph in graphs}) != len(graphs):
        raise ValueError('Duplicate original molecule identifiers.')
    if previous_report is not None:
        with manifest_path.open(newline='', encoding='utf-8') as stream:
            previous_rows = list(csv.DictReader(stream))
        if previous_rows != [{key: str(value) for key, value in row.items()} for row in rows]:
            raise ValueError('Regenerated inclusion manifest differs; no cache saved.')
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    InMemoryDataset.save(graphs, str(output))
    if previous_report is None:
        with manifest_path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    report = {
        'policy': 'qm9_rdkit_curated_v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'versions': {p: version(p) for p in ['torch', 'torch-geometric', 'rdkit']},
        'python': platform.python_version(),
        'criteria': ['full RDKit sanitization', 'zero net formal charge',
                     'no unrepresented hydrogens', 'no radical electrons',
                     'one connected component', 'exact source atom/geometry/connectivity match'],
        'baseline_graphs': len(baseline), 'retained_graphs': len(graphs),
        'excluded_graphs': len(baseline) - len(graphs),
        'reason_counts_overlapping': dict(reason_counts),
        'sanitized_issue_counts_overlapping': dict(sanitized_issue_counts),
        'sanitization_error_counts': dict(error_counts),
        'input_group_statistics': group_stats,
        'aromatic_sp_sp2_sp3_counts': annotation_counts.tolist(),
        'single_double_triple_aromatic_directed_edge_counts': bond_counts.tolist(),
        'artifacts_sha256': {str(p.relative_to(ROOT)): digest(p) for p in
                             [baseline_path, sdf_path, Path(__file__), output, manifest_path]},
        'caveat': 'A project-specific subset, not the standard QM9 benchmark. '
                  'Use identical retained IDs for all paired model/feature comparisons. '
                  'No target values were used for inclusion; no splits were created.',
    }
    local_provenance = output.parent / 'provenance.json'
    local_provenance.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    if previous_report is None:
        report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


def compare_stock() -> None:
    """Compare all stored tensors and graph boundaries for both stock routes."""
    paths = [ROOT / 'data/QM9/processed/data_v3.pt',
             ROOT / 'data/QM9_rdkit_raw/processed/data_v3.pt']
    a, b = [load_cache(path) for path in paths]
    report = {
        'graphs': [len(a), len(b)],
        'versions': {p: version(p) for p in ['torch', 'torch-geometric', 'rdkit']},
        'equal_fields': {
            key: torch.equal(a._data[key], b._data[key])
            and torch.equal(a.slices[key], b.slices[key])
            for key in ['x', 'z', 'pos', 'edge_index', 'edge_attr', 'y', 'idx']},
        'names_equal': a._data.name == b._data.name,
        'input_sha256': {str(p.relative_to(ROOT)): digest(p) for p in paths},
        'rdkit_annotation_sums': b._data.x[:, 6:10].sum(0).tolist(),
        'rdkit_aromatic_directed_edges': int(b._data.edge_attr[:, 3].sum()),
    }
    output = ROOT / 'results/qm9_stock_rdkit_comparison.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stock-only', action='store_true',
                        help='Compare the existing stock caches without sanitizing.')
    parser.add_argument('--build-curated', action='store_true',
                        help='Build the documented neutral, explicit-H project subset.')
    args = parser.parse_args()
    if args.stock_only and args.build_curated:
        parser.error('Choose one operation.')
    if args.stock_only:
        compare_stock()
        return
    if args.build_curated:
        build_curated()
        return
    baseline_path = ROOT / 'data/QM9/processed/data_v3.pt'
    sdf_path = ROOT / 'data/QM9_rdkit_raw/raw/gdb9.sdf'
    output = ROOT / 'data/QM9_rdkit_sanitized/processed/data.pt'
    report_path = ROOT / 'results/qm9_rdkit_comparison.json'
    if output.exists():
        raise FileExistsError(f'Preserving existing cache: {output}')
    baseline = load_cache(baseline_path)
    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
    graphs, failures, examples = [], [], {}
    counts = torch.zeros(4, dtype=torch.int64)
    changed_nodes = changed_edges = 0
    # Original SDF index, not dataset position, identifies each retained molecule.
    for i in tqdm(range(len(baseline)), desc='Sanitize and verify', mininterval=5):
        original = baseline[i]
        idx = int(original.idx)
        mol = supplier[idx]
        try:
            if mol is None:
                raise ValueError('SDF parsing returned None')
            Chem.SanitizeMol(mol)
        except (ValueError, Chem.rdchem.MolSanitizeException) as error:
            failures.append({'idx': idx, 'name': original.name, 'error': str(error)})
            continue
        graph = annotate_graph(original, mol)
        counts += graph.x[:, 6:10].sum(0).long()
        changed_nodes += int((graph.x != original.x).any(1).sum())
        changed_edges += int((graph.edge_attr != original.edge_attr).any(1).sum())
        formula = sorted(graph.z.tolist())
        label = 'methane' if formula == [1, 1, 1, 1, 6] else None
        if formula == [1] * 6 + [6] * 6:
            label = 'benzene' if int(graph.x[:, 6].sum()) == 6 else None
        if label and label not in examples:
            examples[label] = {'dataset_index': i, 'idx': idx, 'name': graph.name,
                               'annotation_counts': graph.x[:, 6:10].sum(0).tolist(),
                               'aromatic_directed_edges': int(graph.edge_attr[:, 3].sum())}
        graphs.append(graph)
    report = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'versions': {p: version(p) for p in ['torch', 'torch-geometric', 'rdkit']},
        'python': platform.python_version(),
        'inputs_sha256': {str(p.relative_to(ROOT)): digest(p) for p in [baseline_path, sdf_path]},
        'method': 'Sanitize original SDF; clone baseline; replace x[:,6:10] and aligned bond one-hot labels only.',
        'baseline_graphs': len(baseline), 'verified_graphs': len(graphs),
        'failures': failures, 'changed_nodes': changed_nodes,
        'changed_directed_edges': changed_edges,
        'aromatic_sp_sp2_sp3_counts': counts.tolist(), 'examples': examples,
        'cache_saved': not failures,
    }
    # Never silently drop molecules: a full cache requires every graph to pass.
    if not failures:
        output.parent.mkdir(parents=True, exist_ok=True)
        InMemoryDataset.save(graphs, str(output))
        report['output_sha256'] = digest(output)
        report['output'] = str(output.relative_to(ROOT))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items()
                      if key != 'failures'}, indent=2))
    print(f'Sanitization failures: {len(failures)}; details: {report_path}')
    if failures:
        raise RuntimeError('Sanitization failures recorded; no cache saved.')


if __name__ == '__main__':
    main()
