"""Chemical policy and alignment regression checks; no full dataset required."""

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from rdkit import Chem
from torch_geometric.data import Data, InMemoryDataset

import scripts.prepare_qm9_rdkit as preparation
from scripts.prepare_qm9_rdkit import annotate_graph, chemical_issues


def reference_graph(smiles: str) -> tuple[Data, Chem.Mol]:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    mol.SetProp('_Name', 'reference')
    mol.AddConformer(Chem.Conformer(mol.GetNumAtoms()))
    z = torch.tensor([atom.GetAtomicNum() for atom in mol.GetAtoms()])
    edges = []
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend([(u, v), (v, u)])
    # Deliberately reverse ordering: annotations must follow edge_index rows.
    edges.reverse()
    edge_index = torch.tensor(edges).t().contiguous()
    x = torch.zeros((len(z), 11))
    for i, number in enumerate(z.tolist()):
        x[i, [1, 6, 7, 8, 9].index(number)] = 1
    x[:, 5] = z.float()
    for u, v in edges:
        x[v, 10] += int(z[u] == 1)
    graph = Data(x=x, z=z, pos=torch.zeros((len(z), 3)),
                 edge_index=edge_index, edge_attr=torch.zeros((len(edges), 4)),
                 y=torch.arange(19).float().view(1, 19), name='reference', idx=0)
    return graph, mol


class PreprocessingTests(unittest.TestCase):
    def test_build_and_regenerate_cache_preserve_committed_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline_path = root / 'data/QM9/processed/data_v3.pt'
            sdf_path = root / 'data/QM9_rdkit_raw/raw/gdb9.sdf'
            baseline_path.parent.mkdir(parents=True)
            sdf_path.parent.mkdir(parents=True)
            script_path = root / 'scripts/prepare_qm9_rdkit.py'
            script_path.parent.mkdir()
            shutil.copyfile(preparation.__file__, script_path)
            graphs = []
            with Chem.SDWriter(str(sdf_path)) as writer:
                for idx, smiles in enumerate(['C', 'c1ccccc1']):
                    graph, mol = reference_graph(smiles)
                    graph.idx = idx
                    graph.name = f'example_{idx}'
                    mol.SetProp('_Name', graph.name)
                    writer.write(mol)
                    graphs.append(graph)
            InMemoryDataset.save(graphs, str(baseline_path))
            with patch.object(preparation, 'ROOT', root), \
                    patch.object(preparation, '__file__', str(script_path)), \
                    contextlib.redirect_stdout(io.StringIO()):
                preparation.build_curated()
                cache_path = root / 'data/QM9_rdkit_curated_v1/processed/data.pt'
                manifest = root / 'results/qm9_curated_v1_manifest.csv'
                report_path = root / 'results/qm9_curated_v1.json'
                original_manifest, original_report = manifest.read_bytes(), report_path.read_bytes()
                self.assertEqual(len(preparation.load_cache(cache_path)), 2)
                with self.assertRaises(FileExistsError):
                    preparation.build_curated()
                cache_path.unlink()
                preparation.build_curated()
                self.assertEqual(manifest.read_bytes(), original_manifest)
                self.assertEqual(report_path.read_bytes(), original_report)
                self.assertEqual(json.loads(report_path.read_text())['retained_graphs'], 2)
                self.assertTrue((cache_path.parent / 'provenance.json').exists())

    def test_explicit_methane_annotation_preserves_source(self):
        original, mol = reference_graph('C')
        annotated = annotate_graph(original, mol)
        self.assertEqual(chemical_issues(mol), [])
        self.assertEqual(annotated.x[0, 9].item(), 1)
        self.assertEqual(annotated.x[:, 6:10].sum().item(), 1)
        self.assertEqual(annotated.edge_attr[:, 0].sum().item(), 8)
        self.assertEqual(original.x[:, 6:10].sum().item(), 0)
        for key in ['z', 'pos', 'y', 'edge_index']:
            self.assertTrue(torch.equal(annotated[key], original[key]))
        self.assertTrue(torch.equal(annotated.x[:, 10], original.x[:, 10]))

    def test_benzene_aromaticity_and_edge_alignment(self):
        original, mol = reference_graph('c1ccccc1')
        graph = annotate_graph(original, mol)
        self.assertEqual(chemical_issues(mol), [])
        self.assertEqual(graph.x[:, 6].sum().item(), 6)
        self.assertEqual(graph.x[:, 8].sum().item(), 6)
        self.assertEqual(graph.edge_attr[:, 3].sum().item(), 12)
        for k, (u, v) in enumerate(graph.edge_index.t().tolist()):
            expected = 0 if 1 in [int(graph.z[u]), int(graph.z[v])] else 3
            self.assertEqual(graph.edge_attr[k].argmax().item(), expected)
        self.assertTrue(graph.is_undirected())

    def test_sanitization_success_does_not_imply_explicit_hydrogens(self):
        mol = Chem.MolFromSmiles('C')
        self.assertIn('unrepresented_hydrogens', chemical_issues(mol))

    def test_charge_radicals_and_fragments_are_explicit_rejections(self):
        self.assertIn('nonzero_net_formal_charge', chemical_issues(
            Chem.AddHs(Chem.MolFromSmiles('[NH4+]'))))
        self.assertIn('radical_electrons', chemical_issues(
            Chem.AddHs(Chem.MolFromSmiles('[CH3]'))))
        self.assertIn('disconnected', chemical_issues(
            Chem.AddHs(Chem.MolFromSmiles('C.C'))))

    def test_alignment_mismatches_fail_instead_of_reordering(self):
        original, mol = reference_graph('C')
        original.pos[0, 0] = 1
        with self.assertRaisesRegex(ValueError, 'coordinates differ'):
            annotate_graph(original, mol)
        original.pos.zero_()
        original.edge_index = original.edge_index[:, :-1]
        with self.assertRaisesRegex(ValueError, 'Connectivity mismatch'):
            annotate_graph(original, mol)


if __name__ == '__main__':
    unittest.main()
