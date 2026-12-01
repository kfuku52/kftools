import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import ete4
import matplotlib
import numpy as np

matplotlib.use("Agg")

from kftools import kfog, kfphylo


class TestKFPhylo(unittest.TestCase):
    def test_kfphylo(self):
        tree = ete4.PhyloTree("((A:1,B:1):2,C:3);", parser=1)
        out = kfphylo.add_numerical_node_labels(tree)
        labels = [node.branch_id for node in out.traverse()]
        self.assertEqual(len(labels), len(set(labels)))
        self.assertTrue(kfphylo.check_ultrametric(tree))
        self.assertTrue(kfphylo.check_ultrametric("((A:1,B:1):2,C:3);"))
        self.assertAlmostEqual(kfphylo.get_tree_height("((A:1,B:1):2,C:3);"), 3.0)
        self.assertAlmostEqual(kfphylo.get_tree_height("(A:1,B:5);"), 5.0)
        with self.assertRaisesRegex(ValueError, "finite numeric values"):
            kfphylo.get_tree_height("(A,B);")
        inf_height_tree = ete4.PhyloTree("(A:1,B:1);", parser=1)
        inf_height_tree.children[0].dist = np.inf
        with self.assertRaisesRegex(ValueError, "finite numeric values"):
            kfphylo.get_tree_height(inf_height_tree)
        neg_height_tree = ete4.PhyloTree("(A:1,B:1);", parser=1)
        neg_height_tree.children[0].dist = -0.1
        with self.assertRaisesRegex(ValueError, "must be non-negative"):
            kfphylo.get_tree_height(neg_height_tree)
        named_tree = kfphylo.fill_internal_node_names("((A:1,B:1):2,C:3);")
        self.assertTrue(all(node.name != "" for node in named_tree.traverse() if (not node.is_leaf)))
        none_named_tree = ete4.PhyloTree("((A:1,B:1):2,C:3);", parser=1)
        for node in none_named_tree.traverse():
            if not node.is_leaf:
                node.name = None
        filled_none_named_tree = kfphylo.fill_internal_node_names(none_named_tree)
        self.assertTrue(all(node.name is not None for node in filled_none_named_tree.traverse() if (not node.is_leaf)))
        self.assertTrue(
            all(str(node.name).strip() != "" for node in filled_none_named_tree.traverse() if (not node.is_leaf))
        )

    def test_kfphylo_check_ultrametric_zero_length(self):
        tree = ete4.PhyloTree("(A:0,B:0,C:0);", parser=1)
        self.assertTrue(kfphylo.check_ultrametric(tree))
        with self.assertRaisesRegex(ValueError, "finite numeric value"):
            kfphylo.check_ultrametric(tree, tol="bad")
        with self.assertRaisesRegex(ValueError, "finite numeric value"):
            kfphylo.check_ultrametric(tree, tol=np.nan)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            kfphylo.check_ultrametric(tree, tol=-1)
        bad_tree_inf = ete4.PhyloTree("(A:1,B:1);", parser=1)
        bad_tree_inf.children[0].dist = np.inf
        with self.assertRaisesRegex(ValueError, "finite numeric values"):
            kfphylo.check_ultrametric(bad_tree_inf)
        bad_tree_neg = ete4.PhyloTree("(A:1,B:1);", parser=1)
        bad_tree_neg.children[0].dist = -0.1
        with self.assertRaisesRegex(ValueError, "non-negative"):
            kfphylo.check_ultrametric(bad_tree_neg)

    def test_kfphylo_branch_id_is_csubst_compatible(self):
        tree = kfphylo.add_numerical_node_labels("(C:3,(B:1,A:1)AB:2)Root;")
        assert {node.name: node.branch_id for node in tree.traverse()} == {
            "A": 0,
            "B": 1,
            "AB": 2,
            "C": 3,
            "Root": 4,
        }
        # A star has leaf IDs 0..64 and root ID 65. The last leaf exercises
        # signatures beyond a 64-bit integer without copying the algorithm.
        names = [f"L{i:02}" for i in range(65)]
        star = kfphylo.add_numerical_node_labels("(" + ",".join(reversed(names)) + ")Root;")
        assert {node.name: node.branch_id for node in star.leaves()} == dict(zip(names, range(65), strict=True))
        assert star.branch_id == 65
        dup_leaf_tree = ete4.PhyloTree("((A:1,A:1):1,B:1);", parser=1)
        with self.assertRaisesRegex(ValueError, "must be unique"):
            kfphylo.add_numerical_node_labels(dup_leaf_tree)
        unnamed_leaf_tree = ete4.PhyloTree("(A:1,:1);", parser=1)
        with self.assertRaisesRegex(ValueError, "must be non-empty strings"):
            kfphylo.add_numerical_node_labels(unnamed_leaf_tree)

    def test_kfphylo_load_phylo_tree(self):
        class BadPath(os.PathLike):
            def __fspath__(self):
                return 1

        newick = "((A:1,B:1):2,C:3);"
        tree_from_newick = kfphylo.load_phylo_tree(newick, parser=1)
        self.assertEqual(set(tree_from_newick.leaf_names()), {"A", "B", "C"})
        with tempfile.NamedTemporaryFile("w", delete=False) as tmp:
            tree_path = Path(tmp.name)
            tmp.write(newick)
        try:
            tree_from_path = kfphylo.load_phylo_tree(tree_path, parser=1)
            self.assertEqual(set(tree_from_path.leaf_names()), {"A", "B", "C"})
        finally:
            os.unlink(tree_path)
        with tempfile.NamedTemporaryFile("w", delete=False) as tmp:
            empty_tree_path = Path(tmp.name)
        try:
            with self.assertRaisesRegex(ValueError, "empty"):
                kfphylo.load_phylo_tree(empty_tree_path, parser=1)
        finally:
            os.unlink(empty_tree_path)
        with tempfile.NamedTemporaryFile("wb", delete=False) as tmp:
            invalid_utf8_tree_path = Path(tmp.name)
            tmp.write(b"\xff\xfe\xfd")
        try:
            with self.assertRaisesRegex(ValueError, "Failed to read tree file"):
                kfphylo.load_phylo_tree(invalid_utf8_tree_path, parser=1)
        finally:
            os.unlink(invalid_utf8_tree_path)
        with self.assertRaises(ValueError):
            kfphylo.load_phylo_tree(None, parser=1)
        with self.assertRaises(ValueError):
            kfphylo.load_phylo_tree("   ", parser=1)
        with self.assertRaisesRegex(ValueError, "neither a readable tree file path nor a valid Newick string"):
            kfphylo.load_phylo_tree("not_newick", parser=1)
        with self.assertRaises(TypeError):
            kfphylo.load_phylo_tree(123, parser=1)
        with self.assertRaisesRegex(TypeError, "Newick string, path"):
            kfphylo.load_phylo_tree(BadPath(), parser=1)
        with self.assertRaisesRegex(ValueError, "not a file"):
            kfphylo.load_phylo_tree(Path("."), parser=1)

    def test_kfphylo_transfer_root(self):
        tree_from = ete4.PhyloTree("((A:1,B:1):2,(C:1,D:1):2);", parser=1)
        tree_to = ete4.PhyloTree("(A:1,(B:1,(C:1,D:1):2):2);", parser=1)
        out = kfphylo.transfer_root(tree_to=tree_to, tree_from=tree_from)
        self.assertEqual(set(out.leaf_names()), set(tree_from.leaf_names()))
        self.assertEqual(len(out.get_children()), 2)
        tree_from_inf = ete4.PhyloTree("((A:1,B:1):2,(C:1,D:1):2);", parser=1)
        tree_to_inf = ete4.PhyloTree("(A:1,(B:1,(C:1,D:1):2):2);", parser=1)
        tree_from_inf.children[0].dist = np.inf
        with self.assertRaisesRegex(ValueError, "tree_from root child branch lengths must be finite numeric values"):
            kfphylo.transfer_root(tree_to=tree_to_inf, tree_from=tree_from_inf)
        tree_from_none = ete4.PhyloTree("((A,B),(C,D));", parser=1)
        tree_to_none = ete4.PhyloTree("(A:1,(B:1,(C:1,D:1):2):2);", parser=1)
        with self.assertRaisesRegex(ValueError, "tree_from root child branch lengths must be finite numeric values"):
            kfphylo.transfer_root(tree_to=tree_to_none, tree_from=tree_from_none)
        with self.assertRaisesRegex(ValueError, "tree_from leaf names must be non-empty strings"):
            kfphylo.transfer_root(
                tree_to="(A:1,(B:1,C:2):1);",
                tree_from="((:1,B:1):1,C:2);",
            )
        with self.assertRaisesRegex(ValueError, "tree_from leaf names must be unique"):
            kfphylo.transfer_root(
                tree_to="(A:1,(B:1,C:2):1);",
                tree_from="((A:1,A:1):1,C:2);",
            )

    def test_kfphylo_transfer_root_handles_tree_to_root_distance(self):
        tree_to = ete4.PhyloTree("(S2:0.1,(S3:1,(S1:2,S0:0.1):1):0.1):2;", parser=1)
        tree_from = ete4.PhyloTree("(S0:2,(S3:1,S2:1,S1:2):2):0.1;", parser=1)
        out = kfphylo.transfer_root(tree_to=tree_to, tree_from=tree_from)
        self.assertEqual(set(out.leaf_names()), {"S0", "S1", "S2", "S3"})
        self.assertEqual(len(out.get_children()), 2)
        self.assertEqual(float(out.dist), 0.0)

    def test_kfphylo_transfer_root_rejects_non_finite_tree_to_root_distance(self):
        tree_to = ete4.PhyloTree("(A:1,(B:1,(C:1,D:1):2):2);", parser=1)
        tree_from = ete4.PhyloTree("((A:1,B:1):2,(C:1,D:1):2);", parser=1)
        tree_to.dist = np.inf
        with self.assertRaisesRegex(ValueError, "tree_to root branch length must be a finite numeric value"):
            kfphylo.transfer_root(tree_to=tree_to, tree_from=tree_from)

    def test_kfphylo_transfer_root_accepts_trifurcating_source_root(self):
        tree_from = "(A:1,B:1,C:1);"
        tree_to = "((A:1,B:1):1,C:2);"
        out = kfphylo.transfer_root(tree_to=tree_to, tree_from=tree_from)
        self.assertEqual(len(out.children), 3)
        self.assertEqual(
            {frozenset(child.leaf_names()) for child in out.children}, {frozenset({name}) for name in "ABC"}
        )

    def test_kfphylo_transfer_root_accepts_multifurcating_tree_to_root(self):
        tree_from = ete4.PhyloTree("((A:1,B:1):2,(C:1,D:1):2);", parser=1)
        tree_to = ete4.PhyloTree("(A:1,B:1,(C:1,D:1):2);", parser=1)
        out = kfphylo.transfer_root(tree_to=tree_to, tree_from=tree_from)
        self.assertEqual(set(out.leaf_names()), set(tree_from.leaf_names()))
        self.assertEqual(len(out.get_children()), 2)

    def test_kfphylo_transfer_root_raises_on_incompatible_split(self):
        tree_from = ete4.PhyloTree("((A:1,B:1):2,(C:1,D:1):2);", parser=1)
        tree_to = ete4.PhyloTree("(A:1,C:1,(B:1,D:1):2);", parser=1)
        tree_to.dist = 5.0
        with self.assertRaisesRegex(ValueError, "root split"):
            kfphylo.transfer_root(tree_to=tree_to, tree_from=tree_from)
        self.assertEqual(float(tree_to.dist), 5.0)

    def test_kfphylo_transfer_root_raises_on_tip_mismatch(self):
        tree_from = ete4.PhyloTree("((A:1,B:1):2,(C:1,D:1):2);", parser=1)
        tree_to = ete4.PhyloTree("((A:1,B:1):2,(C:1,E:1):2);", parser=1)
        with self.assertRaisesRegex(ValueError, "identical tips"):
            kfphylo.transfer_root(tree_to=tree_to, tree_from=tree_from)

    def test_kfphylo_transfer_internal_node_names_requires_same_topology(self):
        tree_from = "((A:1,B:1):2,(C:1,D:1):2);"
        tree_to = "((A:1,C:1):2,(B:1,D:1):2);"
        with self.assertRaisesRegex(ValueError, "topologies are different"):
            kfphylo.transfer_internal_node_names(tree_to=tree_to, tree_from=tree_from)
        with self.assertRaisesRegex(ValueError, "must be unique"):
            kfphylo.transfer_internal_node_names(
                tree_to="((A:1,B:1):2,(C:1,D:1):2);",
                tree_from="((A:1,A:1):2,(C:1,D:1):2);",
            )

    def test_kfphylo_taxonomic_annotation_validates_leaf_names(self):
        tree = ete4.PhyloTree("(A:1,B_c:1);", parser=1)
        with self.assertRaisesRegex(ValueError, "genus and species"):
            kfphylo.taxonomic_annotation(tree)
        tree_none_leaf = ete4.PhyloTree("(A_b:1,C_d:1);", parser=1)
        tree_none_leaf.children[0].name = None
        with self.assertRaisesRegex(ValueError, "non-empty string"):
            kfphylo.taxonomic_annotation(tree_none_leaf)

    def test_kfphylo_taxonomic_annotation_handles_ncbi_failures(self):
        class DummyNcbiGetTranslatorFailure:
            def get_name_translator(self, names):
                raise RuntimeError("boom")

        class DummyNcbiAnnotateFailure:
            def get_name_translator(self, names):
                return {"Homo sapiens": [9606], "Mus musculus": [10090]}

            def annotate_tree(self, tree, taxid_attr="taxid"):
                raise RuntimeError("boom")

        tree = ete4.PhyloTree("(Homo_sapiens:1,Mus_musculus:1);", parser=1)
        with (
            mock.patch("kftools.kfphylo.ete4.NCBITaxa", side_effect=RuntimeError("boom")),
            self.assertRaisesRegex(ValueError, "Failed to initialize NCBITaxa database"),
        ):
            kfphylo.taxonomic_annotation(tree)
        with (
            mock.patch("kftools.kfphylo.ete4.NCBITaxa", return_value=DummyNcbiGetTranslatorFailure()),
            self.assertRaisesRegex(ValueError, "Failed to query scientific names in NCBITaxa"),
        ):
            kfphylo.taxonomic_annotation(tree)
        with (
            mock.patch("kftools.kfphylo.ete4.NCBITaxa", return_value=DummyNcbiAnnotateFailure()),
            self.assertRaisesRegex(ValueError, "Failed to annotate tree with NCBI taxonomy"),
        ):
            kfphylo.taxonomic_annotation(tree)

    def test_kfphylo_taxonomic_annotation_uses_species_parser_without_rewriting_labels(self):
        database = sqlite3.connect(":memory:")
        self.addCleanup(database.close)
        database.executescript("""
            CREATE TABLE species (taxid INTEGER, spname TEXT COLLATE NOCASE, track TEXT, rank TEXT, common TEXT);
            CREATE TABLE merged (taxid_old INTEGER, taxid_new INTEGER);
            INSERT INTO species VALUES (1, 'root', '1', 'root', ''), (2812, 'Amoeba', '2812,1', 'genus', ''),
                (5786, 'Dictyostelium discoideum', '5786,1', 'species', '');
        """)
        ncbi = object.__new__(ete4.NCBITaxa)
        ncbi.db = database
        out = ete4.PhyloTree("(Dictyostelium_cf_discoideum|gene1:1,Amoeba_sp_JDSRuffled|gene2:1);", parser=1)
        kfog.get_misc_node_statistics(out)
        with mock.patch("kftools.kfphylo.ete4.NCBITaxa", return_value=ncbi):
            table = kfog.get_misc_node_statistics(out, tax_annot=True, species_parser="taxonomic")
            self.assertEqual(set(table["taxid"]), {1, 2812, 5786})
            self.assertEqual(out.sci_name, "root")
            self.assertEqual(out.taxid, out.props["taxid"])
        self.assertEqual(
            [leaf.name for leaf in out.leaves()],
            ["Dictyostelium_cf_discoideum|gene1", "Amoeba_sp_JDSRuffled|gene2"],
        )
        self.assertEqual(
            [leaf.sci_name for leaf in out.leaves()],
            ["Dictyostelium cf. discoideum", "Amoeba sp. JDSRuffled"],
        )
        self.assertEqual(
            [leaf.taxonomy_query for leaf in out.leaves()],
            ["Dictyostelium discoideum", "Amoeba"],
        )
