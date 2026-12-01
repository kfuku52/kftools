"""Numerical precision, identifiers, and input ambiguity regressions."""

from types import MappingProxyType

import matplotlib
import numpy as np
import pandas as pd
import pytest
from ete4 import PhyloTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba

from kftools import kfexpression, kfog, kfphylo, kfplot, kfseq


@pytest.mark.parametrize(
    ("dtype", "values", "expected"),
    [
        ("UInt8", [10, 1], -9),
        ("uint8", [10, 1], -9),
        ("UInt64", [2**64 - 1, 0], -(2**64 - 1)),
        ("Int64", [-(2**63), 2**63 - 1], 2**64 - 1),
        ("int64", [2**53, 2**53 + 1], 1),
        ("Float64", [10, 1], -9),
    ],
)
def test_delta_preserves_exact_integer_differences(dtype, values, expected):
    # Older pandas/NumPy on Linux infer float64 from a list containing uint64
    # maxima. Construct typed values first so the fixture itself is lossless.
    typed_values = np.asarray(values, dtype=dtype.lower())
    data = pd.DataFrame({"branch_id": [0, 1], "parent": [-1, 0], "v": pd.Series(typed_values, dtype=dtype)})
    before = data.copy(deep=True)
    result = kfog.compute_delta(data, "v")
    assert pd.isna(result.loc[0, "delta_v"])
    assert result.loc[1, "delta_v"] == expected
    pd.testing.assert_frame_equal(data, before)
    pd.testing.assert_series_equal(result.v, data.v)


@pytest.mark.parametrize("dtype", ["UInt8", "Int64", "Float64"])
def test_delta_nullable_missing_values(dtype):
    data = pd.DataFrame({"branch_id": [0, 1, 2], "parent": [-1, 0, 1], "v": pd.Series([10, None, 1], dtype=dtype)})
    assert kfog.compute_delta(data, "v").delta_v.isna().all()


def test_tau_rejects_ambiguous_selected_columns():
    data = pd.DataFrame([[10, 10, 0]], columns=["a", "a", "b"])
    with pytest.raises(ValueError, match="duplicate column"):
        kfexpression.calc_tau(data, ["a", "b"], unlog2=False)
    np.testing.assert_array_equal(kfexpression.calc_tau(data, ["b"], unlog2=False), [0])


@pytest.mark.parametrize("internal_name", ["", "same"])
def test_species_mapping_ids_distinguish_internal_nodes(internal_name):
    species = PhyloTree(f"((A_x:1,B_x:1){internal_name}:1,C_x:2){internal_name};", parser=1)
    gene = PhyloTree("((A_x_g:1,B_x_g:1):1,C_x_g:2);", parser=1)
    species_before, gene_before = species.write(), gene.write()
    result = kfog.node_gene2species(gene, species, is_ultrametric=True).set_index("branch_id")
    reference = kfog.nwk2table(species.write(), attr="name").set_index("branch_id")
    assert set(result.spnode_coverage_id) == set(reference.index)
    assert result.spnode_coverage_id.tolist() == result.spnode_age_id.tolist()
    for branch_id in result.index:
        assert result.loc[branch_id, "spnode_coverage_id"] == branch_id
    assert species.write() == species_before and gene.write() == gene_before
    assert all(not hasattr(node, "branch_id") for node in species.traverse())


def test_species_mapping_ids_mark_missing_species():
    with pytest.warns(RuntimeWarning, match="missing"):
        result = kfog.node_gene2species("(A_x_g:1,B_x_g:1);", "(A_x:1,C_x:1);", is_ultrametric=True)
    assert result.spnode_coverage_id.isna().sum() == 2
    assert result.spnode_age_id.isna().sum() == 2
    assert str(result.spnode_coverage_id.dtype) == "Int64"


def ou_files(tmp_path, trait, regime_id=1):
    tree, regimes, means = (tmp_path / name for name in ["tree.nwk", "regimes.tsv", "means.tsv"])
    tree.write_text("(A:1,B:1)Root;")
    regimes.write_text(f"node_name\tregime\nRoot\t0\nA\t{regime_id}\nB\t\n")
    means.write_text(f"node_name\tparam\tregime\t{trait}\nRoot\tmu\t0\t1\nA\tmu\t{regime_id}\t3\nRoot\talpha\t\t1\n")
    return regimes, means, tree


@pytest.mark.parametrize("trait", ["complementarity", "complementarity_parent", "complementarity_sisters"])
def test_ou_rejects_derived_column_collisions(tmp_path, trait):
    with pytest.raises(ValueError, match="reserved OU statistic"):
        kfog.ou2table(*ou_files(tmp_path, trait))


@pytest.mark.parametrize("regime_id", [2**53 + 1, 2**63 - 1])
def test_regime_ids_are_lossless_with_missing_rows(tmp_path, regime_id):
    files = ou_files(tmp_path, "trait", regime_id)
    summary = kfog.regime2tree(files[1])
    assert summary["num_regime"] == regime_id + 1
    result = kfog.ou2table(*files)
    assert result.columns.is_unique
    assert result.loc[result.is_shift == 1, "regime"].iloc[0] == regime_id
    assert result.loc[result.is_shift == 1, "mu_trait"].iloc[0] == 3


@pytest.mark.parametrize("token", ["1.0", "1e0"])
def test_regime_integral_numeric_notation_remains_supported(tmp_path, token):
    files = ou_files(tmp_path, "trait", token)
    assert kfog.regime2tree(files[1])["num_regime"] == 2
    assert kfog.ou2table(*files).regime.max() == 1


@pytest.mark.parametrize("colors", ["red", MappingProxyType({"a": "red", "b": "blue"})])
def test_histogram_uses_string_and_mapping_colors(colors):
    data = pd.DataFrame({"v": [1, 2, 3, 4], "group": ["a", "a", "b", "b"]})
    ax = kfplot.hist_boxplot("v", "group", data, colors=colors)
    try:
        expected = ["red", "red"] if isinstance(colors, str) else ["red", "blue"]
        assert [patch.get_edgecolor() for patch in ax.patches] == [to_rgba(color, 0.9) for color in expected]
    finally:
        plt.close(ax.figure)


@pytest.mark.parametrize("scale", [1.0, 1e-309, 1e307])
def test_root_theta_is_invariant_to_branch_scale(scale):
    tree = PhyloTree(f"(A:{scale},B:{2 * scale});")
    thetas = {"A": [{"theta": 0.2}] * 3, "B": [{"theta": 0.8}] * 3}
    result = kfseq.weighted_mean_root_thetas(thetas, tree, "F3X4")
    np.testing.assert_allclose([row["theta"] for row in result], [0.4] * 3)


def test_internal_name_transfer_checks_single_tip_identity():
    with pytest.raises(ValueError, match="identical tips"):
        kfphylo.transfer_internal_node_names("A;", "B;")
    assert kfphylo.transfer_internal_node_names("A;", "A;").name == "A"


@pytest.mark.parametrize("hue_log", [False, True])
def test_density_scatter_excludes_out_of_range_points_before_binning(hue_log):
    ax = kfplot.density_scatter(
        [0, 1, 2, 1e308, -1e308, 0.5, 0.5],
        [0, 1, 0.5, 0.5, 0.5, 2, -1],
        plot_range=[0, 1, 0, 1],
        cor=False,
        cbar=False,
        hue_log=hue_log,
    )
    try:
        np.testing.assert_array_equal(ax.lines[0].get_xdata(), [0, 1])
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), [0, 1])
    finally:
        plt.close(ax.figure)


@pytest.mark.parametrize("operation", [kfphylo.get_tree_height, kfphylo.check_ultrametric])
@pytest.mark.parametrize("tree", ["((A:1e308,B:1e308):1e308,C:1e308);", "((A:1e308,B:1e308):1e308);"])
def test_tree_distance_overflow_is_rejected(operation, tree):
    with pytest.raises(ValueError, match="Root-to-tip distances must be finite"):
        operation(tree)


def test_binary_root_transfer_preserves_valid_lengths_and_names():
    target = "((A:1,C:1):2,B:8)Existing;"
    same_split = kfphylo.transfer_root(target, "(B:0,(A,C):0);")
    assert same_split.name == "Existing"
    assert same_split.children[0].name is None
    assert [child.dist for child in same_split.children] == [2, 8]
    huge = kfphylo.transfer_root("(A:1e308,B:1e308);", "(A:1e308,B:1e308);")
    assert [child.dist for child in huge.children] == [1e308, 1e308]
    with pytest.raises(ValueError, match="finite"):
        kfphylo.transfer_root("(A:1,B);", "(A:1,B:1);")


def test_tiny_expression_uses_same_scale_for_tau_and_shift_metrics(tmp_path):
    regimes, means, tree = ou_files(tmp_path, "trait")
    means.write_text("node_name\tparam\tregime\tleft\tright\nRoot\tmu\t0\t0\t1e-18\nA\tmu\t1\t1e-18\t0\n")
    result = kfog.ou2table(regimes, means, tree)
    assert (result.tau == 1).all()
    shifted = result.loc[result.is_shift == 1].iloc[0]
    assert shifted.mu_complementarity == shifted.mu_complementarity_parent == 1


def test_gamma_avoids_intermediate_overflow(tmp_path):
    data = tmp_path / "regimes.tsv"
    data.write_text("param\tregime\tx\nalpha\t\t1e308\nsigma2\t\t1e308\n")
    assert kfog.regime2tree(data)["gamma_x"] == 0.5


def test_delta_with_missing_numeric_text_preserves_integers_and_duplicate_index():
    data = pd.DataFrame(
        {"branch_id": [0, 1, 2], "parent": [-1, 0, 0], "v": [str(2**53 + 1), None, str(2**53 + 2)]}, index=[3, 3, 2]
    )
    result = kfog.compute_delta(data, "v")
    assert result.index.tolist() == [3, 3, 2]
    assert result.v.iloc[0] == 2**53 + 1
    assert result.delta_v.iloc[2] == 1


def test_tree_table_reads_ete_property():
    tree = PhyloTree("(A:1,B:1);")
    tree.add_prop("observation", 42)
    assert kfog.nwk2table(tree, attr="observation").observation.dropna().tolist() == [42]
