"""Exercise compressed inputs through the public readers."""

import bz2
import gzip
import zlib

import pandas as pd
import pytest

from kftools import kfog, kfphylo, kfseq


def write_gzip(path, text):
    path.write_bytes(gzip.compress(text.encode("utf-8")))
    return path


def test_newick_gzip_preserves_parser_and_inline_names(tmp_path):
    newick = "((A.gz:1,B:1)95:2,C:3);"
    path = write_gzip(tmp_path / "tree.nwk.gz", newick)
    assert kfphylo.get_tree_height(str(path)) == 3
    assert list(kfphylo.load_phylo_tree(path).leaf_names()) == ["A.gz", "B", "C"]
    pd.testing.assert_frame_equal(kfog.nwk2table(path, attr="support"), kfog.nwk2table(newick, attr="support"))


@pytest.mark.parametrize(("text", "message"), [("  \n", "Tree file is empty"), ("(A,", "Failed to parse tree file")])
def test_gzip_tree_content_errors_keep_file_context(tmp_path, text, message):
    path = write_gzip(tmp_path / "tree.nwk.gz", text)
    with pytest.raises(ValueError, match=message) as error:
        kfphylo.load_phylo_tree(str(path))
    assert str(path) in str(error.value)


def test_gzip_fasta_readers(tmp_path):
    path = write_gzip(tmp_path / "alignment.fa.gz", ">target description\r\natg\r\nATC\r\n>other\r\nA---TG\r\n")
    assert kfog.get_aln_stats(path) == {"num_site": 6, "num_seq": 2, "len_min": 3, "len_max": 6}
    frequencies = kfseq.alignment2nuc_freqs("target", str(path), "F3X4")
    assert frequencies[0]["A"] == frequencies[1]["T"] == 1
    assert frequencies[2]["G"] == frequencies[2]["C"] == 0.5
    with pytest.raises(ValueError, match="invalid nucleotides"):
        kfseq.alignment2nuc_freqs("other", path, "F3X4")


def test_gzip_reports(tmp_path):
    path = write_gzip(
        tmp_path / "notung.log.gz",
        "Number of optimal roots: 2 out of 10\nBest rooting score: 1.5, worst rooting score: 4\n"
        "- Duplications: 1,200\n- Losses: 3\n",
    )
    assert kfog.get_notung_root_stats(path) == {
        "ntg_num_opt_root": 2,
        "ntg_best_root_score": 1.5,
        "ntg_worst_root_score": 4,
    }
    assert kfog.get_notung_reconcil_stats(str(path)) == {"ntg_num_dup": 1200, "ntg_num_loss": 3}
    rooting = write_gzip(tmp_path / "root.log.gz", "root positions with rho peak: a b\nReturning the first MAD tree\n")
    assert kfog.get_root_stats(rooting) == {"rooting_method": "MAD", "num_rho_peak": 2}
    dating = write_gzip(tmp_path / "dating.txt.GZ", "méthode\r\n2\n")
    assert kfog.get_dating_method(dating) == "méthode2"


def test_dating_method_uses_only_the_final_suffix(tmp_path):
    path = tmp_path / "dating.gz.txt"
    path.write_text("method\n2\n")
    assert kfog.get_dating_method(path) == "method2"
    mislabeled = path.rename(tmp_path / "dating.txt.gz")
    with pytest.raises(ValueError, match="Failed to read file") as error:
        kfog.get_dating_method(mislabeled)
    assert isinstance(error.value.__cause__, gzip.BadGzipFile)


def test_gzip_ou_inputs_preserve_identifiers_missing_values_and_dtypes(tmp_path):
    regime_id = 2**53 + 1
    inputs = {
        "regimes.tsv": f"node_name\tregime\nNA\t{regime_id}\n004\tNULL\n",
        "means.tsv": (
            f"node_name\tparam\tregime\tx\nRoot\tmu\t0\t1\nNA\tmu\t{regime_id}\t3\n004\tmu\t{regime_id}\tNA\n"
        ),
        "tree.nwk": "(NA:1,004:1)Root;",
    }
    for name, text in inputs.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    plain = kfog.ou2table(*(tmp_path / name for name in inputs))
    compressed = kfog.ou2table(*(write_gzip(tmp_path / (name + ".gz"), text) for name, text in inputs.items()))
    pd.testing.assert_frame_equal(compressed, plain)
    assert compressed.loc[compressed["regime"] == regime_id, "mu_x"].tolist() == [3]


def test_gzip_leaf_table_decode_error_identifies_input(tmp_path):
    tree = write_gzip(tmp_path / "tree.nwk.gz", "(A,B);")
    regimes = write_gzip(tmp_path / "regimes.tsv.gz", "node_name\tregime\nA\t0\n")
    means = tmp_path / "means.tsv.gz"
    means.write_bytes(gzip.compress(b"node_name\tparam\tregime\tx\nA\tmu\t0\t\xff\n"))
    with pytest.raises(ValueError, match="Failed to read leaf_file as UTF-8 tab-separated text") as error:
        kfog.ou2table(regimes, str(means), tree)
    assert str(means) in str(error.value)
    assert isinstance(error.value.__cause__, UnicodeDecodeError)


@pytest.mark.parametrize(("suffix", "compress"), [(".gz", gzip.compress), (".bz2", bz2.compress)])
def test_regime_summary_retains_pandas_compression_and_na_inference(tmp_path, suffix, compress):
    path = tmp_path / ("params.tsv" + suffix)
    path.write_bytes(compress(b"param\tregime\tx\nalpha\tNA\t2\nsigma2\t\t4\nmu\t9007199254740993\t3\n"))
    assert kfog.regime2tree(path) == {"num_regime": 9007199254740994, "alpha_x": 2, "sigma2_x": 4, "gamma_x": 1}


@pytest.mark.parametrize(
    ("reader", "message"),
    [
        (kfphylo.load_phylo_tree, "Failed to read tree file"),
        (lambda path: kfseq.alignment2nuc_freqs("A", path, "F3X4"), "Failed to read alignment_file"),
        (kfog.get_aln_stats, "Failed to read file"),
        (kfog.get_notung_root_stats, "Failed to read file"),
        (kfog.get_notung_reconcil_stats, "Failed to read file"),
        (kfog.get_root_stats, "Failed to read file"),
        (kfog.get_dating_method, "Failed to read file"),
        (lambda path: kfog.ou2table(path, path, path), "Failed to read regime_file as UTF-8 tab-separated text"),
        (kfog.regime2tree, "Failed to read file as UTF-8 tab-separated text"),
    ],
)
def test_truncated_gzip_reports_reader_and_path(tmp_path, reader, message):
    path = tmp_path / "truncated.gz"
    path.write_bytes(gzip.compress(b">A\nATG\n")[:-4])
    with pytest.raises(ValueError, match=message) as error:
        reader(path)
    assert str(path) in str(error.value)
    assert isinstance(error.value.__cause__, EOFError)


def test_corrupt_gzip_tree_is_a_read_error(tmp_path):
    path = tmp_path / "tree.nwk.gz"
    stream = bytearray(gzip.compress(b"(A,B);"))
    stream[10] |= 6  # Reserved DEFLATE block type.
    path.write_bytes(stream)
    with pytest.raises(ValueError, match="Failed to read tree file") as error:
        kfphylo.load_phylo_tree(str(path))
    assert isinstance(error.value.__cause__, zlib.error)
