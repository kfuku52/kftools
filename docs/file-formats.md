# Input file formats

File-reading APIs accept text paths or `pathlib.Path`, not open file handles.
Tree APIs also accept Newick strings unless stated otherwise; see
[tree input semantics](data-semantics.md#trees-labels-and-mutation).

Pass a path ending in `.gz` to read gzip-compressed UTF-8 text directly.
This works for Newick, FASTA, TSV, Notung and other logs, and dating-method
files. You can mix plain and compressed files in one call. IQ-TREE ModelFinder
checkpoints always require gzip, regardless of the filename.

## OU node tables

`kfog.ou2table(regime_file, leaf_file, input_tree_file)` requires **three existing
files**. Its tree argument is a path, not inline Newick. The tree uses ETE parser
1, so internal labels are names. Non-empty node names must be unique, and every
node named in a regime assignment must exist in the tree.

The first two files are tab-separated tables with headers:

| File | Required columns | Meaning |
| --- | --- | --- |
| `regime_file` | `node_name`, `regime` | Explicit regime assignments; other nodes inherit their parent's regime |
| `leaf_file` | `node_name`, `param`, `regime`, at least one trait column | Trait estimates per regime; every additional column is treated as a trait |

Regime IDs are non-negative int64 integers; missing IDs are permitted in table
rows. IDs are parsed without floating-point rounding, including values above
`2**53`. Integral decimal/scientific notation such as `1.0` and `1e0` is accepted.
An unassigned root starts in regime 0. Rows with an assigned regime need a
non-empty `node_name` in `regime_file`. Conflicting assignments to the same node
are rejected. `ou2table` reads `node_name` and `param` as text, preserving names
such as `004` and `NA`.

For trait means, `param="expectations"` is accepted as an alias for `"mu"`.
Identical rows of regime/trait means are deduplicated, and remaining values are
averaged by regime, ignoring missing values per trait. Every regime used by the
tree needs a finite mean for every trait. Trait columns must otherwise be
numeric or missing.
Trait names `complementarity`, `complementarity_parent`, and
`complementarity_sisters` are rejected because their `mu_` columns would collide
with derived statistics.

The derived expression statistics assume that mu values are on the
`log2(expression + 1)` scale. `mu_<trait>` retains that scale. Tau and
complementarity use `max(2**mu - 1, 0)`; `delta_maxmu` compares the maxima of mu
on the original log scale. There is no option to select raw-expression mu.

`delta_tau` is child-minus-parent tau, with NaN at the root. A node is a shift
when its regime differs from its parent's; the root is not a shift. On shift
rows, `sister_branch_ids`, `delta_maxmu_sisters`, and
`mu_complementarity_sisters` are aligned tuples sorted by sister branch ID.
`delta_maxmu_parent` and `mu_complementarity_parent` compare with the parent.
Each `delta_maxmu` comparison is the node's maximum mu minus the comparison
node's maximum mu; positive values mean a larger maximum at the focal node.
Legacy scalar `delta_maxmu` and `mu_complementarity` refer to the sister and are
populated only when exactly one sister exists. Non-shift rows have empty sister
tuples and NaN comparison metrics. `num_child_shift` counts immediate shifted
children for internal nodes and is NaN for leaves.

This example reads a compressed tree and two plain TSV files, then checks a
shift from regime 0 to 1.

```python
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from kftools.kfog import ou2table

with TemporaryDirectory() as temporary:
    directory = Path(temporary)
    tree_file = directory / "tree.nwk.gz"
    regime_file = directory / "regimes.tsv"
    leaf_file = directory / "means.tsv"
    tree_file.write_bytes(gzip.compress(b"(A:1,B:1)Root;"))
    regime_file.write_text("node_name\tregime\nRoot\t0\nA\t1\n", encoding="utf-8")
    leaf_file.write_text(
        "node_name\tparam\tregime\tleaf\troot\nRoot\tmu\t0\t1\t1\nA\tmu\t1\t3\t1\n",
        encoding="utf-8",
    )
    nodes = ou2table(regime_file, leaf_file, tree_file)

assert nodes.shape == (3, 15)
assert nodes["branch_id"].is_unique
assert {"mu_leaf", "mu_root", "delta_tau", "sister_branch_ids"} <= set(nodes.columns)
shift = nodes.loc[nodes["is_shift"] == 1].iloc[0]
assert shift["regime"] == 1
np.testing.assert_allclose(shift["tau"], 6 / 7)
np.testing.assert_allclose(shift["mu_complementarity_parent"], 3 / 7)
```

The returned table has one row per node, including the root. It contains
`branch_id`, not node names; join to `nwk2table` using the same tree when labels
are needed. No result file is written by `ou2table`, and the example removes
its three temporary input files on leaving the `with` block.

## OU parameter summaries

Despite its name, `kfog.regime2tree(file)` returns a **dictionary**, not an ETE
tree. It reads a tab-separated table with `param`, `regime`, and trait columns;
an optional `node_name` column is excluded from traits. Rows with missing regime
IDs supply global parameters under keys such as `alpha_leaf` and `sigma2_leaf`.
Conflicting rows for the same parameter are rejected. Each parameter/trait pair
must produce a unique output key. For example, `(a_b, c)` and `(a, b_c)` both
produce `a_b_c` and raise `ValueError`. The same check applies when an input
field would overwrite a computed `gamma_<trait>`.

When both `alpha` and `sigma2` are present, it adds
`gamma_<trait> = sigma2_<trait> / (2 * alpha_<trait>)`, requiring finite numeric
values and non-zero alpha. `num_regime` is **maximum regime ID plus one**, or
zero when all IDs are missing; it is not a count of distinct IDs for sparse
numbering. This reader uses pandas' normal compression and missing-value
inference. `ou2table` preserves text identifiers.

## FASTA

`kfog.get_aln_stats` reads FASTA. All sequences must have the same
gapped length. It returns `num_site`, `num_seq`, `len_max`, and `len_min`; only
`-` is excluded when counting ungapped lengths. `num_site` counts alignment
columns (including gaps), `num_seq` counts FASTA records, and `len_min`/`len_max`
are the smallest/largest ungapped character counts, not necessarily codon counts.
An empty file returns zeros.
It counts characters rather than validating a nucleotide alphabet.

`kfseq.alignment2nuc_freqs` reads one named sequence from FASTA. A
name may match the entire header or its first whitespace-separated identifier;
multiple matching headers are rejected. F3X4 requires at least one complete
codon, length divisible by three, and A/T/C/G only (case-insensitive). Gaps,
ambiguity codes such as `N`, and RNA `U` are rejected. Only the selected sequence
is checked; this function does not validate alignment lengths of other records.
F1X4 is not implemented here.

## IQ-TREE and other logs

`kfog.get_iqtree_model_stats` reads a **gzip-compressed ModelFinder checkpoint**,
normally `*.model.gz`, containing `best_model_AIC:`, `best_model_AICc:`, and
`best_model_BIC:` records. The key must occupy the field before the first colon. Spaces, tabs,
and line endings around the model name are stripped. It returns the names as `iqtree_best_AIC`,
`iqtree_best_AICc`, and `iqtree_best_BIC`. It does not parse the ordinary `.log`
or `.iqtree` report, and simply gzipping those reports does not convert their
contents to the expected format. Absent keys are omitted from the result. For
checkpoint generation, see the [IQ-TREE command reference](https://iqtree.github.io/doc/Command-Reference#automatic-model-selection).

The remaining readers accept plain text and gzip files.

| Function | Recognized content / output |
| --- | --- |
| `get_notung_root_stats` | `Number of optimal roots`, `Best rooting score`, and `worst rooting score` → `ntg_num_opt_root`, `ntg_best_root_score`, `ntg_worst_root_score` |
| `get_notung_reconcil_stats` | Notung duplication, co-divergence, transfer, loss, and polytomy counts → `ntg_num_dup`, `ntg_num_codiv`, `ntg_num_transfer`, `ntg_num_loss`, `ntg_num_polytomy` |
| `get_root_stats` | `Returning the ... tree` and `root positions with rho peak:` → `rooting_method`, `num_rho_peak` |
| `get_dating_method` | File contents with newline characters removed, without validating the method name |

The dictionary log readers return only recognized fields; an empty dictionary
does not certify a valid or successful upstream run. Check that required output
keys exist. Read errors, including truncated gzip streams, raise `ValueError`.
