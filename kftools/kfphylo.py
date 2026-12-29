import logging
import os
import stat
import warnings
from collections import Counter
from fractions import Fraction
from itertools import islice
from pathlib import Path
from typing import Any

import ete4
import numpy as np

from . import _text
from ._tree import copy_tree
from ._typing import TreeSource
from ._validation import validate_boolean_flag
from .kfspecies import SpeciesParser, parse_species_label

logger = logging.getLogger(__name__)


def _load_tree_or_value_error(tree_source, parser=1, argument_name="tree_source"):
    try:
        return load_phylo_tree(tree_source, parser=parser)
    except TypeError as exc:
        raise ValueError(f"{argument_name} must be a Newick string, path, or ete4.PhyloTree instance") from exc


def _read_newick_source(tree_source):
    is_path = isinstance(tree_source, os.PathLike)
    if is_path:
        try:
            tree_source = os.fspath(tree_source)
        except TypeError as exc:
            raise TypeError("tree_source must be a Newick string, path, or ete4.PhyloTree instance") from exc
    if not isinstance(tree_source, str):
        raise TypeError("tree_source must be a Newick string, path, or ete4.PhyloTree instance")
    if tree_source.strip() == "":
        raise ValueError("tree_source must not be an empty string")
    # Newick strings can far exceed filesystem component/path length limits.
    # An explicit Path always means a file, even if its name contains Newick.
    if not is_path and tree_source.rstrip().endswith(";"):
        return tree_source, None
    return _read_tree_path(tree_source, is_path)


def _read_tree_path(tree_source, is_path):
    tree_path = Path(tree_source)
    try:
        if not stat.S_ISREG(tree_path.stat().st_mode):
            raise ValueError(f"Tree path exists but is not a file: {tree_path}")
        newick = _text.read_text(tree_path)
    except FileNotFoundError as exc:
        if not is_path:
            return tree_source, None
        raise ValueError(f"Failed to read tree file: {tree_path}") from exc
    except IsADirectoryError as exc:
        raise ValueError(f"Tree path exists but is not a file: {tree_path}") from exc
    except _text.READ_ERRORS as exc:
        raise ValueError(f"Failed to read tree file: {tree_path}") from exc
    if newick.strip() == "":
        raise ValueError(f"Tree file is empty: {tree_path}")
    return newick, tree_path


def load_phylo_tree(tree_source: TreeSource, parser: int = 1) -> ete4.PhyloTree:
    """Read Newick from a string, plain file, or gzip (.gz) file.

    The default ETE parser (1) treats internal labels as names.
    A supplied PhyloTree is returned unchanged, without copying or validation.
    Strings ending in ``;`` are Newick; use Path for a filename ending in ``;``.
    Unsupported input types raise TypeError; read/parse failures raise ValueError.
    """
    if isinstance(tree_source, ete4.PhyloTree):
        return tree_source
    if tree_source is None:
        raise ValueError("tree_source must not be None")
    newick, tree_path = _read_newick_source(tree_source)
    try:
        return ete4.PhyloTree(newick, parser=parser)
    except Exception as exc:
        if tree_path is not None:
            raise ValueError(f"Failed to parse tree file as Newick: {tree_path}") from exc
        raise ValueError("tree_source is neither a readable tree file path nor a valid Newick string") from exc


def get_tree_height(tree_file: TreeSource) -> float:
    """Return the maximum root-to-tip branch length in a phylogenetic tree."""
    tree = _load_tree_or_value_error(tree_file, parser=1, argument_name="tree_file")
    _, height, _, _ = _root_to_tip_extrema(tree)
    return height


def _display_clade_signatures(signatures):
    return [sorted(signature) for signature in sorted(signatures, key=lambda value: (len(value), sorted(value)))]


def _internal_nodes_by_clade(signatures):
    nodes_by_clade: dict[int, list[Any]] = {}
    # The signature dictionary is built in postorder, including at unary nodes.
    for node, signature in signatures.items():
        if not node.is_leaf:
            nodes_by_clade.setdefault(signature, []).append(node)
    return nodes_by_clade


def _clade_differences(left, right):
    return _display_clade_signatures([list(left[key][0].leaf_names()) for key in left.keys() - right.keys()])


def transfer_internal_node_names(tree_to: TreeSource, tree_from: TreeSource) -> ete4.PhyloTree:
    """Return a copy of ``tree_to`` with matching clade names from ``tree_from``.

    Both inputs are left unchanged and must contain identical leaf sets and
    rooted clade signatures.  Arbitrary internal node degrees are supported.
    """
    tree_to = copy_tree(_load_tree_or_value_error(tree_to, parser=1, argument_name="tree_to"))
    tree_from = _load_tree_or_value_error(tree_from, parser=1, argument_name="tree_from")
    leaf_names = _validate_identical_tip_sets(tree_to, tree_from)
    leaf_bits = {name: 1 << i for i, name in enumerate(sorted(leaf_names))}
    to_signatures = _clade_signatures(tree_to, leaf_bits)
    _rank_branches(tree_to, to_signatures)
    to_by_clade = _internal_nodes_by_clade(to_signatures)
    from_by_clade = _internal_nodes_by_clade(_clade_signatures(tree_from, leaf_bits))
    mismatches = [
        {"clade": sorted(nodes[0].leaf_names()), "tree_to": len(nodes), "tree_from": len(from_by_clade[clade])}
        for clade, nodes in to_by_clade.items()
        if clade in from_by_clade and len(nodes) != len(from_by_clade[clade])
    ]
    if mismatches or to_by_clade.keys() != from_by_clade.keys():
        raise ValueError(
            "tree topologies are different; "
            f"missing_in_tree_to={_clade_differences(from_by_clade, to_by_clade)}, "
            f"extra_in_tree_to={_clade_differences(to_by_clade, from_by_clade)}, "
            f"clade_multiplicity_mismatches={mismatches}"
        )
    for clade, to_nodes in to_by_clade.items():
        for node_to, node_from in zip(to_nodes, from_by_clade[clade], strict=True):
            if node_from.name is not None:
                node_to.name = node_from.name
    return tree_to


def fill_internal_node_names(tree: TreeSource) -> ete4.PhyloTree:
    """Assign unused n1, n2, ... names to unnamed internal nodes in place.

    Names follow ETE traversal order, not descendant clades, so child reordering
    can change the assigned names. Existing non-empty names are preserved.
    """
    tree = _load_tree_or_value_error(tree, parser=1, argument_name="tree")
    used_names = {node.name for node in tree.traverse() if isinstance(node.name, str) and node.name.strip() != ""}
    counter = 1
    for node in tree.traverse():
        node_name = node.name
        has_missing_name = (node_name is None) or (isinstance(node_name, str) and (node_name.strip() == ""))
        if (not node.is_leaf) and has_missing_name:
            candidate_name = f"n{counter}"
            while candidate_name in used_names:
                counter += 1
                candidate_name = f"n{counter}"
            node.name = candidate_name
            used_names.add(candidate_name)
            counter += 1
    return tree


def add_numerical_node_labels(tree: TreeSource) -> ete4.PhyloTree:
    """Assign deterministic `branch_id` values in a CSUBST-compatible manner.

    The ranking algorithm intentionally mirrors CSUBST's branch-ID assignment
    so that identical labelled, rooted topologies receive the same ranks as
    CSUBST's ``numerical_label`` values. Leaf names must be unique and non-empty.
    A supplied tree is modified in place, overwriting existing branch IDs.
    """
    tree = _load_tree_or_value_error(tree, parser=1, argument_name="tree")
    leaf_names = _unique_leaf_names(tree, "Tree")
    leaf_bits = {name: 1 << i for i, name in enumerate(sorted(leaf_names))}
    _rank_branches(tree, _clade_signatures(tree, leaf_bits))
    return tree


def _clade_signatures(tree, leaf_bits):
    signatures: dict[ete4.PhyloTree, int] = {}
    for node in tree.traverse(strategy="postorder"):
        signatures[node] = leaf_bits[node.name] if node.is_leaf else sum(signatures[child] for child in node.children)
    return signatures


def _rank_branches(tree, signatures):
    # Stable sorting retains traversal order for repeated signatures at unary nodes.
    for rank, node in enumerate(sorted(tree.traverse(), key=signatures.__getitem__)):
        node.branch_id = rank


def _unique_leaf_names(tree, tree_name):
    counts = Counter(tree.leaf_names())
    if any(not isinstance(name, str) or not name.strip() for name in counts):
        raise ValueError(f"{tree_name} leaf names must be non-empty strings")
    duplicates = sorted(name for name, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"{tree_name} leaf names must be unique: {duplicates}")
    return counts.keys()


def _validate_identical_tip_sets(tree_to, tree_from):
    leaf_names_to = _unique_leaf_names(tree_to, "tree_to")
    leaf_names_from = _unique_leaf_names(tree_from, "tree_from")
    if leaf_names_to != leaf_names_from:
        raise ValueError(
            "tree_to and tree_from must have identical tips. "
            f"missing_in_tree_to={sorted(leaf_names_from - leaf_names_to)}, "
            f"extra_in_tree_to={sorted(leaf_names_to - leaf_names_from)}"
        )
    return leaf_names_to


def _reroot_to_split(tree, split_leafsets, verbose):
    leaves = {leaf.name: leaf for leaf in tree.leaves()}
    for leafset in sorted(split_leafsets, key=len):
        members = [leaves[name] for name in leafset]
        node = members[0] if len(members) == 1 else tree.common_ancestor(members)
        if frozenset(node.leaf_names()) != leafset:
            continue
        if verbose:
            logger.info("outgroups: %s", sorted(leafset))
        if node.up is not tree or len(tree.children) != 2:
            _set_transfer_outgroup(tree, node)
        return
    raise ValueError(
        f"tree_to does not contain the root split from tree_from: {_display_clade_signatures(split_leafsets)}"
    )


def _root_partition(tree):
    return frozenset(frozenset(child.leaf_names()) for child in tree.children)


def _find_root_vertex(tree, expected_partition):
    # Paths between leaves in three distinct incident components meet at the
    # requested vertex. Of the three pairwise LCAs, the deepest is that vertex.
    leaves = {leaf.name: leaf for leaf in tree.leaves()}
    a, b, c = (leaves[next(iter(group))] for group in islice(expected_partition, 3))
    ab = tree.common_ancestor([a, b])
    ac = tree.common_ancestor([a, c])
    bc = tree.common_ancestor([b, c])
    vertex = bc if ab is ac else ac if ab is bc else ab

    components = {frozenset(child.leaf_names()) for child in vertex.children}
    parent_side = leaves.keys() - frozenset().union(*components)
    if parent_side:
        components.add(frozenset(parent_side))
    if components != expected_partition:
        raise ValueError(
            "tree_to does not contain a unique vertex with root partition: "
            f"{_display_clade_signatures(expected_partition)}"
        )
    return vertex


def _validated_branch_distance(distance, error_prefix, allow_none=False):
    if (distance is None) and allow_none:
        return 0.0
    numeric_description = "finite numeric values" if error_prefix.endswith("lengths") else "a finite numeric value"
    if isinstance(distance, bool) or (not isinstance(distance, (int, float, np.integer, np.floating))):
        raise ValueError(f"{error_prefix} must be {numeric_description}")
    distance = float(distance)
    if not np.isfinite(distance):
        raise ValueError(f"{error_prefix} must be {numeric_description}")
    if distance < 0:
        raise ValueError(f"{error_prefix} must be non-negative")
    return distance


def _set_transfer_outgroup(tree, node):
    length = _validated_branch_distance(node.dist, "tree_to branch lengths")
    # ETE joins the previous binary root's edges, treating an absent length as zero.
    if len(tree.children) == 2:
        lengths = _validated_subroot_distances(tree.children, "tree_to")
        if not np.isfinite(sum(lengths)):
            raise ValueError("Joined root edge exceeds the finite range")
    try:
        tree.set_outgroup(node, dist=length / 2)
    except (AssertionError, ValueError) as exc:
        raise ValueError(f"Failed to reroot tree_to at the requested edge: {exc}") from exc


def _reroot_to_vertex(tree_to, expected_partition, verbose):
    root_vertex = _find_root_vertex(tree_to, expected_partition)
    if verbose:
        logger.info("multifurcating root partition: %s", _display_clade_signatures(expected_partition))
    if not root_vertex.is_root:
        try:
            _set_transfer_outgroup(tree_to, root_vertex)
            tree_to.unroot()
        except (AssertionError, ValueError) as exc:
            raise ValueError("Failed to reroot tree_to at the multifurcating root vertex") from exc
    if _root_partition(tree_to) != expected_partition:
        raise ValueError("Failed to preserve the requested multifurcating root partition in tree_to")


def _validated_subroot_distances(nodes, tree_name):
    return [_validated_branch_distance(node.dist, f"{tree_name} root child branch lengths") for node in nodes]


def _transfer_subroot_distances(subroot_to, subroot_from):
    distances_to = _validated_subroot_distances(subroot_to, "tree_to")
    distances_from = _validated_subroot_distances(subroot_from, "tree_from")
    # Two finite branches can exceed the float range when added. Round only the final lengths.
    total_to = sum(map(Fraction, distances_to))
    total_from = sum(map(Fraction, distances_from))
    if total_from <= 0:
        return
    dist_by_leafset = {
        frozenset(node.leaf_names()): distance for node, distance in zip(subroot_from, distances_from, strict=True)
    }
    for node_to in subroot_to:
        node_from_dist = dist_by_leafset.get(frozenset(node_to.leaf_names()))
        if node_from_dist is None:
            raise ValueError(
                "Failed to transfer root because rerooted split in tree_to did not match tree_from root split."
            )
        try:
            node_to.dist = float(Fraction(node_from_dist) * total_to / total_from)
        except OverflowError as exc:
            raise ValueError("Redistributed root child branch length exceeds the finite range") from exc


def transfer_root(tree_to: TreeSource, tree_from: TreeSource, verbose: bool = False) -> ete4.PhyloTree:
    """Return a rerooted copy of ``tree_to`` using the root in ``tree_from``.

    Work is performed on a deep copy so a validation or rerooting failure never
    leaves the caller's tree partially modified.  Binary roots are transferred
    onto a matching edge; roots with three or more children require a unique
    existing vertex with the same incident leaf partition.
    """
    verbose = validate_boolean_flag(verbose, "verbose")
    tree_to = copy_tree(_load_tree_or_value_error(tree_to, parser=1, argument_name="tree_to"))
    tree_from = _load_tree_or_value_error(tree_from, parser=1, argument_name="tree_from")
    _validate_identical_tip_sets(tree_to, tree_from)

    from_children = tree_from.get_children()
    if len(from_children) < 2:
        raise ValueError(f"tree_from root must contain at least 2 children, got {len(from_children)}")

    if _validated_branch_distance(tree_to.dist, "tree_to root branch length", allow_none=True):
        tree_to.dist = 0.0
    split_leafsets = [frozenset(node.leaf_names()) for node in from_children]
    if len(from_children) == 2:
        _reroot_to_split(tree_to, split_leafsets, verbose)
    else:
        _reroot_to_vertex(tree_to, frozenset(split_leafsets), verbose)

    subroot_to = tree_to.get_children()
    if len(subroot_to) != len(from_children):
        raise ValueError(
            "Failed to transfer root because rerooted tree_to root degree does not match tree_from "
            f"(expected {len(from_children)}, got {len(subroot_to)} children)."
        )
    if len(from_children) == 2:
        _transfer_subroot_distances(subroot_to, from_children)
    else:
        _validated_subroot_distances(subroot_to, "tree_to")
        _validated_subroot_distances(from_children, "tree_from")

    if not tree_to.name:
        tree_to.name = "Root"
    return tree_to


def _validate_ultrametric_tolerance(tol):
    if isinstance(tol, bool) or (not isinstance(tol, (int, float, np.integer, np.floating))):
        raise ValueError("tol must be a finite numeric value")
    if not np.isfinite(float(tol)):
        raise ValueError("tol must be a finite numeric value")
    tol = float(tol)
    if tol < 0:
        raise ValueError("tol must be non-negative")
    return tol


def _root_to_tip_extrema(tree):
    min_dist = np.inf
    max_dist = -np.inf
    min_dist_leaf = None
    max_dist_leaf = None
    stack = [(tree, 0.0)]
    while stack:
        node, distance_from_root = stack.pop()
        if node.is_leaf:
            if distance_from_root < min_dist:
                min_dist = distance_from_root
                min_dist_leaf = node.name
            if distance_from_root > max_dist:
                max_dist = distance_from_root
                max_dist_leaf = node.name
        else:
            for child in node.get_children():
                child_dist = _validated_branch_distance(child.dist, "All branch lengths")
                child_distance = distance_from_root + child_dist
                if not np.isfinite(child_distance):
                    raise ValueError("Root-to-tip distances must be finite; branch length sum overflowed")
                stack.append((child, child_distance))
    return min_dist, max_dist, min_dist_leaf, max_dist_leaf


def check_ultrametric(tree: TreeSource, tol: float = 0, verbose: bool = False) -> bool:
    """Compare root-to-tip distances with absolute tolerance (zero by default).

    Non-root branch lengths must be finite and non-negative. A non-ultrametric
    tree returns False; verbose diagnostics use logging, not Python warnings.
    """
    tree = _load_tree_or_value_error(tree, parser=1, argument_name="tree")
    tol = _validate_ultrametric_tolerance(tol)
    verbose = validate_boolean_flag(verbose, "verbose")
    min_dist, max_dist, min_dist_leaf, max_dist_leaf = _root_to_tip_extrema(tree)

    dif_tree_length = max_dist - min_dist
    is_ultrametric = dif_tree_length <= tol
    if (dif_tree_length > tol) and verbose:
        logger.warning(
            "(max - min) root-to-tip path (%s) was bigger than tol (%s); min=%s in %s, max=%s in %s",
            dif_tree_length,
            tol,
            min_dist,
            min_dist_leaf,
            max_dist,
            max_dist_leaf,
        )
    return is_ultrametric


def _parse_taxonomic_leaves(tree, species_parser):
    leaves = list(tree.leaves())
    taxonomy_queries = []
    for leaf in leaves:
        leaf_name = leaf.name
        if (not isinstance(leaf_name, str)) or (leaf_name.strip() == ""):
            raise ValueError(
                f"Leaf name must be a non-empty string containing genus and species separated by '_': {leaf_name}"
            )
        try:
            parsed_species = parse_species_label(leaf_name, species_parser=species_parser)
        except ValueError as exc:
            raise ValueError(f"Leaf name must contain genus and species separated by '_': {leaf_name}") from exc
        leaf.sci_name = parsed_species.scientific_name
        leaf.taxonomy_query = parsed_species.taxonomy_query
        taxonomy_queries.append(leaf.taxonomy_query)
    return leaves, taxonomy_queries


def _load_ncbi_taxa(taxonomy_queries):
    try:
        ncbi = ete4.NCBITaxa()
    except Exception as exc:
        raise ValueError("Failed to initialize NCBITaxa database") from exc
    try:
        names = {name.lower(): name for name in taxonomy_queries}
        translations = ncbi.get_name_translator(names=list(names.values()))
        name2id = {name.lower(): taxids for name, taxids in translations.items()}
    except Exception as exc:
        raise ValueError("Failed to query scientific names in NCBITaxa") from exc
    return ncbi, name2id


def _assign_taxids(leaves, name2id):
    for leaf in leaves:
        taxids = name2id.get(leaf.taxonomy_query.lower(), [])
        if len(taxids) == 0:
            raise ValueError(f"No taxid found for scientific name: {leaf.taxonomy_query}")
        if len(taxids) > 1:
            warnings.warn(
                f"{leaf.taxonomy_query} has {len(taxids)} taxids; using the first entry.",
                RuntimeWarning,
                stacklevel=2,
            )
        leaf.taxid = taxids[0]


def taxonomic_annotation(
    tree: TreeSource, species_parser: SpeciesParser = None, parser: SpeciesParser = None
) -> ete4.PhyloTree:
    """Annotate a supplied tree in place with ETE's default NCBI database.

    Species parsing defaults to legacy mode. NCBITaxa may download/build its
    database on first use. Missing taxids raise ValueError; multiple matches
    emit RuntimeWarning and use the first taxid. Failure may leave attributes
    partially updated. ``parser`` is an alias for ``species_parser``.
    """
    if parser is not None:
        if species_parser is not None:
            raise ValueError("Use only one of species_parser or parser")
        species_parser = parser
    tree = _load_tree_or_value_error(tree, parser=1, argument_name="tree")
    leaves, taxonomy_queries = _parse_taxonomic_leaves(tree, species_parser)
    ncbi, name2id = _load_ncbi_taxa(taxonomy_queries)
    _assign_taxids(leaves, name2id)
    internal_nodes = [node for node in tree.traverse() if not node.is_leaf]
    for node in internal_nodes:
        node.taxid = None
        node.props.pop("taxid", None)
    try:
        ncbi.annotate_tree(tree, taxid_attr="taxid")
    except Exception as exc:
        raise ValueError("Failed to annotate tree with NCBI taxonomy") from exc
    for node in internal_nodes:
        node.taxid = node.props["taxid"]
        node.sci_name = node.props["sci_name"]
    return tree
