"""B2-cfg2 (Review-2026-12-12 §3.5, §6.3): hai bộ lọc co-retweet bản sửa, bản đúng như mã bae7b15, ô rỗng do thiết kế. Chỉ dùng đồ thị tổng hợp."""
import importlib.metadata
import json
import math
import random
from fractions import Fraction
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from src.graph.b2_filters import VARIANTS, coretweet_filter, disparity_alpha, disparity_filter_serrano, disparity_keep, na_by_design, overlap_filter_quantile, overlap_keep, overlap_scores

ROOT = Path(__file__).resolve().parents[1]
KS = ("0.05", "0.10")


def edge_set(g):
    return {frozenset(e) for e in g.edges()}


def weighted(edges):
    g = nx.Graph()
    g.add_weighted_edges_from(edges)
    return g


def random_graph(seed, n=60, p=0.2):
    rng = random.Random(seed)
    return weighted([(u, v, int(rng.paretovariate(0.8))) for u, v in nx.gnp_random_graph(n, p, seed=seed).edges()])


def star():
    return weighted([(0, i, 20 if i == 1 else 1) for i in range(1, 11)])


def repo_filters():
    from time_aware_collaboration.benchmarking.linhares_cort import disparity_filter, filter_neighbor_overlap

    return disparity_filter, filter_neighbor_overlap


def test_star_keeps_only_heavy_edge_and_repo_drops_all():
    alpha = disparity_alpha(star())
    assert alpha[(0, 1)] == (pytest.approx((9 / 29) ** 9), 1.0) and alpha[(0, 1)][0] == pytest.approx(2.6705e-5, rel=1e-4)
    assert all(alpha[(0, i)] == (pytest.approx((28 / 29) ** 9), 1.0) for i in range(2, 11)) and alpha[(0, 2)][0] == pytest.approx(0.72919, abs=1e-5)
    kept = disparity_filter_serrano(star(), 0.05)
    assert edge_set(kept) == {frozenset((0, 1))} and kept[0][1]["weight"] == 20 and set(kept) == {0, 1}
    assert repo_filters()[0](star(), 0.05).number_of_edges() == 0


def test_overlap_19_distinct_scores_keeps_largest_in_any_order():
    scores = np.linspace(0.05, 0.95, 19)
    rng = np.random.default_rng(0)
    for order in [np.arange(19)] + [rng.permutation(19) for _ in range(5)]:
        keep = overlap_keep(scores[order], 0.05)
        assert keep.sum() == 1 and order[keep][0] == 18
    path = nx.path_graph(20)
    assert path.number_of_edges() == 19 and repo_filters()[1](path, 0.05).number_of_edges() == 0


def test_or_rule_keeps_edge_significant_at_one_end():
    g = weighted([(0, 1, 20)] + [(0, i, 1) for i in range(2, 11)] + [(1, 11, 100)])
    a0, a1 = disparity_alpha(g)[(0, 1)]
    assert g.degree(0) > 1 and g.degree(1) > 1 and a0 < 0.05 < a1
    assert (0, 1) in disparity_keep(g, 0.05)


def test_strict_inequality():
    value = disparity_alpha(star())[(0, 1)][0]
    assert disparity_keep(star(), value) == []
    assert disparity_keep(star(), np.nextafter(value, 1)) == [(0, 1)]


def test_dyad_triangle_clique_equal_weights_are_dropped():
    """Tính chất của phương pháp, không phải lỗi; mã gốc lại giữ dyad."""
    dyad = weighted([(0, 1, 3)])
    assert disparity_alpha(dyad) == {(0, 1): (1.0, 1.0)} and disparity_keep(dyad, 0.05) == []
    assert repo_filters()[0](dyad, 0.05).number_of_edges() == 1
    for n, expected in [(3, 0.5), (5, (1 - 1 / 4) ** 3)]:
        clique = weighted([(u, v, 2) for u, v in nx.complete_graph(n).edges()])
        values = [a for ends in disparity_alpha(clique).values() for a in ends]
        assert values == pytest.approx([expected] * len(values)) and min(values) > 1 / math.e
        assert disparity_keep(clique, 0.10) == []


def test_empty_input():
    assert overlap_keep(np.array([]), 0.05).size == 0
    empty = nx.Graph()
    empty.add_nodes_from(range(3))
    assert disparity_alpha(empty) == {} and overlap_scores(empty)[1].size == 0
    for variant in ("serrano", "repo"):
        out = coretweet_filter(empty, 0.05, 0.05, variant)
        assert out.number_of_nodes() == out.number_of_edges() == 0


@pytest.mark.parametrize("k", KS)
def test_number_of_kept_edges(k):
    """Bản sửa giữ ⌊n·k⌋ + 1 = n − ⌈n(1 − k)⌉ + 1 cạnh khi điểm khác nhau; bản repo giữ ⌊n·k⌋."""
    exact, repo = Fraction(k), repo_filters()[1]
    rng = np.random.default_rng(1)
    for n in range(1, 2001):
        floor = math.floor(n * exact)
        assert floor + 1 == n - math.ceil(n * (1 - exact)) + 1
        assert overlap_keep(rng.permutation(n) / n, float(k)).sum() == floor + 1, n
        assert repo(nx.path_graph(n + 1), float(k)).number_of_edges() == floor, n


@pytest.mark.parametrize("n, k, expected", [(20, 0.05, 2), (10, 0.10, 2), (19, 0.05, 1)])
def test_number_of_kept_edges_examples(n, k, expected):
    assert overlap_keep(np.arange(n), k).sum() == expected


def test_ties_keep_all():
    assert overlap_keep(np.full(30, 0.4), 0.05).all()
    path = nx.path_graph(20)
    assert edge_set(overlap_filter_quantile(path, 0.05)) == edge_set(path)


def test_serrano_does_not_depend_on_insertion_order():
    g = random_graph(3)
    base = coretweet_filter(g, 0.10, 0.10, "serrano")
    assert base.number_of_edges() > 0
    for seed in range(5):
        rng = random.Random(seed)
        nodes, edges = list(g), [(v, u, w) if rng.random() < 0.5 else (u, v, w) for u, v, w in g.edges(data="weight")]
        rng.shuffle(nodes)
        rng.shuffle(edges)
        shuffled = nx.Graph()
        shuffled.add_nodes_from(nodes)
        shuffled.add_weighted_edges_from(edges)
        assert edge_set(coretweet_filter(shuffled, 0.10, 0.10, "serrano")) == edge_set(base)


def test_serrano_overlap_is_computed_after_disparity():
    g = random_graph(3)
    backbone = disparity_filter_serrano(g, 0.10)
    edges, scores = overlap_scores(backbone)
    expected = {frozenset(e) for e, keep in zip(edges, overlap_keep(scores, 0.10)) if keep}
    out = coretweet_filter(g, 0.10, 0.10, "serrano")
    assert edge_set(out) == expected and nx.number_of_isolates(out) == 0
    assert all(w == g[u][v]["weight"] for u, v, w in out.edges(data="weight"))


def test_repo_variant_equals_pinned_package():
    info = json.loads(importlib.metadata.distribution("time-aware-collaboration").read_text("direct_url.json"))
    assert info["vcs_info"]["commit_id"].startswith("bae7b15")
    disparity_filter, filter_neighbor_overlap = repo_filters()
    for seed in (1, 2, 3):
        g = random_graph(seed)
        direct, out = filter_neighbor_overlap(disparity_filter(g, 0.05), 0.05), coretweet_filter(g, 0.05, 0.05, "repo")
        assert list(out.edges(data=True)) == list(direct.edges(data=True)) and list(out) == list(direct)


# --- nofilter (B2_coRT_nofilter, Review-2026-12-20 §6.2) ---
def test_nofilter_keeps_dyad_and_equal_weight_triangle():
    g = nx.Graph()
    g.add_edge("a", "b", weight=1.0)
    g.add_edges_from([("c", "d"), ("d", "e"), ("c", "e")], weight=2.0)
    out = coretweet_filter(g, 0.05, 0.05, "nofilter")
    assert {frozenset(e) for e in out.edges()} == {frozenset(e) for e in g.edges()}
    assert coretweet_filter(g, 0.05, 0.05, "serrano").number_of_edges() == 0


def test_nofilter_returns_a_copy():
    g = nx.Graph()
    g.add_edge("a", "b", weight=1.0)
    coretweet_filter(g, 0.05, 0.05, "nofilter").remove_edge("a", "b")
    assert g.has_edge("a", "b")


def test_nofilter_keeps_weights_and_ignores_parameters():
    g = random_graph(3)
    for alpha, k in ((0.05, 0.05), (0.10, 0.10), (None, None)):
        assert list(coretweet_filter(g, alpha, k, "nofilter").edges(data=True)) == list(g.edges(data=True))


def test_variants_are_closed():
    assert VARIANTS == ("serrano", "repo", "nofilter")
    for bad in ("x", "no_filter", "", None):
        with pytest.raises(ValueError):
            coretweet_filter(star(), 0.05, 0.05, bad)


def test_na_by_design_cells():
    k_c = json.loads((ROOT / "configs/t9c/vc.json").read_text(encoding="utf-8"))["k_c"]
    cells = {(c, p, L) for c in ("Catalonia", "Iran_5", "Russia_5", "Thailand") for p in ("GOC", "VC") for L in (3, 4, 5, 6) if na_by_design("hashtag_seq", {"L": L}, p, k_c[c])}
    assert cells == {("Iran_5", "VC", 4), ("Iran_5", "VC", 5), ("Iran_5", "VC", 6), ("Catalonia", "VC", 6)}
    assert not na_by_design("coretweet", {"alpha": 0.05, "k_overlap": 0.05}, "VC", 1)


def test_invalid_input_is_rejected():
    for bad in (weighted([(0, 1, 0)]), nx.path_graph(2), weighted([(0, 0, 1)]), nx.DiGraph()):
        with pytest.raises(ValueError):
            disparity_alpha(bad)
    for call in (lambda: overlap_keep([0.1], 0), lambda: disparity_keep(star(), 1), lambda: coretweet_filter(star(), 0.05, 0.05, "x"), lambda: na_by_design("x", {"L": 3}, "VC", 3)):
        with pytest.raises(ValueError):
            call()
