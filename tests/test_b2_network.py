"""B2-run: dựng mạng co-retweet và chuỗi hashtag (src/graph/b2_network.py) trên dữ liệu giả."""
import itertools

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from src.eval.t7_checkpoints import observe
from src.graph.b2_filters import coretweet_filter
from src.graph.b2_network import components_partition, coretweet_graphs, coretweet_network, flagged_nodes, hashtag_network, raw_weight

T0 = pd.Timestamp("2020-01-01 00:00", tz="UTC")


def reposts(rows):
    """rows: (tài khoản, phút từ T0, bài)."""
    frame = pd.DataFrame(rows, columns=["accountid", "minute", "reposted_postid"])
    t = T0 + pd.to_timedelta(frame["minute"], unit="min")
    out = pd.DataFrame(dict(accountid=frame["accountid"].astype("string"), t_min=t, day=t.dt.floor("D"), is_repost=True, reposted_postid=frame["reposted_postid"], hashtags=[[] for _ in range(len(frame))], is_control=False, episode=1))
    return out.sort_values("t_min", kind="stable").reset_index(drop=True)


def posts(rows):
    """rows: (tài khoản, ngày, hashtag list)."""
    frame = pd.DataFrame(rows, columns=["accountid", "day", "hashtags"])
    t = T0 + pd.to_timedelta(frame["day"], unit="D")
    return pd.DataFrame(dict(accountid=frame["accountid"].astype("string"), t_min=t, day=t.dt.floor("D"), is_repost=False, reposted_postid=pd.NA, hashtags=frame["hashtags"], is_control=False, episode=1))


def edges(graph):
    return sorted((min(u, v), max(u, v), w) for u, v, w in graph.edges(data="weight"))


WEEK = 7 * 24 * 60


def test_cua_so_7_ngay_bien_va_khong_dich():
    data = reposts([("a", 0, "p1"), ("b", 5, "p1"), ("a", WEEK, "p2"), ("b", WEEK, "p2"), ("c", WEEK - 1, "p3"), ("d", WEEK - 1, "p3")])
    graphs = dict(coretweet_graphs(data, T0, 7))
    assert sorted(graphs) == [0, 1]
    assert edges(graphs[0]) == [("a", "b", 1), ("c", "d", 1)]
    assert edges(graphs[1]) == [("a", "b", 1)]
    longer = pd.concat([data, reposts([("a", 3 * WEEK, "p9"), ("e", 3 * WEEK, "p9")])], ignore_index=True)
    graphs_long = dict(coretweet_graphs(longer, T0, 7))
    assert all(edges(graphs_long[i]) == edges(graphs[i]) for i in graphs)


def test_w1_mot_cua_so_ke_ca_khi_vat_qua_bien_7_ngay():
    day = T0 + pd.Timedelta(days=6)
    data = reposts([("a", 6 * 24 * 60 + 10, "p1"), ("b", 6 * 24 * 60 + 20, "p1"), ("a", 7 * 24 * 60 - 1, "p2"), ("c", 7 * 24 * 60 - 1, "p2")])
    assert len(coretweet_graphs(data, T0, 7)) == 1
    one = coretweet_graphs(data, day, 1)
    assert [index for index, _ in one] == [0]
    assert edges(one[0][1]) == [("a", "b", 1), ("a", "c", 1)]


def test_repost_hai_lan_tinh_mot_lan_va_trong_so_cong_don():
    data = reposts([("a", 0, "p"), ("a", 1, "p"), ("b", 2, "p")])
    graph = coretweet_graphs(data, T0, 7)[0][1]
    assert edges(graph) == [("a", "b", 1)]
    assert raw_weight([(0, graph)]) == 1
    rows = []
    for w in range(2):
        base = w * WEEK
        rows += [("c", base + i, f"h{w}_{i}") for i in range(20)] + [("h", base + i, f"h{w}_{i}") for i in range(20)]
        rows += [("c", base + 100 + i, f"l{w}_{i}") for i in range(9)] + [(f"l{i}", base + 100 + i, f"l{w}_{i}") for i in range(9)]
    graphs = coretweet_graphs(reposts(rows), T0, 7)
    net, counts = coretweet_network(graphs, 0.05, 0.05, "serrano")
    assert edges(net) == [("c", "h", 40)]
    assert [c["n_edges_raw"] for c in counts] == [10, 10] and [c["n_edges_disparity"] for c in counts] == [1, 1]
    assert flagged_nodes(net) == {"c", "h"}


def test_hanh_dong_sau_tau_khong_doi_ket_qua():
    data = reposts([("a", 0, "p1"), ("b", 5, "p1"), ("c", 10, "p1")])
    tau = data["t_min"].max()
    extra = pd.concat([data, reposts([("a", 60, "p2"), ("d", 61, "p2"), ("d", 62, "p1")])], ignore_index=True).sort_values("t_min", kind="stable").reset_index(drop=True)
    a, _ = observe(data, tau)
    b, _ = observe(extra, tau)
    assert [edges(g) for _, g in coretweet_graphs(a, T0, 7)] == [edges(g) for _, g in coretweet_graphs(b, T0, 7)]


def test_chuoi_hashtag_trung_toan_bo_va_loc_theo_tai_khoan():
    tags = ["x", "y", "z"]
    rows = [("A", 0, ["x"]), ("A", 0, ["y"]), ("A", 0, ["z"]), ("A", 1, tags)]
    rows += [("B", 1, tags)]
    rows += [("C", 2, ["q"]), ("C", 2, ["r"]), ("C", 2, ["s"]), ("C", 1, ["z", "y", "x"])]
    rows += [("D", 3, ["x"]), ("D", 3, ["y"]), ("D", 3, ["z"]), ("D", 3, ["w"]), ("E", 3, ["x"]), ("E", 3, ["y"]), ("E", 3, ["z"])]
    graph, info = hashtag_network(posts(rows), 3)
    assert edges(graph) == [("A", "C", 1)]
    assert info["n_active"] == 4
    rows2 = rows + [("A", 4, tags), ("C", 4, tags)]
    assert edges(hashtag_network(posts(rows2), 3)[0]) == [("A", "C", 2)]
    assert hashtag_network(posts(rows), 4)[0].number_of_edges() == 0


def test_w1_cap_o_L_cong_1_nam_trong_cap_o_L():
    rng = np.random.default_rng(1)
    vocab = list("abcdefg")
    rows = [(f"u{rng.integers(30)}", 0, list(rng.choice(vocab, rng.integers(1, 4), replace=False))) for _ in range(400)]
    data = posts(rows)
    pairs = {L: {(u, v) for u, v in hashtag_network(data, L)[0].edges()} for L in (2, 3, 4, 5, 6)}
    pairs = {L: {tuple(sorted(e)) for e in found} for L, found in pairs.items()}
    assert pairs[2]
    assert all(pairs[L + 1] <= pairs[L] for L in (2, 3, 4, 5))


def random_reposts(seed, n_accounts=25, n_posts=60):
    rng = np.random.default_rng(seed)
    rows = []
    for post in range(n_posts):
        for account in rng.choice(n_accounts, rng.integers(2, 8), replace=False):
            rows.append((f"u{account:02d}", int(rng.integers(0, 2 * WEEK)), f"p{post}"))
    return reposts(rows)


def test_repo_trung_goi_truc_tiep_va_xao_tron_khong_doi():
    from time_aware_collaboration.benchmarking.linhares_cort import disparity_filter, filter_neighbor_overlap
    for seed in range(5):
        data = random_reposts(seed)
        graphs = coretweet_graphs(data, T0, 7)
        net, _ = coretweet_network(graphs, 0.05, 0.05, "repo")
        direct = set().union(*[set(filter_neighbor_overlap(disparity_filter(g, 0.05), 0.05).nodes()) for _, g in graphs])
        assert flagged_nodes(net) == direct
        for variant in ("serrano", "repo"):
            for alpha, k in itertools.product((0.05, 0.10), (0.05, 0.10)):
                found, _ = coretweet_network(graphs, alpha, k, variant)
                per_window = set().union(*[set(coretweet_filter(g, alpha, k, variant).nodes()) for _, g in graphs])
                assert flagged_nodes(found) == per_window
                shuffled = data.sample(frac=1, random_state=seed).sort_values("t_min", kind="stable")
                again, _ = coretweet_network(coretweet_graphs(shuffled, T0, 7), alpha, k, variant)
                assert edges(again) == edges(found)


def test_nofilter_la_hop_do_thi_tho_va_cong_kiem_hai_cap():
    """Cặp (a, b) có ở 2 cửa sổ: tổng số cạnh theo cửa sổ (3) lớn hơn số cạnh của mạng (2); cổng cấp đơn vị dùng hợp."""
    graphs = coretweet_graphs(reposts([("a", 0, "p1"), ("b", 1, "p1"), ("a", 2, "p2"), ("b", 3, "p2"), ("a", WEEK, "p3"), ("b", WEEK, "p3"), ("c", WEEK, "p3x"), ("d", WEEK, "p3x")]), T0, 7)
    net, counts = coretweet_network(graphs, 0.05, 0.05, "nofilter")
    assert edges(net) == [("a", "b", 3), ("c", "d", 1)]
    assert [(c["n_edges_raw"], c["n_edges_disparity"], c["n_edges_overlap"], c["n_nodes_flagged"]) for c in counts] == [(1, 1, 1, 2), (2, 2, 2, 4)]
    union = {frozenset(e) for _, g in graphs for e in g.edges()}
    assert net.number_of_edges() == len(union) == 2 < sum(c["n_edges_raw"] for c in counts) == 3
    assert coretweet_network(graphs, 0.05, 0.05, "serrano")[0].number_of_edges() == 0


def test_nofilter_tren_du_lieu_ngau_nhien():
    data = random_reposts(3)
    graphs = coretweet_graphs(data, T0, 7)
    net, counts = coretweet_network(graphs, 0.05, 0.05, "nofilter")
    assert all(c["n_edges_raw"] == c["n_edges_disparity"] == c["n_edges_overlap"] > 0 for c in counts) and len(counts) == 2
    assert {frozenset(e) for e in net.edges()} == {frozenset(e) for _, g in graphs for e in g.edges()}
    assert sum(w for _, _, w in net.edges(data="weight")) == raw_weight(graphs)
    assert edges(coretweet_network(graphs, 0.10, 0.10, "nofilter")[0]) == edges(net)
    flipped = coretweet_graphs(data.assign(is_control=~data["is_control"]), T0, 7)
    assert edges(coretweet_network(flipped, 0.05, 0.05, "nofilter")[0]) == edges(net)
    day = coretweet_graphs(data.loc[data["t_min"].lt(T0 + pd.Timedelta(days=1))], T0, 1)
    net_w1, counts_w1 = coretweet_network(day, 0.05, 0.05, "nofilter")
    assert len(counts_w1) == 1 and net_w1.number_of_edges() == counts_w1[0]["n_edges_raw"]


def test_variant_la_bi_tu_choi():
    with pytest.raises(ValueError):
        coretweet_network([], 0.05, 0.05, "x")


def test_doi_cot_is_control_khong_doi_mang():
    data = random_reposts(3)
    other = data.assign(is_control=~data["is_control"])
    for frame in (data, other):
        frame["hashtags"] = [["a", "b", "c"]] * len(frame)
    a = [edges(g) for _, g in coretweet_graphs(data, T0, 7)]
    b = [edges(g) for _, g in coretweet_graphs(other, T0, 7)]
    assert a == b
    flip = data.assign(is_repost=False)
    assert edges(hashtag_network(flip, 3)[0]) == edges(hashtag_network(flip.assign(is_control=True), 3)[0])


def test_components_partition_phu_moi_nut():
    graph = nx.Graph()
    graph.add_edge("a", "b", weight=1)
    graph.add_edge("c", "d", weight=2)
    graph.add_edge("d", "e", weight=1)
    parts = components_partition(graph, ["a", "b", "c", "d", "e", "f", "g"])
    assert sorted(map(sorted, parts)) == [["a", "b"], ["c", "d", "e"], ["f"], ["g"]]
