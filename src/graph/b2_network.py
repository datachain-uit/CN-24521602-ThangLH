"""Dựng mạng tài khoản của B2 (configs/b2.json, tag b2-v4): co-retweet theo cửa sổ và chuỗi hashtag theo ngày, trên D(τ) đã cắt.

Hàm thuần: không đọc tệp, không nhận nhãn, không đọc cột is_control. Bộ lọc co-retweet lấy từ src/graph/b2_filters.py (bản sửa) hoặc gọi thẳng gói ghim bae7b15 (bản repo); bản nofilter giữ nguyên đồ thị thô của từng cửa sổ.
Nút và cạnh thêm theo thứ tự sắp xếp của khóa tài khoản (sensitivity.repo.insertion_order).
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations

import networkx as nx
import pandas as pd

from src.eval.seckin_protocol import extract_items
from src.graph.b2_filters import VARIANTS, disparity_filter_serrano, overlap_filter_quantile

LABEL_COLUMNS = ("is_control",)


def _check_no_labels(frame):
    """Hàm dựng mạng không nhận nhãn: loại cột nhãn trước khi dùng (không đọc giá trị)."""
    return frame.drop(columns=[column for column in LABEL_COLUMNS if column in frame.columns])


def sorted_graph(weights):
    """Đồ thị vô hướng từ {(u, v): w} với u < v: thêm nút rồi cạnh theo thứ tự sắp xếp của khóa tài khoản."""
    graph = nx.Graph()
    graph.add_nodes_from(sorted({node for edge in weights for node in edge}))
    graph.add_edges_from((u, v, {"weight": weights[(u, v)]}) for u, v in sorted(weights))
    return graph


def _pair(a, b):
    return (a, b) if a < b else (b, a)


def repost_actions(history):
    """Hành động repost dùng cho co-retweet: is_repost = True, reposted_postid astype string, strip, bỏ rỗng (như lớp retweet của build_events)."""
    frame = _check_no_labels(history)
    rep = frame.loc[frame["is_repost"].astype(bool), ["accountid", "t_min", "reposted_postid"]]
    pid = rep["reposted_postid"].astype("string").str.strip()
    keep = pid.notna() & pid.ne("")
    return rep.loc[keep].assign(reposted_postid=pid.loc[keep], accountid=rep.loc[keep, "accountid"].astype(str))


def coretweet_graphs(history, t0, window_days):
    """[(chỉ số cửa sổ, đồ thị thô)] theo cửa sổ [t0 + w·i, t0 + w·(i+1)) ngày; chỉ cửa sổ có ≥ 1 cạnh, tăng dần theo chỉ số.

    Mỗi tài khoản tính một lần cho mỗi bài trong một cửa sổ; trọng số cạnh = số bài cùng repost (linhares_cort.py:122-138).
    v4: t0 = t_min nhỏ nhất của luồng D′, window_days = 7. W1: t0 = 00:00 của ngày d, window_days = 1 (đúng một cửa sổ).
    """
    rep = repost_actions(history)
    if rep.empty:
        return []
    times = pd.to_datetime(rep["t_min"])
    if (times.dt.second != 0).any() or (times.dt.microsecond != 0).any():
        raise AssertionError("P1: thời điểm dùng phải là t_min (làm tròn phút).")
    if pd.Timedelta(days=window_days) < pd.Timedelta(seconds=60):
        raise AssertionError("P1: cửa sổ phải ≥ 60 giây.")
    window = (times - pd.Timestamp(t0)) // pd.Timedelta(days=window_days)
    if (window < 0).any():
        raise AssertionError("Có hành động trước t0.")
    rep = rep.assign(window=window.astype("int64"))[["window", "reposted_postid", "accountid"]].drop_duplicates()
    out = []
    for index, part in rep.groupby("window", sort=True):
        weights = Counter()
        for accounts in part.groupby("reposted_postid", sort=False)["accountid"]:
            members = sorted(accounts[1].tolist())
            for u, v in combinations(members, 2):
                weights[(u, v)] += 1
        if weights:
            out.append((int(index), sorted_graph(weights)))
    return out


def raw_weight(graphs):
    """Tổng trọng số cạnh trước lọc qua các cửa sổ = tổng C(n, 2) theo (cửa sổ, bài)."""
    return int(sum(w for _, graph in graphs for _, _, w in graph.edges(data="weight")))


def _unfiltered(graph, _level):
    return graph.copy()


def _filters(variant):
    if variant == "nofilter":
        return _unfiltered, _unfiltered
    if variant == "serrano":
        return disparity_filter_serrano, overlap_filter_quantile
    if variant == "repo":
        from time_aware_collaboration.benchmarking.linhares_cort import disparity_filter, filter_neighbor_overlap

        return disparity_filter, filter_neighbor_overlap
    raise ValueError(f"variant phải thuộc {VARIANTS}, nhận {variant!r}.")


def coretweet_network(graphs, alpha, k, variant):
    """Lọc từng cửa sổ (disparity(alpha) rồi overlap(k), như coretweet_filter), hợp các cạnh còn lại, cộng dồn trọng số cửa sổ. Với "nofilter", cả hai bước là đồng nhất (bỏ qua alpha, k).

    Trả (mạng tài khoản, [dict(window, n_edges_raw, n_edges_disparity, n_edges_overlap, n_nodes_flagged)]).
    """
    disparity, overlap = _filters(variant)
    total, counts = Counter(), []
    for index, graph in graphs:
        kept_d = disparity(graph, alpha)
        kept = overlap(kept_d, k) if kept_d.number_of_edges() else kept_d
        for u, v, w in kept.edges(data="weight"):
            total[_pair(u, v)] += w
        counts.append(dict(window=index, n_edges_raw=graph.number_of_edges(), n_edges_disparity=kept_d.number_of_edges(), n_edges_overlap=kept.number_of_edges(), n_nodes_flagged=sum(1 for node in kept if kept.degree(node) > 0)))
    return sorted_graph(total), counts


def hashtag_table(history):
    """Mỗi (tài khoản, ngày) của bài không repost trong D(τ): n_posts (số bài không repost) và tags (tuple hashtag khác nhau, sắp theo chữ cái)."""
    frame = _check_no_labels(history)
    posts = frame.loc[~frame["is_repost"].astype(bool), ["accountid", "day", "hashtags"]]
    posts = posts.assign(accountid=posts["accountid"].astype(str))
    n_posts = posts.groupby(["accountid", "day"]).size().rename("n_posts")
    tags = posts.assign(tag=posts["hashtags"].map(extract_items)).explode("tag").dropna(subset=["tag"])
    tagset = tags.groupby(["accountid", "day"])["tag"].agg(lambda s: tuple(sorted(set(s)))).rename("tags")
    table = pd.concat([n_posts, tagset], axis=1).reset_index()
    table["tags"] = table["tags"].map(lambda value: value if isinstance(value, tuple) else ())
    return table


def hashtag_network(history, L, table=None):
    """Mạng chiếu tài khoản của chuỗi hashtag (hseq_activity_filter, hseq_graph): tài khoản đạt khi có ≥ 1 ngày với ≥ L bài không repost và ≥ L hashtag khác nhau; với tài khoản đạt, mọi ngày có ≥ L hashtag khác nhau cho một chuỗi.

    Cạnh nối hai tài khoản có chuỗi giống hệt nhau cùng ngày; trọng số = số ngày. Trả (đồ thị, dict(n_active, n_seq_days, n_pairs)).
    """
    table = hashtag_table(history) if table is None else table
    n_tags = table["tags"].map(len)
    active = set(table.loc[table["n_posts"].ge(L) & n_tags.ge(L), "accountid"])
    seqs = table.loc[table["accountid"].isin(active) & n_tags.ge(L)]
    weights = Counter()
    for _, part in seqs.groupby(["day", "tags"], sort=False):
        for u, v in combinations(sorted(part["accountid"].tolist()), 2):
            weights[(u, v)] += 1
    graph = sorted_graph(weights)
    return graph, dict(n_active=len(active), n_seq_days=len(seqs), n_pairs=graph.number_of_edges())


def flagged_nodes(graph):
    """Tài khoản bị gắn cờ = nút có ≥ 1 cạnh."""
    return {node for node in graph if graph.degree(node) > 0}


def components_partition(graph, nodes):
    """Biến thể _cc: thành phần liên thông của mạng (≥ 2 nút), tài khoản không gắn cờ là cụm đơn; phủ đúng mọi nút một lần."""
    nodes = list(nodes)
    known = set(nodes)
    if not set(graph.nodes) <= known:
        raise AssertionError("Mạng có nút ngoài tập nút D(τ).")
    parts = sorted((set(c) for c in nx.connected_components(graph) if len(c) > 1), key=lambda c: min(c))
    covered = set().union(*parts) if parts else set()
    return parts + [{node} for node in sorted(known - covered)]
