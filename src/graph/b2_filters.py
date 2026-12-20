"""Hai bộ lọc co-retweet của B2 (Review-2026-12-12 §3.5, §6.1, §6.3): disparity filter theo Serrano et al. (2009) và neighborhood overlap theo phân vị; bản đúng như mã bae7b15 gọi thẳng gói time_aware_collaboration; bản không lọc cho độ nhạy B2_coRT_nofilter (Review-2026-12-20 §6.2).

Chỉ nhận đồ thị tài khoản vô hướng có trọng số; không đọc dữ liệu, không nhận nhãn IO/control. Dựng mạng từ dữ liệu thuộc B2-run.
"""
from __future__ import annotations

import networkx as nx
import numpy as np

VARIANTS = ("serrano", "repo", "nofilter")
METHODS = ("coretweet", "hashtag_seq")
PROTOCOLS = ("GOC", "VC")


def _check_level(value, name):
    if not 0 < value < 1:
        raise ValueError(f"{name} phải nằm trong (0, 1), nhận {value}.")


def _edge_graph(g, edges):
    """Đồ thị mới chỉ gồm `edges` (giữ thuộc tính cạnh, không có nút cô lập), thêm theo thứ tự của `edges`."""
    out = nx.Graph()
    out.add_edges_from((u, v, dict(g.edges[u, v])) for u, v in edges)
    return out


def disparity_alpha(g) -> dict:
    """α_ij nhìn từ mỗi đầu của cạnh: (1 − w/s)^(k − 1), với s là tổng trọng số và k là bậc của đầu đó; k = 1 thì α = 1."""
    if g.is_directed() or g.is_multigraph():
        raise ValueError("Cần đồ thị vô hướng, không đa cạnh.")
    for u, v, w in g.edges(data="weight"):
        if u == v or w is None or not w > 0:
            raise ValueError("Mọi cạnh phải có weight > 0 và không là khuyên.")
    s, k = dict(g.degree(weight="weight")), dict(g.degree())

    def a(x, w):
        return (1 - w / s[x]) ** (k[x] - 1) if k[x] > 1 else 1.0

    return {(u, v): (a(u, w), a(v, w)) for u, v, w in g.edges(data="weight")}


def disparity_keep(g, alpha) -> list:
    """Serrano et al. (2009), quy tắc OR: giữ cạnh khi α_ij < alpha ở ít nhất một đầu."""
    _check_level(alpha, "alpha")
    return [edge for edge, ends in disparity_alpha(g).items() if min(ends) < alpha]


def disparity_filter_serrano(g, alpha) -> nx.Graph:
    """Đồ thị gồm các cạnh của disparity_keep, giữ trọng số, bỏ nút cô lập."""
    return _edge_graph(g, disparity_keep(g, alpha))


def overlap_scores(g):
    """(cạnh, overlap) với overlap = |N(u) ∩ N(v)| / |N(u) ∪ N(v)|; N(u) chứa v và N(v) chứa u, như mã gốc (§3.5)."""
    neighbors = {u: set(g[u]) for u in g}
    edges = list(g.edges())
    return edges, np.array([len(neighbors[u] & neighbors[v]) / len(neighbors[u] | neighbors[v]) for u, v in edges], dtype=float)


def overlap_keep(scores, k) -> np.ndarray:
    """Giữ cạnh có overlap ≥ phân vị (1 − k); cạnh hòa giữ cả. Mảng rỗng trả mảng rỗng."""
    _check_level(k, "k")
    scores = np.asarray(scores, dtype=float)
    if scores.size == 0:
        return np.zeros(0, dtype=bool)
    return scores >= np.quantile(scores, 1 - k, method="inverted_cdf")


def overlap_filter_quantile(g, k) -> nx.Graph:
    """Lọc overlap tính trên chính `g` (đồ thị đã qua disparity), giữ trọng số, bỏ nút cô lập."""
    edges, scores = overlap_scores(g)
    return _edge_graph(g, [edge for edge, keep in zip(edges, overlap_keep(scores, k)) if keep])


def coretweet_filter(g, alpha, k, variant) -> nx.Graph:
    """disparity(alpha) rồi overlap(k). variant="serrano": bản sửa (chính); "repo": đúng mã bae7b15 (độ nhạy B2_coRT_repo), phụ thuộc thứ tự cạnh khi overlap hòa; "nofilter": bản sao đồ thị thô, bỏ qua alpha, k (độ nhạy B2_coRT_nofilter)."""
    if variant == "nofilter":
        return g.copy()
    if variant == "serrano":
        return overlap_filter_quantile(disparity_filter_serrano(g, alpha), k)
    if variant == "repo":
        from time_aware_collaboration.benchmarking.linhares_cort import disparity_filter, filter_neighbor_overlap

        return filter_neighbor_overlap(disparity_filter(g, alpha), k)
    raise ValueError(f"variant phải thuộc {VARIANTS}, nhận {variant!r}.")


def na_by_design(method, params, protocol, k_c) -> bool:
    """NH27 (§6.3), điều kiện (i): chuỗi hashtag với L > K_c dưới VC không thể gắn cờ, vì mỗi tài khoản–ngày có tối đa K_c hành động."""
    if method not in METHODS or protocol not in PROTOCOLS:
        raise ValueError(f"method phải thuộc {METHODS}, protocol phải thuộc {PROTOCOLS}.")
    return method == "hashtag_seq" and protocol == "VC" and params["L"] > k_c
