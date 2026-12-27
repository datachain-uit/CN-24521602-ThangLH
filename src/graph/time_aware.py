from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

PAIR_COLUMNS = ["u", "v", "dd", "w0"]
EDGE_COLUMNS = ["source_user", "target_user", "action_type", "weight"]


def matched_delta_t(t_u, t_v, keep_zero=True):
    """
    u có ID nhỏ hơn v.
    u -> v: tìm hành động sau hẳn (>)
    v -> u: tìm hành động sau hoặc bằng (>=)
    Mỗi hành động nguồn được ghép với tối đa một hành động đích.
    Đơn vị thời gian: phút. keep_zero=False loại delta bằng 0 sau khi ghép.
    """
    t_u = np.sort(np.asarray(t_u, dtype=float))
    t_v = np.sort(np.asarray(t_v, dtype=float))

    if len(t_u) == 0 or len(t_v) == 0:
        return np.array([], dtype=float)

    out = []

    for src, tgt, side in ((t_u, t_v, "right"), (t_v, t_u, "left")):
        pos = np.searchsorted(tgt, src, side=side)
        ok = pos < len(tgt)
        out.append(tgt[pos[ok]] - src[ok])

    d = np.concatenate(out)
    return d if keep_zero else d[d != 0]

def count_content_users(events: pd.DataFrame) -> pd.DataFrame:
    return events.groupby(["action_type", "content_id"])["user_id"].nunique().rename("n_users").reset_index()


def find_next_action_pairs(events: pd.DataFrame, keep_zero: bool = True) -> pd.DataFrame:
    """Ghép sự kiện theo lớp và nội dung, dùng thứ tự ID gốc của tài khoản.

    ID chuỗi được so sánh theo thứ tự từ điển, ID số nguyên theo giá trị số.
    """
    columns = [
        "action_type", "content_id", "source_user", "target_user",
        "source_time", "target_time", "delta_t",
    ]
    records = {column: [] for column in columns}

    for (action_type, content_id), group in events.groupby(["action_type", "content_id"]):
        group = group.sort_values("timestamp")

        by_user = {
            user_id: user_events["timestamp"].to_numpy()
            for user_id, user_events in group.groupby("user_id")
        }

        for source_user, source_times in by_user.items():
            for target_user, target_times in by_user.items():
                if source_user == target_user:
                    continue

                side = "right" if source_user < target_user else "left"
                positions = target_times.searchsorted(source_times, side=side)
                has_match = positions < len(target_times)
                matched_source = source_times[has_match]
                matched_target = target_times[positions[has_match]]
                deltas = matched_target - matched_source

                if not keep_zero:
                    nonzero = deltas != 0
                    matched_source = matched_source[nonzero]
                    matched_target = matched_target[nonzero]
                    deltas = deltas[nonzero]

                n_matches = len(deltas)
                records["action_type"].extend([action_type] * n_matches)
                records["content_id"].extend([content_id] * n_matches)
                records["source_user"].extend([source_user] * n_matches)
                records["target_user"].extend([target_user] * n_matches)
                records["source_time"].extend(matched_source)
                records["target_time"].extend(matched_target)
                records["delta_t"].extend(deltas)

    if not records["delta_t"]:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(records)


def find_next_action_pairs_compact(events: pd.DataFrame, keep_zero: bool = True) -> dict:
    """Cùng vòng lặp và cùng thứ tự dòng như find_next_action_pairs, nhưng lưu cặp bằng mảng số (B1-R5, phương án 2: chỉ đổi cách lưu).

    Không giữ action_type, content_id và chuỗi ID theo từng cặp. Mã tài khoản = vị trí của ID trong sorted(ID) (thứ tự so sánh của ID gốc, như source_user < target_user).
    Trả dict ids (list ID đã sắp), source, target (int32), delta, target_time (float64), n_users (int32 = số tài khoản của nội dung).
    """
    from array import array

    ids = sorted(pd.unique(events["user_id"])) if len(events) else []
    code = {user: index for index, user in enumerate(ids)}
    store = dict(source=array("i"), target=array("i"), delta=array("d"), target_time=array("d"), n_users=array("i"))

    for _, group in events.groupby(["action_type", "content_id"]):
        group = group.sort_values("timestamp")
        by_user = {user_id: user_events["timestamp"].to_numpy() for user_id, user_events in group.groupby("user_id")}
        n_users = len(by_user)
        for source_user, source_times in by_user.items():
            for target_user, target_times in by_user.items():
                if source_user == target_user:
                    continue
                side = "right" if source_user < target_user else "left"
                positions = target_times.searchsorted(source_times, side=side)
                has_match = positions < len(target_times)
                matched_source = source_times[has_match]
                matched_target = target_times[positions[has_match]]
                deltas = matched_target - matched_source
                if not keep_zero:
                    nonzero = deltas != 0
                    matched_target = matched_target[nonzero]
                    deltas = deltas[nonzero]
                n_matches = len(deltas)
                if n_matches == 0:
                    continue
                store["source"].frombytes(np.full(n_matches, code[source_user], dtype=np.int32).tobytes())
                store["target"].frombytes(np.full(n_matches, code[target_user], dtype=np.int32).tobytes())
                store["delta"].frombytes(np.asarray(deltas, dtype=np.float64).tobytes())
                store["target_time"].frombytes(np.asarray(matched_target, dtype=np.float64).tobytes())
                store["n_users"].frombytes(np.full(n_matches, n_users, dtype=np.int32).tobytes())

    out = {name: np.frombuffer(values, dtype=np.int32 if values.typecode == "i" else np.float64) for name, values in store.items()}
    out["ids"] = ids
    return out


EDGE_BLOCK_PAIRS = 4_000_000  # số cặp tối đa mỗi khối khi cộng trọng số (một cạnh lớn hơn vẫn là một khối)


class EdgePairs:
    """Cặp của một lớp gom theo cạnh (B1-R5, Review-2026-12-07 §6.2 điều kiện 8): chỉ đổi cách lưu, cùng cặp và cùng cạnh như bảng của prepare_action_pairs.

    Cạnh (u, v) sắp theo (mã u, mã v) như groupby(["u", "v"], sort=True); mã = vị trí của ID trong sorted(ID). Cặp của mỗi cạnh nằm liền nhau, giữ đúng thứ tự dòng của find_next_action_pairs.
    Mỗi cặp chỉ giữ Δt (int32 khi timestamp nguyên, ngược lại float64) và n_users (int32); cột t chỉ giữ max (kiểm U2).
    Trọng số cạnh tại β = tổng w0·exp(−β·dd) theo cạnh, tính theo khối cạnh liền nhau bằng groupby().sum() của pandas (cộng bù Kahan theo thứ tự dòng).
    Không luôn trùng từng bit với bản bảng: trọng số có thể lệch cỡ 1e-15 (thấy ở lớp chỉ có 1–2 cạnh), nên β có thể khác ở lớp chỉ có vài cạnh, nơi modularity gần như không đổi theo β.
    """

    def __init__(self, ids, edge_u, edge_v, counts, delta, n_users, max_t, filtered=False):
        self.ids, self.edge_u, self.edge_v = list(ids), np.asarray(edge_u, dtype=np.int32), np.asarray(edge_v, dtype=np.int32)
        self.filtered = bool(filtered)  # True sau nonzero(): max_t là của tập trước khi lọc (cận trên, đủ cho kiểm U2)
        self.counts = np.asarray(counts, dtype=np.int64)
        self.starts = np.concatenate([[0], np.cumsum(self.counts)]).astype(np.int64)
        self.delta, self.n_users, self.max_t = delta, np.asarray(n_users, dtype=np.int32), float(max_t)
        if len(self.delta) != int(self.starts[-1]) or len(self.n_users) != len(self.delta):
            raise ValueError("EdgePairs: số cặp không khớp số đếm theo cạnh.")

    def __len__(self):
        return len(self.delta)

    @property
    def empty(self):
        return len(self.delta) == 0

    @property
    def n_edges(self):
        return len(self.counts)

    def blocks(self, limit=None):
        """Các khoảng cạnh [e0, e1) liền nhau, mỗi khoảng ≤ limit cặp (một cạnh lớn hơn đứng riêng)."""
        limit = EDGE_BLOCK_PAIRS if limit is None else limit
        e0 = 0
        while e0 < self.n_edges:
            e1 = max(e0 + 1, int(np.searchsorted(self.starts, self.starts[e0] + limit, side="right")) - 1)
            yield e0, min(e1, self.n_edges)
            e0 = min(e1, self.n_edges)

    def dd(self, lo, hi):
        return np.asarray(self.delta[lo:hi], dtype=np.float64) / 1440.0

    def w0(self, lo, hi):
        return 1.0 / (self.n_users[lo:hi].astype(np.float64) - 1.0)

    def edge_weights(self, beta: float, limit=None) -> np.ndarray:
        """Trọng số mỗi cạnh tại β, theo khối; so với groupby(["u", "v"]).sum() của bản bảng có thể lệch cỡ 1e-15."""
        out = np.empty(self.n_edges, dtype=np.float64)
        for e0, e1 in self.blocks(limit):
            lo, hi = int(self.starts[e0]), int(self.starts[e1])
            weight = self.w0(lo, hi) * np.exp(-float(beta) * self.dd(lo, hi))
            # pandas 3.1 chỉ cộng bù Kahan theo thứ tự dòng (như bản bảng) khi nhãn không tăng dần: nhãn giảm dần + một dòng giả nhãn −1 (trọng số 0) ở cuối, rồi đảo lại. Kiểm bằng tests/test_b1_r5.py (so với Kahan viết tay).
            labels = np.repeat(np.arange(e1 - e0 - 1, -1, -1, dtype=np.int64), self.counts[e0:e1])
            sums = pd.Series(np.append(weight, 0.0)).groupby(np.append(labels, -1), sort=True).sum().to_numpy(dtype=np.float64)
            out[e0:e1] = sums[1:][::-1]
        return out

    def zero_only(self) -> np.ndarray:
        """Mỗi cạnh: mọi cặp có Δt = 0 (như dd.eq(0).groupby([u, v]).all())."""
        nonzero = np.zeros(self.n_edges, dtype=np.int64)
        for e0, e1 in self.blocks():
            lo, hi = int(self.starts[e0]), int(self.starts[e1])
            labels = np.repeat(np.arange(e1 - e0, dtype=np.int64), self.counts[e0:e1])
            nonzero[e0:e1] = np.bincount(labels, weights=(np.asarray(self.delta[lo:hi]) != 0), minlength=e1 - e0).astype(np.int64)
        return nonzero == 0

    def nonzero(self) -> "EdgePairs":
        """Chỉ giữ cặp Δt ≠ 0 (B1-gốc, như pairs.loc[dd != 0]); bỏ cạnh không còn cặp; giữ thứ tự."""
        keep = np.asarray(self.delta) != 0
        labels = np.repeat(np.arange(self.n_edges, dtype=np.int64), self.counts)
        counts = np.bincount(labels[keep], minlength=self.n_edges)
        alive = counts > 0
        return EdgePairs(self.ids, self.edge_u[alive], self.edge_v[alive], counts[alive], np.asarray(self.delta)[keep], self.n_users[keep], self.max_t, filtered=True)

    def matches_frame(self, frame: pd.DataFrame) -> bool:
        """Trùng bảng của prepare_action_pairs (cùng keep_zero): cùng tập cạnh theo thứ tự (u, v), và trong mỗi cạnh cùng dãy (dd, w0) theo thứ tự dòng (so từng bit); max t trùng."""
        if len(frame) != len(self):
            return False
        if not len(frame):
            return True
        code = {user: index for index, user in enumerate(self.ids)}
        u = frame["u"].map(code).to_numpy(dtype=np.int64)
        v = frame["v"].map(code).to_numpy(dtype=np.int64)
        order = np.lexsort((v, u))
        keys = u[order] * len(self.ids) + v[order]
        edge_keys = self.edge_u.astype(np.int64) * len(self.ids) + self.edge_v
        if not np.array_equal(keys, np.repeat(edge_keys, self.counts)):
            return False
        dd = frame["dd"].to_numpy(dtype=np.float64)[order]
        w0 = frame["w0"].to_numpy(dtype=np.float64)[order]
        same_t = "t" not in frame or (float(frame["t"].max()) <= self.max_t if self.filtered else float(frame["t"].max()) == self.max_t)
        return bool(np.array_equal(dd, self.dd(0, len(self))) and np.array_equal(w0, self.w0(0, len(self))) and same_t)

    def has_negative(self) -> bool:
        return bool(len(self.delta) and np.asarray(self.delta).min() < 0)

    def edges_frame(self, beta: float, action_type) -> pd.DataFrame:
        """Bảng cạnh như build_layer_edges_from_pairs: source_user, target_user (Categorical theo ID đã sắp), action_type, weight; thứ tự (u, v) tăng."""
        categories = pd.Index(self.ids)
        edges = pd.DataFrame({"source_user": pd.Categorical.from_codes(self.edge_u, categories=categories), "target_user": pd.Categorical.from_codes(self.edge_v, categories=categories), "weight": self.edge_weights(beta)})
        edges["action_type"] = "all" if action_type is None else action_type
        return edges[EDGE_COLUMNS]


def find_next_action_pairs_edges(events: pd.DataFrame, keep_zero: bool = True) -> EdgePairs:
    """Cùng vòng lặp và quy tắc ghép như find_next_action_pairs, nhưng ghi mỗi cặp vào bộ đệm của cạnh (u, v) của nó (thứ tự dòng trong cạnh giữ nguyên), rồi nối các cạnh theo (mã u, mã v).

    Không giữ action_type, content_id, ID chuỗi, thời điểm nguồn/đích theo cặp; chỉ Δt và n_users (B1-R5, điều kiện 8).
    """
    from array import array

    ids = sorted(pd.unique(events["user_id"])) if len(events) else []
    code = {user: index for index, user in enumerate(ids)}
    integral = pd.api.types.is_integer_dtype(events["timestamp"]) if len(events) else True
    delta_type = "i" if integral else "d"
    buffers, max_t = {}, -np.inf

    for _, group in events.groupby(["action_type", "content_id"]):
        group = group.sort_values("timestamp")
        by_user = {user_id: user_events["timestamp"].to_numpy() for user_id, user_events in group.groupby("user_id")}
        n_users = len(by_user)
        for source_user, source_times in by_user.items():
            for target_user, target_times in by_user.items():
                if source_user == target_user:
                    continue
                side = "right" if source_user < target_user else "left"
                positions = target_times.searchsorted(source_times, side=side)
                has_match = positions < len(target_times)
                matched_source = source_times[has_match]
                matched_target = target_times[positions[has_match]]
                deltas = matched_target - matched_source
                if not keep_zero:
                    nonzero = deltas != 0
                    matched_target = matched_target[nonzero]
                    deltas = deltas[nonzero]
                n_matches = len(deltas)
                if n_matches == 0:
                    continue
                key = (min(code[source_user], code[target_user]), max(code[source_user], code[target_user]))
                buffer = buffers.get(key)
                if buffer is None:
                    buffer = buffers[key] = (array(delta_type), array("i"))
                if integral:
                    if np.abs(deltas).max() >= 2**31:
                        raise OverflowError("Δt vượt int32.")
                    buffer[0].frombytes(np.asarray(deltas, dtype=np.int32).tobytes())
                else:
                    buffer[0].frombytes(np.asarray(deltas, dtype=np.float64).tobytes())
                buffer[1].frombytes(np.full(n_matches, n_users, dtype=np.int32).tobytes())
                max_t = max(max_t, float(matched_target.max()))

    keys = sorted(buffers)
    counts = np.array([len(buffers[key][0]) for key in keys], dtype=np.int64)
    total = int(counts.sum())
    delta = np.empty(total, dtype=np.int32 if integral else np.float64)
    n_users = np.empty(total, dtype=np.int32)
    position = 0
    for key, count in zip(keys, counts):
        values, users = buffers.pop(key)
        delta[position:position + count] = np.frombuffer(values, dtype=delta.dtype)
        n_users[position:position + count] = np.frombuffer(users, dtype=np.int32)
        position += int(count)
    edge_u = np.array([key[0] for key in keys], dtype=np.int32)
    edge_v = np.array([key[1] for key in keys], dtype=np.int32)
    return EdgePairs(ids, edge_u, edge_v, counts, delta, n_users, max_t if total else np.nan)


def prepare_action_pairs_edges(events: pd.DataFrame, action_type: str | None, keep_zero: bool = True) -> EdgePairs:
    """Như prepare_action_pairs(..., with_time=True) nhưng trả EdgePairs (gom theo cạnh, B1-R5 điều kiện 8)."""
    layer = events if action_type is None else events.loc[events["action_type"] == action_type]
    found = find_next_action_pairs_edges(layer, keep_zero=keep_zero)
    if len(found) and (found.n_users < 2).any():
        raise ValueError("Each matched content must have at least two users.")
    return found


def _compact_pairs_frame(found: dict, with_time: bool) -> pd.DataFrame:
    """Bảng của prepare_action_pairs từ find_next_action_pairs_compact: u, v là Categorical (category = ID đã sắp, mã = vị trí), cùng giá trị và thứ tự dòng như bản chuỗi."""
    if not len(found["delta"]):
        return pd.DataFrame(columns=[*PAIR_COLUMNS, "t"] if with_time else PAIR_COLUMNS)
    if (found["n_users"] < 2).any():
        raise ValueError("Each matched content must have at least two users.")
    categories = pd.Index(found["ids"])
    source, target = found["source"], found["target"]
    result = pd.DataFrame({
        "u": pd.Categorical.from_codes(np.minimum(source, target), categories=categories),
        "v": pd.Categorical.from_codes(np.maximum(source, target), categories=categories),
        "dd": found["delta"] / 1440.0,
        "w0": 1.0 / (found["n_users"].astype(np.float64) - 1.0),
    })
    if with_time:
        result["t"] = found["target_time"].copy()
    return result


def prepare_action_pairs(events: pd.DataFrame, action_type: str | None, keep_zero: bool = True, with_time: bool = False, compact: bool = False) -> pd.DataFrame:
    """with_time=True thêm cột t = thời điểm hành động đích của cặp (muộn hơn, cùng đơn vị với timestamp) để kiểm U2.

    compact=True (B1-R5, mặc định False): ghép bằng find_next_action_pairs_compact; u, v là Categorical thay vì chuỗi, mọi giá trị và thứ tự dòng như compact=False.
    """
    layer = events if action_type is None else events.loc[events["action_type"] == action_type]
    if compact:
        return _compact_pairs_frame(find_next_action_pairs_compact(layer, keep_zero=keep_zero), with_time)
    pairs = find_next_action_pairs(layer, keep_zero=keep_zero)

    if pairs.empty:
        return pd.DataFrame(columns=[*PAIR_COLUMNS, "t"] if with_time else PAIR_COLUMNS)

    counts = count_content_users(layer)

    pairs = pairs.merge(counts, on=["action_type", "content_id"], how="left", validate="many_to_one")

    if pairs["n_users"].isna().any() or (pairs["n_users"] < 2).any():
        raise ValueError("Each matched content must have at least two users.")

    source = pairs["source_user"]
    target = pairs["target_user"]
    canonical = source < target
    result = pd.DataFrame({
        "u": source.where(canonical, target),
        "v": target.where(canonical, source),
        "dd": pairs["delta_t"].to_numpy(dtype=np.float64) / 1440.0,
        "w0": 1.0 / (pairs["n_users"].to_numpy(dtype=np.float64) - 1.0),
    })
    if with_time:
        result["t"] = pairs["target_time"].to_numpy(dtype=np.float64)
    return result


def build_layer_edges_from_pairs(pairs: pd.DataFrame, action_type: str | None, beta: float) -> pd.DataFrame:
    if isinstance(pairs, EdgePairs):
        return pd.DataFrame(columns=EDGE_COLUMNS) if pairs.empty else pairs.edges_frame(beta, action_type)
    if pairs.empty:
        return pd.DataFrame(columns=EDGE_COLUMNS)

    weighted = pairs[["u", "v"]].copy()

    weighted["weight"] = (
        pairs["w0"].to_numpy(dtype=np.float64)
        * np.exp(-float(beta) * pairs["dd"].to_numpy(dtype=np.float64))
    )

    edges = (
        weighted.groupby(["u", "v"], sort=True, as_index=False)["weight"]
        .sum()
        .rename(columns={"u": "source_user", "v": "target_user"})
    )

    edges["action_type"] = "all" if action_type is None else action_type

    return edges[EDGE_COLUMNS]


def build_layer_graph_from_pairs(pairs: pd.DataFrame, nodes, beta: float, tolerance: float = 1e-9) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(nodes)

    edges = build_layer_edges_from_pairs(pairs, action_type=None, beta=beta)
    for row in edges.itertuples(index=False):
        if row.weight > tolerance:
            graph.add_edge(row.source_user, row.target_user, weight=float(row.weight))
    return graph


def build_layer_edges(
    events: pd.DataFrame, action_type: str | None, beta: float, keep_zero: bool = True,
) -> pd.DataFrame:
    pairs = prepare_action_pairs(events, action_type, keep_zero=keep_zero)
    return build_layer_edges_from_pairs(pairs, action_type, beta)


def build_layer_graph(
    events: pd.DataFrame, action_type: str | None, beta: float,
    tolerance: float = 1e-9, keep_zero: bool = True,
) -> nx.Graph:
    pairs = prepare_action_pairs(events, action_type, keep_zero=keep_zero)

    return build_layer_graph_from_pairs(
        pairs=pairs, nodes=events["user_id"].unique(), beta=beta, tolerance=tolerance,
    )
