"""D1 (Review 05 §6.2): điểm số ngày hiện diện trong P5, chấm với 20 hoán vị bí danh và quy tắc diễn giải R1.

Chỉ thêm hàm mới; không đổi baseline_scores, oracle_top_k (T9), _alias_ids, _rows_from_scores, trivial_rows (T7), loco_choice, compare (T12).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.eval.protocol_v3 import WIN
from src.eval.seckin_protocol import baseline_scores, oracle_top_k
from src.eval.t7_checkpoints import _alias_ids, assert_not_future

PRESENCE = ("days_episode", "days_history")
R1_NOT_WIN = "lợi thế của B1 không phân biệt được với tín hiệu số ngày hiện diện"
R1_WIN = "B1 vượt TRIV_days_history (R1: lợi thế không quy về tín hiệu số ngày hiện diện)"
R1_LOCO_OK = "vượt TRIV_LOCO được dùng làm bằng chứng phát hiện phối hợp (B1 cũng vượt TRIV_days_history)"
R1_LOCO_BLOCKED = "vượt TRIV_LOCO KHÔNG được dùng làm bằng chứng phát hiện phối hợp (B1 không vượt TRIV_days_history)"
R1_LOCO_NA = "không vượt TRIV_LOCO, R1 không áp dụng"
R1_SENSITIVITY = "độ nhạy; R1 áp trên trọng số đều"
R1_DESCRIPTIVE_REF = "chiều mô tả, không áp R1"


def presence_scores(history, current, tau=None):
    """Số ngày hiện diện đến tau (high -> IO): trong đợt hiện tại và toàn bộ lịch sử."""
    if tau is not None:
        assert_not_future(history["t_min"], tau, "presence_scores history")
        assert_not_future(current["t_min"], tau, "presence_scores current")
    days_episode = current.groupby("accountid")["day"].nunique()
    days_history = (history.loc[history["accountid"].isin(days_episode.index)]
                    .groupby("accountid")["day"].nunique()
                    .reindex(days_episode.index))
    scores = pd.DataFrame({"days_episode": days_episode, "days_history": days_history})
    if scores.isna().any().any():
        raise AssertionError("Điểm số ngày hiện diện có NaN (tài khoản của current không có trong history).")
    if not scores["days_episode"].ge(1).all():
        raise AssertionError("days_episode < 1.")
    if not scores["days_episode"].le(scores["days_history"]).all():
        raise AssertionError("days_episode > days_history.")
    return scores


def presence_baseline_scores(history, current, tau=None):
    """5 cột: 3 điểm của baseline_scores(current) (T9, không đổi) cùng days_episode, days_history."""
    old = baseline_scores(current)
    new = presence_scores(history, current, tau)
    if not old.index.equals(new.index):
        raise AssertionError("Tập tài khoản của baseline_scores và presence_scores khác nhau.")
    return old.join(new, how="left")


def permutation_scores(scores, labels, seeds):
    """Chấm mỗi cột × 2 chiều bằng oracle_top_k trên ID đã đổi bí danh (_alias_ids(index, seed), như _rows_from_scores) với từng seed.

    Trả DataFrame (method, direction, auc, f1_mean20, f1_min, f1_max, f1_std, oracle_k_mean, n_permutations); f1_std là độ lệch chuẩn mẫu (ddof=1) như T12.
    Assert AUC giống hệt nhau qua các seed (AUC không phụ thuộc thứ tự hòa).
    """
    found = []
    for seed in seeds:
        alias = _alias_ids(scores.index, seed)
        renamed = scores.rename(index=alias)
        named = labels.reindex(list(alias)).rename(index=alias)
        for method, score in renamed.items():
            found.extend(dict(seed=seed, method=method, **row) for row in oracle_top_k(score, named))
    frame = pd.DataFrame(found)
    rows = []
    for (method, direction), part in frame.groupby(["method", "direction"], sort=False):
        if part["auc"].nunique(dropna=False) != 1:
            raise AssertionError(f"AUC của {method}/{direction} thay đổi theo hoán vị bí danh.")
        f1 = part["F1_star"].to_numpy(dtype=float)
        rows.append(dict(method=method, direction=direction, auc=float(part["auc"].iloc[0]), f1_mean20=float(f1.mean()), f1_min=float(f1.min()), f1_max=float(f1.max()), f1_std=float(f1.std(ddof=1)) if len(f1) > 1 else np.nan, oracle_k_mean=float(part["oracle_k"].mean()), n_permutations=len(f1)))
    return pd.DataFrame(rows)


def presence_label_stats(scores, labels):
    """Trung vị và trung bình days_episode, days_history theo nhãn (IO/control) tại một mốc; chỉ số tổng hợp, không accountid."""
    is_io = labels.reindex(scores.index).astype(bool)
    out = {}
    for name, mask in (("io", is_io), ("ctrl", ~is_io)):
        for column in PRESENCE:
            values = scores.loc[mask, column]
            out[f"{column}_{name}_median"] = float(values.median()) if len(values) else np.nan
            out[f"{column}_{name}_mean"] = float(values.mean()) if len(values) else np.nan
    return out


def r1_statements(table, days_ref="TRIV_days_history_high", loco_refs=("TRIV_LOCO_v4", "TRIV_LOCO_v3"), descriptive_refs=("TRIV_days_history_low",)):
    """Áp R1 (configs/d1.json) lên bảng so sánh (protocol, campaign, ref, weighting, verdict): trả Series r1_statement cùng index.

    - ref = days_ref, trọng số đều: verdict ≠ "vượt" (kể cả "chỉ mô tả") → R1_NOT_WIN; "vượt" → R1_WIN.
    - ref ∈ loco_refs, trọng số đều, verdict "vượt": chỉ là bằng chứng khi B1 cũng vượt days_ref ở cùng (protocol, campaign) trọng số đều.
    - Trọng số khác "equal": R1_SENSITIVITY. ref ∈ descriptive_refs: R1_DESCRIPTIVE_REF.
    """
    equal = table.loc[table["weighting"].eq("equal") & table["ref"].eq(days_ref)]
    days_win = {(row["protocol"], row["campaign"]): row["verdict"] == WIN for row in equal.to_dict("records")}
    out = {}
    for index, row in table.iterrows():
        if row["weighting"] != "equal":
            out[index] = R1_SENSITIVITY
        elif row["ref"] in descriptive_refs:
            out[index] = R1_DESCRIPTIVE_REF
        elif row["ref"] == days_ref:
            out[index] = R1_WIN if row["verdict"] == WIN else R1_NOT_WIN
        elif row["ref"] in loco_refs:
            if row["verdict"] != WIN:
                out[index] = R1_LOCO_NA
            else:
                key = (row["protocol"], row["campaign"])
                if key not in days_win:
                    raise ValueError(f"Thiếu dòng {days_ref} trọng số đều cho {key}.")
                out[index] = R1_LOCO_OK if days_win[key] else R1_LOCO_BLOCKED
        else:
            raise ValueError(f"ref {row['ref']} không có trong quy tắc R1.")
    return pd.Series(out).reindex(table.index)

