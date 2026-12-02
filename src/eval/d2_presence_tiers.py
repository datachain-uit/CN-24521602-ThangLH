"""D2 (Review-2026-11-28 §6.2): recall của cụm cho F1* theo tầng số ngày hiện diện (days_history) của IO, tỷ lệ control nhiều ngày trong cụm và quy tắc R2.

Hàm thuần, không đọc/ghi tệp. Dùng lại best_cluster_scores (metrics.py), presence_scores (D1) và compare (protocol_v3); không định nghĩa lại F1* hay bootstrap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.eval.metrics import best_cluster_scores
from src.eval.presence import presence_scores
from src.eval.protocol_v3 import DESCRIPTIVE, WIN, compare

BINS = (0, 1, 3, np.inf)
LABELS = ("1", "2-3", ">=4")


def tier_bins(bins):
    """Biên tầng từ config: chuỗi "inf" -> np.inf."""
    return [np.inf if isinstance(b, str) and b.lower() == "inf" else float(b) for b in bins]


def restrict(partition, population):
    """Cắt phân hoạch vào tập đánh giá, bỏ cụm rỗng, giữ thứ tự cụm — đúng phép cắt của partition_metrics (metrics.py)."""
    return [community & population for community in partition if community & population]


def best_cluster(partition, population, truth):
    """Cụm cho F1* trên phân hoạch đã cắt: (cụm, F1*, số cụm có F1 bằng F1*).

    # ASSUMPTION: hòa F1 giữa các cụm giữ cụm đứng trước (best_cluster_scores so sánh f1 > best_f1, thứ tự cụm của leiden_multiplex); số cụm hòa chỉ để ghi run.json.
    Không cụm nào có F1 > 0 (không IO) -> cụm rỗng, F1* = 0.
    """
    restricted = restrict(partition, population)
    truth = truth & population
    f1, _, _, index = best_cluster_scores(restricted, truth, return_index=True)
    n_tied = sum(1 for community in restricted if best_cluster_scores([community], truth)[0] == f1) if index >= 0 else 0
    return (restricted[index] if index >= 0 else set()), f1, n_tied


def days_history(history, current, tau=None):
    """days_history của D1 (presence_scores) cho mọi tài khoản của tập đánh giá."""
    return presence_scores(history, current, tau)["days_history"]


def recall_by_presence(best, io_accounts, days, bins=BINS, labels=LABELS, min_io=2):
    """Recall của cụm cho F1* theo tầng số ngày của IO (Review-2026-11-28 §6.2); tầng dưới min_io IO -> NaN, vẫn ghi n_io_<tầng>."""
    tier = pd.cut(days.reindex(sorted(io_accounts)), list(bins), labels=list(labels))
    if tier.isna().any():
        raise ValueError("Có IO không có days_history hoặc nằm ngoài biên tầng.")
    out = {}
    for name in tier.cat.categories:
        members = set(tier.index[tier == name])
        n = out[f"n_io_{name}"] = len(members)
        out[f"recall_{name}"] = len(members & best) / n if n >= min_io else np.nan
    return out


def control_multi_day_share(best, ctrl_accounts, days, min_days=2):
    """(tỷ lệ control trong cụm có days_history >= min_days, số control trong cụm); cụm không có control -> NaN."""
    inside = sorted(set(best) & set(ctrl_accounts))
    if not inside:
        return np.nan, 0
    values = days.reindex(inside)
    if values.isna().any():
        raise ValueError("Có control trong cụm không có days_history.")
    return float(values.ge(min_days).mean()), len(inside)


def r2_summary(per_episode, low="1", high=">=4", min_mean_delta=0.30, n_boot=2000, seed=42, min_episodes=5):
    """R2 cho một (chiến dịch, giao thức): Δ = recall(high) − recall(low) theo đợt bằng compare (protocol_v3), trọng số đều.

    per_episode: cột episode, recall_<low>, recall_<high>. Đợt thiếu một trong hai tầng bị loại.
    pass_campaign = (verdict == "vượt") ⇔ mean ≥ min_mean_delta và ci_lo > 0; < min_episodes đợt đủ hai tầng -> "chỉ mô tả", mode = descriptive.
    """
    a, b = f"recall_{high}", f"recall_{low}"
    frame = per_episode[["episode", a, b]]
    long = pd.concat([frame[["episode", a]].rename(columns={a: "f1"}).assign(method=high), frame[["episode", b]].rename(columns={b: "f1"}).assign(method=low)], ignore_index=True)
    both = int(frame[[a, b]].notna().all(axis=1).sum())
    if both == 0:
        found = dict(n=0, mean=np.nan, lo=np.nan, hi=np.nan, verdict=DESCRIPTIVE)
    else:
        found = compare(long, high, low, delta=min_mean_delta, n_boot=n_boot, seed=seed, weights=None, min_episodes=min_episodes)
    if found["n"] != both:
        raise AssertionError("Số đợt compare dùng khác số đợt đủ hai tầng.")
    return dict(n_episodes=int(frame["episode"].nunique()), n_episodes_both=both, mean_delta=found["mean"], ci_lo=found["lo"], ci_hi=found["hi"], verdict=found["verdict"], mode="descriptive" if found["verdict"] == DESCRIPTIVE else "scored", pass_campaign=found["verdict"] == WIN)


def r2_conclusion(table, primary_protocol="main", require_all_campaigns=("Catalonia", "Iran_5")):
    """Kết luận chung: True chỉ khi pass_campaign đúng ở mọi chiến dịch yêu cầu với giao thức chính; thiếu dòng -> False. Giao thức khác không ảnh hưởng."""
    primary = table.loc[table["protocol"].eq(primary_protocol)].set_index("campaign")
    return all(campaign in primary.index and bool(primary.loc[campaign, "pass_campaign"]) for campaign in require_all_campaigns)


def assert_no_accountid(frame, ids):
    """Dừng nếu bảng ra có cột chứa "account" hoặc ô (dạng chuỗi) trùng một accountid đầu vào; không in giá trị trùng."""
    if any("account" in str(column).lower() for column in frame.columns):
        raise AssertionError("Bảng ra có cột chứa 'account'.")
    ids = {str(value) for value in ids}
    # ASSUMPTION: chỉ so các cột không phải số (accountid lưu dạng chuỗi); cột số là số đếm/tỷ lệ, so dạng chuỗi dễ trùng giả với ID số nhỏ.
    for column in frame.columns:
        if not pd.api.types.is_numeric_dtype(frame[column]) and frame[column].astype(str).isin(ids).any():
            raise AssertionError(f"Cột {column} có giá trị trùng accountid đầu vào.")


def episode_metrics(partition, history, current, tau=None, bins=BINS, labels=LABELS, min_io=2, min_days=2):
    """Số đo D2 của một đợt từ phân hoạch đầy đủ; không trả accountid. Kèm n_tied (số cụm hòa F1*) để ghi run.json."""
    population = set(current["accountid"])
    is_control = current.groupby("accountid")["is_control"].first()
    truth = set(is_control.index[~is_control])
    controls = set(is_control.index[is_control])
    best, f1, n_tied = best_cluster(partition, population, truth)
    days = days_history(history, current, tau)
    share, n_ctrl_in = control_multi_day_share(best, controls, days, min_days)
    tiers = recall_by_presence(best, truth, days, bins, labels, min_io)
    eval_share = float(days.reindex(sorted(controls)).ge(min_days).mean()) if controls else np.nan
    return dict(f1_star=f1, best_cluster_size=len(best), n_io_in_cluster=len(best & truth), n_ctrl_in_cluster=n_ctrl_in, **tiers, ctrl_ge2_share_in_cluster=share, ctrl_ge2_share_eval=eval_share, n_tied=n_tied, n_io_eval=len(truth), n_ctrl_eval=len(controls))
