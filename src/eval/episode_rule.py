"""Quy tắc đọc "vượt mức ngẫu nhiên" theo đợt (Review-2026-12-12 §6.2, QT20): giá trị theo đợt, CI bootstrap của trung bình, sign-flip chính xác, kết luận.

Các hàm thuần, không đọc/ghi tệp; dùng chung cho G vượt null (B0, B1, B2) và AUC dưới W1. Tham số lấy từ configs/qt20.json ở nơi gọi.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.eval.protocol_v3 import DESCRIPTIVE

ABOVE, BELOW, OPEN = "vượt", "dưới", "chưa kết luận"
SIGN_FLIP_TOL = 1e-12


def episode_values(df, value_col, episode_col="episode", day_col="day") -> pd.Series:
    """Trung bình theo (đợt, ngày) (gộp các Leiden seed), rồi trung bình các ngày trong đợt; sắp theo đợt tăng dần."""
    return df.groupby([episode_col, day_col])[value_col].mean().groupby(level=episode_col).mean()


def bootstrap_mean_ci(values, n_boot, seed, ci=0.95, stat=np.mean):
    """CI phân vị bootstrap đúng mã §6.2 (rng.choice từng lần, RNG khởi tạo lại mỗi lần gọi). stat khác np.mean chỉ dùng cho độ nhạy."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boot = np.array([stat(rng.choice(values, values.size)) for _ in range(n_boot)])
    tail = round((1 - ci) / 2, 12)
    lo, hi = np.quantile(boot, [tail, 1 - tail])
    return float(lo), float(hi)


def _signed_sums(values):
    sums = np.zeros(1)
    for value in values:
        sums = np.concatenate([sums + value, sums - value])
    return sums


def sign_flip_exact(values) -> float:
    """p hai phía chính xác P(|Σ ±x| ≥ |Σ x|) trên đủ 2^n tổ hợp dấu, đếm bằng cách chia đôi và searchsorted (không Monte Carlo)."""
    x = np.asarray(values, dtype=float)
    threshold = abs(x.sum()) - SIGN_FLIP_TOL
    if threshold <= 0:
        return 1.0
    half = x.size // 2
    left, right = _signed_sums(x[:half]), np.sort(_signed_sums(x[half:]))
    upper = right.size - np.searchsorted(right, threshold - left, side="left")
    lower = np.searchsorted(right, -threshold - left, side="right")
    return float(int(upper.sum() + lower.sum()) / 2 ** x.size)


def verdict_of(lo, hi, n_episodes, min_episodes, center=0.0):
    """Kết luận §6.2; chiến dịch dưới min_episodes đợt chỉ mô tả."""
    if n_episodes < min_episodes:
        return DESCRIPTIVE
    return ABOVE if lo > center else BELOW if hi < center else OPEN


def read_rule(values, cfg, center=0.0) -> dict:
    """Áp quy tắc lên vector đợt. cfg cần n_boot, bootstrap_seed, ci, min_episodes. n_pos và sign-flip tính so với center."""
    x = np.asarray(values, dtype=float)
    if x.size == 0 or np.isnan(x).any():
        raise ValueError("Cần ≥ 1 đợt và không có NaN.")
    lo, hi = bootstrap_mean_ci(x, cfg["n_boot"], cfg["bootstrap_seed"], cfg["ci"])
    return dict(n=int(x.size), mean=float(x.mean()), lo=lo, hi=hi, median=float(np.median(x)), n_pos=int((x > center).sum()), verdict=verdict_of(lo, hi, x.size, cfg["min_episodes"], center), p_sign_flip=sign_flip_exact(x - center))


def g_excess_by_episode(df, n_boot=2000, seed=42, min_episodes=5) -> dict:
    """Một ô (chiến dịch × giao thức × phương pháp × mốc) của w1_null_g.csv: G vượt null = g_observed − g_null_mean, đọc theo đợt."""
    frame = df.assign(gx=df["g_observed"] - df["g_null_mean"])
    return read_rule(episode_values(frame, "gx"), dict(n_boot=n_boot, bootstrap_seed=seed, ci=0.95, min_episodes=min_episodes))
