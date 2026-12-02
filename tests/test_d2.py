"""D2 (Review-2026-11-28 §6.2): tầng recall theo days_history, tỷ lệ control nhiều ngày, R2 qua compare, tham số tùy chọn giữ hành vi cũ, không accountid."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import run_d2
from src.eval.d2_presence_tiers import assert_no_accountid, best_cluster, control_multi_day_share, episode_metrics, r2_conclusion, r2_summary, recall_by_presence, tier_bins
from src.eval.metrics import best_cluster_scores, partition_metrics
from src.eval.p6_variants import io_marks, method_rows, p6_rows
from src.eval.protocol_v3 import DESCRIPTIVE, WIN
from src.eval.seckin_protocol import EpisodeRules, daily_coverage, harmonize_time, make_checkpoints, make_episodes
from src.eval.t7_checkpoints import load_config, observe

ROOT = Path(__file__).resolve().parents[1]
D2 = json.loads((ROOT / "configs" / "d2.json").read_text(encoding="utf-8"))

# Fixture chép từ tests/test_p6_variants.py (T9); không import chéo vì package "tests" trùng tên với mã tác giả.
START = pd.Timestamp("2020-01-01", tz="UTC")
RULES = EpisodeRules()


def posts(rows):
    return harmonize_time(pd.DataFrame([dict(post_time=START + pd.Timedelta(days=day, minutes=minute, seconds=31), accountid=user, is_control=control, is_repost=True, reposted_postid=content, hashtags=["h"], urls=[], account_mentions=[]) for day, minute, user, control, content in rows]))


def campaign_rows():
    rows = [(0, 0, "old_a", False, "p"), (0, 1, "old_b", False, "q"), (0, 0, "old_c", True, "p"), (7, 0, "excluded", False, "skip"), (7, 1, "excluded2", False, "skip"), (6, 0, "midnight", True, "next_day")]
    rows += [(5, minute, f"i{i}", False, "p") for i, minute in enumerate([0, 1, 1, 4, 5])]
    rows += [(5, i + 2, f"c{i}", True, "p") for i in range(5)]
    rows += [(5, 5, "i0", False, "other"), (5, 1439, "c5", True, "day_end")]
    rows += [(9, 0, "i0", False, "p"), (9, 1, "i1", False, "r"), (9, 1, "c0", True, "p")]
    rows += [(12, 0, "i0", False, "p"), (12, 1, "i4", False, "r"), (12, 2, "i0", False, "r")]
    rows += [(12, 2, "c0", True, "r"), (12, 7, "after_io", True, "r")]
    return rows


@pytest.fixture
def campaign():
    frame = posts(campaign_rows())
    daily = daily_coverage(frame, RULES)
    stream, episodes = make_episodes(frame, daily, RULES, 1)
    return stream, make_checkpoints(stream, episodes, RULES)


def days(mapping):
    return pd.Series(mapping, dtype=float)


# --- recall_by_presence ---
def test_bien_tang_1_23_ge4():
    io = {"a1", "b2", "b3", "c4", "c9"}
    found = recall_by_presence({"a1", "b2", "c4"}, io, days({"a1": 1, "b2": 2, "b3": 3, "c4": 4, "c9": 9}))
    assert (found["n_io_1"], found["n_io_2-3"], found["n_io_>=4"]) == (1, 2, 2)
    assert np.isnan(found["recall_1"])
    assert found["recall_2-3"] == 0.5 and found["recall_>=4"] == 0.5


def test_tang_0_hoac_1_io_la_nan_tang_du_tinh_dung():
    found = recall_by_presence({"x", "y"}, {"x", "y", "z"}, days({"x": 1, "y": 1, "z": 1}))
    assert found["n_io_1"] == 3 and found["recall_1"] == pytest.approx(2 / 3)
    assert found["n_io_2-3"] == 0 and np.isnan(found["recall_2-3"])
    assert found["n_io_>=4"] == 0 and np.isnan(found["recall_>=4"])


def test_bien_tu_config_trung_mac_dinh():
    assert tier_bins(D2["tiers"]["bins"]) == [0.0, 1.0, 3.0, np.inf]
    assert D2["tiers"]["labels"] == ["1", "2-3", ">=4"] and D2["tiers"]["min_io_per_tier"] == 2


# --- control_multi_day_share ---
def test_cum_khong_control_la_nan():
    share, n = control_multi_day_share({"i1"}, {"c1"}, days({"i1": 3, "c1": 2}))
    assert np.isnan(share) and n == 0


def test_ty_le_control_nhieu_ngay():
    share, n = control_multi_day_share({"i1", "c1", "c2", "c3"}, {"c1", "c2", "c3", "c4"}, days({"i1": 1, "c1": 1, "c2": 2, "c3": 5, "c4": 9}))
    assert n == 3 and share == pytest.approx(2 / 3)


# --- cụm F1* ---
def test_cum_f1_trung_partition_metrics_hoa_giu_cum_dau():
    partition = [{"i1", "c1"}, {"i2", "c2"}, {"i3", "x"}]
    population, truth = {"i1", "i2", "c1", "c2", "i3"}, {"i1", "i2", "i3"}
    best, f1, tied = best_cluster(partition, population, truth)
    assert f1 == partition_metrics(partition, population, truth)["f1_star"]
    assert best == {"i3"} and tied == 1
    best, f1, tied = best_cluster([{"i1", "c1"}, {"i2", "c2"}], population - {"i3"}, truth - {"i3"})
    assert best == {"i1", "c1"} and tied == 2


def test_best_cluster_scores_mac_dinh_khong_doi():
    communities, truth = [{"a", "b"}, {"c"}, {"a"}], {"a", "c"}
    assert best_cluster_scores(communities, truth) == best_cluster_scores(communities, truth, return_index=True)[:3]
    assert len(best_cluster_scores(communities, truth)) == 3
    assert best_cluster_scores(communities, truth, return_index=True)[3] == 1
    assert best_cluster_scores([{"x"}], {"a"}, return_index=True) == (0.0, 0.0, 0.0, -1)


# --- r2_summary ---
def per_episode(deltas, low=0.2, missing=()):
    rows = [dict(episode=i, **{"recall_1": low, "recall_>=4": low + d}) for i, d in enumerate(deltas)]
    rows += [dict(episode=100 + i, **{"recall_1": np.nan if kind == "low" else 0.1, "recall_>=4": np.nan if kind == "high" else 0.9}) for i, kind in enumerate(missing)]
    return pd.DataFrame(rows)


def r2(frame):
    r = D2["r2"]
    return r2_summary(frame, r["low_tier"], r["high_tier"], r["min_mean_delta"], r["n_boot"], r["boot_seed"], r["min_episodes"])


def test_r2_duoi_5_dot_la_mo_ta():
    found = r2(per_episode([0.8] * 4))
    assert found["mode"] == "descriptive" and found["verdict"] == DESCRIPTIVE and not found["pass_campaign"] and found["n_episodes_both"] == 4


def test_r2_dat_khi_mean_ge_030_va_lo_gt_0():
    found = r2(per_episode([0.4, 0.5, 0.3, 0.6, 0.45]))
    assert found["mode"] == "scored" and found["verdict"] == WIN and found["pass_campaign"]
    assert found["mean_delta"] >= 0.30 and found["ci_lo"] > 0


def test_r2_khong_dat_khi_mean_duoi_030():
    found = r2(per_episode([0.2, 0.25, 0.28, 0.22, 0.2]))
    assert found["ci_lo"] > 0 and found["mean_delta"] < 0.30 and not found["pass_campaign"]


def test_r2_khong_dat_khi_can_duoi_ci_khong_duong():
    found = r2(per_episode([0.75, -0.2, 0.75, -0.2, 0.7], low=0.2))
    assert found["mean_delta"] >= 0.30 and found["ci_lo"] <= 0 and not found["pass_campaign"]


def test_r2_dot_thieu_mot_tang_bi_loai():
    found = r2(per_episode([0.5] * 4, missing=("low", "high", "low")))
    assert found["n_episodes"] == 7 and found["n_episodes_both"] == 4 and found["mode"] == "descriptive"
    full = r2(per_episode([0.4, 0.5, 0.3, 0.6, 0.45], missing=("low", "high")))
    assert full["n_episodes_both"] == 5 and full["mean_delta"] == pytest.approx(r2(per_episode([0.4, 0.5, 0.3, 0.6, 0.45]))["mean_delta"])


def test_r2_khong_dot_nao_du_hai_tang():
    found = r2(per_episode([], missing=("low", "high")))
    assert found["n_episodes_both"] == 0 and found["mode"] == "descriptive" and not found["pass_campaign"]


def test_ket_luan_chung_chi_khi_ca_hai_chien_dich_dat_o_main():
    table = lambda cat, iran, vc: pd.DataFrame([dict(campaign="Catalonia", protocol="main", pass_campaign=cat), dict(campaign="Iran_5", protocol="main", pass_campaign=iran), dict(campaign="Catalonia", protocol="VC", pass_campaign=vc), dict(campaign="Iran_5", protocol="VC", pass_campaign=vc)])
    rule = D2["r2"]["primary_protocol"], D2["r2"]["require_all_campaigns"]
    assert r2_conclusion(table(True, True, False), *rule)
    assert not r2_conclusion(table(True, False, True), *rule)
    assert not r2_conclusion(table(False, True, True), *rule)
    assert not r2_conclusion(table(True, True, False).iloc[[0, 2, 3]], *rule)


# --- B1: tham số mới mặc định giữ đầu ra cũ ---
def same_rows(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x.keys() == y.keys()
        for key in (key for key in x if key != "runtime_s"):
            assert (pd.isna(x[key]) and pd.isna(y[key])) or x[key] == y[key], key


def test_p6_rows_va_method_rows_partition_fn_khong_doi_dong(campaign):
    stream, checkpoints = campaign
    cfg = load_config()
    marks = io_marks(checkpoints, [0.25, 1.0])
    mark = marks.loc[marks["eligible"]].iloc[0].to_dict()
    kept = []
    keep = lambda name, seed, partition: kept.append((name, seed, partition))
    base = list(p6_rows(stream, mark, "X", ["main"], [42, 43], 1, cfg, "h", set()))
    with_fn = list(p6_rows(stream, mark, "X", ["main"], [42, 43], 1, cfg, "h", set(), None, partition_fn=keep))
    same_rows(base, with_fn)
    history, current = observe(stream, mark["tau"], mark["episode"])
    population, truth = set(current["accountid"]), set(current.loc[~current["is_control"], "accountid"])
    assert [(n, s) for n, s, _ in kept] == [("main", 42), ("main", 43)]
    for (_, _, partition), row in zip(kept, with_fn):
        assert set().union(*partition) == set(history["accountid"])
        assert partition_metrics(partition, population, truth)["f1_star"] == row["f1_star"]
    kept.clear()
    base = list(method_rows("VC", "vc", stream, mark, "X", ["B1_chuan"], [42], False, False, cfg, "h", set()))
    with_fn = list(method_rows("VC", "vc", stream, mark, "X", ["B1_chuan"], [42], False, False, cfg, "h", set(), partition_fn=keep))
    same_rows(base, with_fn)
    assert len(kept) == 1 and partition_metrics(kept[0][2], population, truth)["f1_star"] == with_fn[0]["f1_star"]


def test_episode_metrics_va_luu_doc_phan_hoach(campaign, tmp_path):
    stream, checkpoints = campaign
    cfg = load_config()
    marks = io_marks(checkpoints, [0.25, 1.0])
    mark = marks.loc[marks["eligible"]].iloc[0].to_dict()
    kept = []
    rows = list(p6_rows(stream, mark, "X", ["main"], [42], 1, cfg, "h", set(), None, partition_fn=lambda n, s, p: kept.append(p)))
    path = run_d2.partition_path(tmp_path, "X", "main", mark["episode"])
    run_d2.write_partition(path, kept[0], "X", "main", mark, 42)
    again = run_d2.read_partition(path, mark, 42)
    assert again == kept[0]
    assert run_d2.read_partition(path, mark, 43) is None
    history, current = observe(stream, mark["tau"], mark["episode"])
    found = episode_metrics(again, history, current, mark["tau"])
    assert found["f1_star"] == rows[0]["f1_star"]
    assert found["n_io_eval"] == mark["n_io"] and found["n_ctrl_eval"] == mark["n_ctrl"]
    assert sum(found[f"n_io_{name}"] for name in ("1", "2-3", ">=4")) == mark["n_io"]
    assert found["n_io_in_cluster"] / mark["n_io"] == pytest.approx(rows[0]["recall_star"])


# --- không accountid ---
def test_bang_ra_khong_co_accountid():
    ids = {"acc_1", "acc_2"}
    good = pd.DataFrame(columns=run_d2.output_columns(D2["tiers"]["labels"]))
    assert not any("account" in column for column in good.columns)
    assert_no_accountid(pd.DataFrame(dict(campaign=["X"], n_io=[2], f1_match=[True])), ids)
    with pytest.raises(AssertionError):
        assert_no_accountid(pd.DataFrame(dict(accountid=["z"])), ids)
    with pytest.raises(AssertionError):
        assert_no_accountid(pd.DataFrame(dict(campaign=["acc_2"])), ids)
