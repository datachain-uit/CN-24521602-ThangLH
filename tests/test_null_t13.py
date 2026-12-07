"""NULL (Review-2026-12-05 §6.3, QT17): hai test biên của §6.3, tập đánh giá, quy tắc ô và gộp S3b, eligible_only, CI Wilson, tái lập T13, tính tất định."""
import copy

import numpy as np
import pandas as pd
import pytest

import test_w1_sim as w1_tests
from scripts.run_null_t13 import COLUMNS, load_null_config, null_stats, run_seed, run_specs
from scripts.run_t13 import append_rows, load_config as load_t13
from scripts.run_null_t13 import load_criteria
from scripts.summarize_null_t13 import NOT_REPRODUCED, aggregate_reading, b0_calibration, cell_summary, final_reading, h1c_t13_refs, reproduction, wilson
from src.eval.protocol_v3 import f1_floor, normalized_gain

NCFG = load_null_config()
RD = NCFG["reading_s3b"]
T13 = load_t13()
SMALL = dict(T13["world"], n_normal=80, mean_actions_per_day=3.0)


# --- §6.3: gọi lại hai test biên của W1-sim, không chép ---
def test_s63_toan_cum_don():
    w1_tests.test_null_toan_cum_don_moi_gia_tri_bang_g_cum_1_io()


def test_s63_mot_cum_duy_nhat():
    w1_tests.test_null_mot_cum_duy_nhat_bang_0()


# --- Tập đánh giá ---
def test_g_observed_bo_nut_ngoai_tap_danh_gia():
    io, ctrl = [f"i{k}" for k in range(4)], [f"c{k}" for k in range(8)]
    population = set(io) | set(ctrl)
    partition = [{"i0", "i1", "c0", "x0", "x1", "x2"}, {"i2", "i3", "c1", "c2"}, set(ctrl[3:]) | {"x3"}]
    f1 = max(2 * 2 / (3 + 4), 2 * 2 / (4 + 4), 0.0)
    stats = null_stats(partition, population, set(io) | {"x0"}, f1, 50, 0, 0.95, 1e-12)
    assert stats["n_eval"] == 12 and stats["f1_star"] == pytest.approx(f1, abs=1e-15)
    assert stats["g_observed"] == pytest.approx(normalized_gain(f1, f1_floor(4, 8)), abs=1e-15)
    assert (stats["best_cluster_size"], stats["best_cluster_n_io"], stats["best_cluster_n_ctrl"]) == (3, 2, 1)
    with pytest.raises(AssertionError):
        null_stats(partition, population, set(io), f1 + 1e-9, 50, 0, 0.95, 1e-12)


@pytest.mark.parametrize("n_io,n_ctrl", [(0, 5), (5, 0)])
def test_guard_n_io_hoac_n_ctrl_bang_0(n_io, n_ctrl):
    io, ctrl = [f"i{k}" for k in range(n_io)], [f"c{k}" for k in range(n_ctrl)]
    with pytest.raises(ValueError):
        null_stats([set(io) | set(ctrl)], set(io) | set(ctrl), set(io), 1.0, 10, 0, 0.95, 1e-12)


def test_in_band_bu_cua_above_va_hoa_la_trong_dai():
    io, ctrl = [f"i{k}" for k in range(6)], [f"c{k:02d}" for k in range(20)]
    population = set(io) | set(ctrl)
    singletons = [{a} for a in sorted(population)]
    stats = null_stats(singletons, population, set(io), 2 / 7, 100, 0, 0.95, 1e-12)
    assert stats["g_observed"] == pytest.approx(stats["g_null_p95"], abs=1e-12)
    assert stats["in_band"] is True and stats["above_p95"] is False
    two = [set(io), set(ctrl)]
    stats = null_stats(two, population, set(io), 1.0, 100, 0, 0.95, 1e-12)
    assert stats["above_p95"] is True and stats["in_band"] is False


# --- Quy tắc ô, eligible_only ---
def cell(n, n_in, eligible=None):
    eligible = [True] * n if eligible is None else eligible
    in_band = [k < n_in for k in range(n)]
    return pd.DataFrame(dict(g_observed=0.1, g_null_p95=0.2, g_null_mean=0.05, floor=0.2, g_excess=0.05, in_band=in_band, eligible=eligible))


def test_o_dung_0_5_khong_dat_0_51_dat_19_seed_null():
    assert cell_summary(cell(20, 10), RD)["cell_in_band"] is False
    assert cell_summary(cell(100, 51), RD)["cell_in_band"] is True
    out = cell_summary(cell(19, 19), RD)
    assert out["cell_in_band"] is None and "min_seeds" in out["reason"]


def test_seed_pre_t0_khong_eligible_tinh_vao_o_chinh_nhung_khong_vao_eligible_only():
    frame = cell(22, 12, eligible=[False, False, *[True] * 20])
    out = cell_summary(frame, RD)
    assert out["n_seeds"] == 22 and out["n_seeds_eligible"] == 20
    assert out["share_in_band"] == pytest.approx(12 / 22) and out["cell_in_band"] is True
    assert out["eligible_only"]["share_in_band"] == pytest.approx(10 / 20) and out["eligible_only"]["cell_in_band_eligible_only"] is False
    assert cell_summary(cell(21, 21, eligible=[False, False, *[True] * 19]), RD)["eligible_only"]["cell_in_band_eligible_only"] is None


def test_nan_khong_tinh_la_seed():
    frame = cell(21, 21)
    frame.loc[0, "g_observed"] = np.nan
    assert cell_summary(frame, RD)["n_seeds"] == 20


# --- Gộp 9 ô ---
NAMES = [f"sim{s}/{m}" for s in (1, 2, 3) for m in ("day1", "pre1440m", "pre60m")]


def test_gop_9_o():
    assert aggregate_reading(dict.fromkeys(NAMES, True), RD)["verdict"] == RD["verdict_in_band"]
    out = aggregate_reading({**dict.fromkeys(NAMES, True), "sim2/pre60m": False}, RD)
    assert out["verdict"] == RD["verdict_out_of_band"] and out["cells_out_of_band"] == ["sim2/pre60m"]
    out = aggregate_reading({**dict.fromkeys(NAMES, True), "sim1/day1": None}, RD)
    assert out["verdict"] == RD["verdict_missing"] == "không kết luận" and out["cells_missing"] == ["sim1/day1"]
    assert aggregate_reading({**dict.fromkeys(NAMES, True), "sim1/day1": None, "sim3/day1": False}, RD)["verdict"] == RD["verdict_out_of_band"]


# --- B0, Wilson ---
def test_wilson_va_co_b0():
    lo, hi = wilson(5, 100)
    assert lo == pytest.approx(0.02154, abs=1e-4) and hi == pytest.approx(0.11175, abs=1e-4)
    rows = []
    for k in range(200):
        rows.append(dict(role="s3b_main", method="B0_K2", leiden_seed=42, g_observed=0.0, above_p95=k < 30))
    frame = pd.DataFrame(rows)
    out = b0_calibration(frame, NCFG)
    assert out["n"] == 200 and out["share_above_p95"] == pytest.approx(0.15) and out["b0_calibration_flag"] is True
    frame["above_p95"] = [k < 10 for k in range(200)]
    assert b0_calibration(frame, NCFG)["b0_calibration_flag"] is False
    frame["role"] = "s3b_report"
    assert b0_calibration(frame, NCFG)["n"] == 0


# --- Tái lập T13 ---
def fake_frames():
    keys = dict(scenario="sim1", mode="clean", p1_methods="off", mark="pre60m")
    ours, ref = [], []
    for seed in (1, 2):
        for method in ("B1_chuan", "B0_K2"):
            ours.append(dict(keys, data_seed=seed, method=method, leiden_seed=42, f1_star=0.5, g_observed=0.25))
            ref.append(dict(keys, data_seed=seed, method=method, seed=42.0, f1_star=0.5, G=0.25))
    ours.append(dict(keys, data_seed=1, method="B1_chuan", leiden_seed=43, f1_star=0.4, g_observed=0.1))
    return pd.DataFrame(ours), pd.DataFrame(ref)


def test_tai_lap_khop_va_lech_1e9():
    ours, ref = fake_frames()
    out = reproduction(ours, ref, ["B1_chuan", "B0_K2"], 1e-12)
    assert out["reproduced"] is True and out["n_compared"] == 4 and out["n_matched"] == 4
    ref.loc[0, "G"] += 1e-9
    out = reproduction(ours, ref, ["B1_chuan", "B0_K2"], 1e-12)
    assert out["reproduced"] is False and out["n_matched"] == 3
    reading = final_reading(dict(verdict=RD["verdict_in_band"], cells_out_of_band=[], cells_missing=[]), out)
    assert reading["verdict"] == NOT_REPRODUCED


def test_tai_lap_thieu_dong_va_nan():
    ours, ref = fake_frames()
    ref = pd.concat([ref, pd.DataFrame([dict(scenario="sim1", mode="clean", p1_methods="off", mark="pre60m", data_seed=2, method="B1_chuan", seed=44.0, f1_star=0.5, G=0.25)])], ignore_index=True)
    out = reproduction(ours, ref, ["B1_chuan", "B0_K2"], 1e-12)
    assert out["reproduced"] is False and out["n_missing_in_null"] == 1
    ours, ref = fake_frames()
    ours.loc[0, ["f1_star", "g_observed"]] = np.nan
    ref.loc[0, ["f1_star", "G", "seed"]] = np.nan
    assert reproduction(ours, ref, ["B1_chuan", "B0_K2"], 1e-12)["reproduced"] is True


# --- Phạm vi và tính tất định ---
def test_pham_vi_luot():
    specs = run_specs(NCFG)
    roles = {(s, m, p, mark): role for s, m, p, marks in specs for mark, role in marks.items()}
    assert sum(role == "s3b_main" for role in roles.values()) == 9
    assert {key for key, role in roles.items() if role == "h1c_main"} == {("sim0", "clean", "on", "day7"), ("sim0", "seckin_u0", "on", "day7")}
    assert ("sim0", "seckin_h0", "on", "day3") in roles and ("sim1", "seckin_h0", "off", "pre1440m") in roles


def test_mark_ids_khop_pham_vi():
    h = NCFG["h1c"]
    assert NCFG["s3b"]["main"]["mark_ids"] == ["day1", "pre1440m", "pre60m"]
    assert sorted(h["mark_ids"]) == sorted([h["main"]["mark"], *h["report_marks"]]) == ["day3", "day7"]
    marks = {mark for s, _, _, roles in run_specs(NCFG) for mark in roles if s == h["main"]["scenario"]}
    assert marks == set(h["mark_ids"])


def test_tat_dinh_mot_seed(tmp_path):
    ncfg = copy.deepcopy(NCFG)
    ncfg["null_g"]["n_perm"] = 50
    t13 = dict(T13, world=SMALL)
    specs = [spec for spec in run_specs(ncfg) if spec[0] in ("sim0", "sim1") and spec[1] == "clean"]
    seed = T13["data_seeds"][0]
    texts = []
    for run in ("a", "b"):
        path = tmp_path / f"{run}.csv"
        for _, rows, _ in run_seed(seed, specs, ncfg, t13, SMALL):
            append_rows(path, [dict(row, runtime_s=0.0) for row in rows], COLUMNS)
        texts.append(path.read_text(encoding="utf-8"))
    assert texts[0] == texts[1]
    frame = pd.read_csv(tmp_path / "a.csv")
    assert list(frame.columns) == COLUMNS and not frame.columns.str.contains("account").any()
    assert set(frame["method"]) == set(ncfg["report_extra"]["null_methods"]) and set(frame["leiden_seed"]) == set(ncfg["report_extra"]["leiden_seeds"])
    pre = frame.loc[frame["role"].eq("s3b_main")]
    assert pre["n_coord_actions_in_D_tau"].eq(0).all()
    assert pre.loc[pre["pre_t0"]]["g_observed"].notna().all()


# --- Tham chiếu T13 của H1(c) theo (mode, mark) (sửa lỗi null-v1) ---
def test_tham_chieu_h1c_theo_mode_mark_khong_ghi_de():
    refs = h1c_t13_refs(load_criteria(T13))
    assert {("seckin_u0", "day7"), ("seckin_h0", "day7"), ("seckin_u0", "day3"), ("seckin_h0", "day3")} <= set(refs)
    expected = {("seckin_u0", "day7"): (0.386, 0.328, 0.447), ("seckin_h0", "day7"): (0.298, 0.231, 0.368), ("seckin_u0", "day3"): (0.016, -0.048, 0.078), ("seckin_h0", "day3"): (0.049, -0.035, 0.128)}
    for key, (mean, lo, hi) in expected.items():
        assert refs[key]["mean_diff"] == pytest.approx(mean, abs=6e-4) and refs[key]["ci"] == pytest.approx([lo, hi], abs=6e-4)
    assert refs[("seckin_h0", "day7")] != refs[("seckin_h0", "day3")]
    fake = dict(H1c=dict(main=dict(mode="seckin_u0", mark="day7", paired_mean_diff=0.1, ci=[0, 0.2]), report=[dict(mode="seckin_u0", mark="day7", paired_mean_diff=0.2, ci=[0, 0.3])]))
    with pytest.raises(ValueError):
        h1c_t13_refs(fake)
