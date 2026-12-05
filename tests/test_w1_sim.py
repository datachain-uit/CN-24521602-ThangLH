"""W1-sim (Review-2026-12-05 §6.2 S4, §6.3): cắt DW1, ngày hợp lệ, TRIV trên DW1, null hoán vị G, quy tắc S4(i), S4(ii), tính tất định."""
import numpy as np
import pandas as pd
import pytest

from scripts.run_t13 import append_rows, load_config as load_t13, world_jobs
from scripts.run_w1_sim import NULL_COLUMNS, PER_SEED_COLUMNS, run_seed, run_specs, w1_scores_fn
from scripts.summarize_t13 import triv_loco
from scripts.summarize_w1_sim import conclusion, s4_i_decision, s4_ii_passed
from src.eval.protocol_v3 import f1_floor, normalized_gain
from src.eval.t7_checkpoints import observe
from src.eval.w1 import W1_SCORES, assert_w1_cut, day_window, g_observed, g_permutation_null, load_w1_config, null_summary, tau_end, valid_day, w1_trivial_rows
from src.simulation.synthetic_v2 import START

W1 = load_w1_config()
T13 = load_t13()
SMALL = dict(T13["world"], n_normal=80, mean_actions_per_day=3.0)
SEED = T13["data_seeds"][0]


def accounts(n_io, n_ctrl):
    io, ctrl = [f"i{k}" for k in range(n_io)], [f"c{k:02d}" for k in range(n_ctrl)]
    return io, ctrl, set(io) | set(ctrl)


# --- Null hoán vị G (§6.3) ---
def test_null_toan_cum_don_moi_gia_tri_bang_g_cum_1_io():
    io, ctrl, pop = accounts(6, 6)
    null = g_permutation_null([{a} for a in sorted(pop)], pop, set(io), n_perm=200, seed=0)
    floor = f1_floor(6, 6)
    assert floor == pytest.approx(2 * 6 / (6 + 12), abs=1e-15)
    assert np.allclose(null, (2 / 7 - floor) / (1 - floor), atol=1e-12)
    assert len(null) == 200


def test_null_mot_cum_duy_nhat_bang_0():
    io, ctrl, pop = accounts(6, 39)
    null = g_permutation_null([set(pop)], pop, set(io), n_perm=100, seed=0)
    assert np.allclose(null, 0.0, atol=1e-12)


def test_g_toan_cum_don_am_khi_san_cao_duong_khi_san_thap():
    for n_ctrl, sign in ((6, -1), (39, 1)):
        io, ctrl, pop = accounts(6, n_ctrl)
        g, f1, floor = g_observed([{a} for a in sorted(pop)], pop, set(io))
        assert floor == pytest.approx(f1_floor(6, n_ctrl), abs=1e-15)
        assert g == pytest.approx(normalized_gain(2 / 7, f1_floor(6, n_ctrl)), abs=1e-15)
        assert np.sign(g) == sign


def test_null_summary_p95_va_co():
    out = null_summary(0.5, np.linspace(0, 1, 101))
    assert out["g_null_p95"] == pytest.approx(0.95) and out["above_p95"] is False and out["g_null_mean"] == pytest.approx(0.5)
    assert null_summary(0.96, np.linspace(0, 1, 101))["above_p95"] is True


def test_null_tat_dinh_theo_seed():
    io, ctrl, pop = accounts(6, 20)
    part = [set(io[:3]) | set(ctrl[:5]), set(io[3:]) | set(ctrl[5:])]
    assert np.array_equal(g_permutation_null(part, pop, set(io), 50, 0), g_permutation_null(part, pop, set(io), 50, 0))


# --- Cắt DW1 ---
def fake_stream():
    rows = []
    for d in range(3):
        for k in range(4):
            rows.append(dict(accountid=f"a{k}", t_min=START + pd.Timedelta(days=d, hours=k), day=START + pd.Timedelta(days=d), is_control=k >= 2, episode=1))
    return pd.DataFrame(rows).sort_values("t_min", kind="stable", ignore_index=True)


def test_day_window_chi_ngay_d_va_assert_cut():
    stream = fake_stream()
    day = START + pd.Timedelta(days=1)
    dw = day_window(stream, day)
    assert dw["day"].eq(day).all() and len(dw) == 4
    tau = tau_end(dw)
    assert tau == dw["t_min"].max()
    history, current = observe(dw, tau, 1)
    assert_w1_cut(history, current, day, tau)
    bad = pd.concat([stream.loc[stream["day"].eq(START)].head(1), history])
    with pytest.raises(AssertionError):
        assert_w1_cut(bad, current, day, tau)
    with pytest.raises(AssertionError):
        assert_w1_cut(stream, stream, day, stream["t_min"].max())


def test_day_window_luong_chua_sap_thi_loi():
    with pytest.raises(ValueError):
        day_window(fake_stream().iloc[::-1], START)


@pytest.mark.parametrize("n_io,n_ctrl,ok", [(4, 5, False), (5, 4, False), (5, 5, True)])
def test_valid_day_bien(n_io, n_ctrl, ok):
    io, ctrl, _ = accounts(n_io, n_ctrl)
    current = pd.DataFrame(dict(accountid=io + ctrl, is_control=[False] * n_io + [True] * n_ctrl))
    out = valid_day(current, W1["valid_day"]["min_io"], W1["valid_day"]["min_ctrl"])
    assert out == dict(n_io=n_io, n_ctrl=n_ctrl, eligible=ok)


# --- TRIV trên DW1 ---
@pytest.fixture(scope="module")
def small_modes():
    _, _, modes = world_jobs(SEED, 0, float(SMALL["gamma_shape"]), SMALL, T13)
    return modes


@pytest.mark.parametrize("p1_on", [True, False])
def test_triv_dw1_auc_days_bang_0_5(small_modes, p1_on):
    from scripts.run_t13 import seconds_stream
    stream = small_modes["seckin_u0"][2]["stream"]
    stream = stream if p1_on else seconds_stream(stream)
    day = START + pd.Timedelta(days=6)
    dw = day_window(stream, day)
    tau = tau_end(dw)
    _, current = observe(dw, tau, 1)
    rows = w1_trivial_rows(current, w1_scores_fn(p1_on, tau), range(3))
    by = {row["method"]: row for row in rows}
    assert len(rows) == 2 * len(W1_SCORES) + 1 and "TRIV_best" in by
    for score in ("days_episode", "days_history"):
        assert by[f"TRIV_{score}_high"]["auc"] == pytest.approx(0.5, abs=1e-12)


def test_triv_luong_nhieu_ngay_thi_loi(small_modes):
    stream = small_modes["seckin_u0"][2]["stream"]
    tau = stream["t_min"].max()
    with pytest.raises(AssertionError):
        w1_trivial_rows(stream, w1_scores_fn(True, tau), range(3))


# --- S4(i) ---
def decide(diffs):
    index = pd.Index(range(len(diffs)), name="data_seed")
    return s4_i_decision(pd.Series(diffs, index=index, dtype=float), pd.Series(0.0, index=index), W1)


def test_s4_i_dat_qua_ve_mean():
    out = decide(0.05 + np.linspace(-0.01, 0.01, 25))
    assert out["mean_lt_0_10"] and not out["ci_contains_0"] and out["passed"] and out["verdict"] == "đạt"


def test_s4_i_dat_qua_ve_ci():
    out = decide([2.2, -1.8] * 13)
    assert out["mean_diff"] == pytest.approx(0.2) and not out["mean_lt_0_10"] and out["ci_contains_0"] and out["passed"]


def test_s4_i_khong_dat():
    out = decide(0.2 + np.linspace(-0.01, 0.01, 25))
    assert not out["mean_lt_0_10"] and not out["ci_contains_0"] and out["passed"] is False and out["verdict"] == "không đạt"


def test_s4_i_19_cap_khong_ket_luan():
    out = decide([0.0] * 19)
    assert out["passed"] is None and out["verdict"] == "không kết luận" and out["n_pairs"] == 19


# --- S4(ii) ---
def test_s4_ii_dat_khi_ca_hai_vuot():
    assert s4_ii_passed({"sim1": "vượt", "sim2": "vượt"})
    assert not s4_ii_passed({"sim1": "vượt", "sim2": "không kết luận"})
    assert not s4_ii_passed({"sim1": "thua", "sim2": "vượt"})


def test_loco_khong_dung_seed_dang_xet():
    rows = []
    for seed in (1, 2, 3):
        for score in W1_SCORES:
            for direction in ("high", "low"):
                f1 = 0.1
                if seed == 1 and (score, direction) == ("first_seen", "high"):
                    f1 = 0.9
                if seed in (2, 3) and (score, direction) == ("days_history", "low"):
                    f1 = 0.5
                rows.append(dict(method=f"TRIV_{score}_{direction}", data_seed=seed, f1_star=f1, eligible=True))
    values = triv_loco(pd.DataFrame(rows), scores=W1_SCORES)
    assert values[1] == pytest.approx(0.1)  # chọn days_history_low từ seed 2, 3; không dùng first_seen_high = 0,9 của seed 1
    assert values[2] == pytest.approx(0.1)  # chọn first_seen_high (trung bình 0,5 > 0,3)


def test_triv_loco_mac_dinh_giu_4_diem_cu():
    rows = [dict(method=f"TRIV_{score}_high", data_seed=seed, f1_star=0.5 if score == "days_history" else 0.1, eligible=True) for seed in (1, 2) for score in (*W1_SCORES, "active_days")]
    assert triv_loco(pd.DataFrame(rows)).tolist() == [0.1, 0.1]


def test_ket_luan():
    assert conclusion(False, True, W1)["proceed_w1_real"] is False
    out = conclusion(True, False, W1)
    assert out["proceed_w1_real"] is True and out["notify_gvhd_12_12"] and out["text"].startswith("W1 loại được hiệu ứng lấy mẫu")
    assert conclusion(True, True, W1)["proceed_w1_real"] is True
    assert conclusion(None, True, W1)["proceed_w1_real"] is None
    assert conclusion(True, None, W1)["proceed_w1_real"] is None


# --- Tính tất định ---
def test_tat_dinh_mot_seed(tmp_path):
    t13 = dict(T13, world=SMALL)
    specs = run_specs(W1, t13)
    outputs = []
    for run in ("a", "b"):
        per, null = tmp_path / f"{run}_per.csv", tmp_path / f"{run}_null.csv"
        for _, rows, nulls, _ in run_seed(SEED, specs, W1, t13, SMALL["mean_actions_per_day"]):
            append_rows(per, [dict(row, runtime_s=0.0) for row in rows], PER_SEED_COLUMNS)
            append_rows(null, nulls, NULL_COLUMNS)
        outputs.append((per.read_text(encoding="utf-8"), null.read_text(encoding="utf-8") if null.exists() else ""))
    assert outputs[0] == outputs[1]
    frame = pd.read_csv(tmp_path / "a_per.csv")
    assert set(frame["method"]) >= {"B0_K2", "B0_K3", "B1_goc", "B1_chuan", "TRIV_best"}
    assert not frame.columns.str.contains("account").any()
