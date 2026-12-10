"""QT19 (Review-2026-12-07 §3.1, §4 QT19): G_excess, ghép cặp theo data seed, quy tắc S4(i) đã chốt (hai vế HOẶC), G thô lệch khi tập đánh giá khác, GOC = VC, không ID tài khoản, tệp nguồn không đổi."""
import json

import numpy as np
import pandas as pd
import pytest

from scripts.summarize_qt19 import ROOT, PATHS, assert_floor_equal_goc_vc, assert_no_account_ids, g_excess, locked_rule_flags, main, mode_diff_table, paired_diff, sha256_files, source_paths
from scripts.summarize_w1_sim import stats_cfg
from src.eval.w1 import load_w1_config

W1 = load_w1_config()
RULE = W1["s4_w1"]["i"]
CFG = stats_cfg(W1["comparison"]["n_boot"], W1["comparison"]["bootstrap_seed"], W1["comparison"]["delta"])
OUTPUTS = ["qt19_ds2_table.csv", "qt19_mode_diff.csv", "qt19_w1_real.csv", "qt19_protocol_diff.csv"]


# 1. G_excess = G − trung bình G của null
def test_g_excess_bang_g_tru_null_mean():
    frame = pd.DataFrame(dict(g=[0.5, -0.2, 0.0], g_null_mean=[0.1, -0.4, 0.3]))
    assert g_excess(frame).tolist() == pytest.approx([0.4, 0.2, -0.3], abs=1e-15)


# 2. Ghép cặp theo data seed: seed thiếu ở một mode bị loại
def test_ghep_cap_loai_seed_thieu():
    a = pd.Series([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], index=[1, 2, 3, 4, 5, 6])
    b = pd.Series([0.0, 0.1, 0.2, 0.3, 0.4, 9.9], index=[1, 2, 3, 4, 5, 7])
    result = paired_diff(a, b, CFG)
    assert result["n_pairs"] == 5
    assert result["mean"] == pytest.approx(0.1, abs=1e-12)


# 3. Quy tắc đã chốt: hai vế nối bằng HOẶC
def test_quy_tac_mot_phia_hai_ve():
    negative = locked_rule_flags(-0.6, -0.7, -0.5, RULE)
    assert negative["pass_clause_mean"] and not negative["pass_clause_ci"] and negative["passes_locked_rule"]
    high = locked_rule_flags(0.2, 0.1, 0.3, RULE)
    assert not high["pass_clause_mean"] and not high["pass_clause_ci"] and high["passes_locked_rule"] is False
    wide = locked_rule_flags(0.2, -0.1, 0.5, RULE)
    assert not wide["pass_clause_mean"] and wide["pass_clause_ci"] and wide["passes_locked_rule"]
    assert negative["ci_within_pm_0_10"]["descriptive_only"] is True
    assert locked_rule_flags(-0.6, -0.7, -0.5, RULE, n_pairs=10, min_pairs=20)["passes_locked_rule"] is None


# 4. Mức sàn và null khác nhau: G thô lệch, G_excess bằng 0
def test_g_tho_lech_g_excess_bang_0():
    seeds = list(range(1, 11))
    rows = []
    for mode, shift, floor, n_eval in (("clean", 0.0, 0.23, 45), ("seckin_u0", -0.5, 0.67, 12)):
        for seed in seeds:
            g, null = 0.1 + 0.01 * seed + shift, 0.13 + 0.005 * seed + shift
            rows.append(dict(scenario="sim0", mode=mode, p1_methods="on", method="B1_chuan", leiden_seed=42, data_seed=seed, n_eval=n_eval, floor=floor, g=g, g_null_mean=null, g_excess=g - null))
    diff = mode_diff_table(pd.DataFrame(rows), [42], CFG, RULE, "B1_chuan")
    raw, exc = diff.loc[diff["metric"].eq("g_raw")].iloc[0], diff.loc[diff["metric"].eq("g_excess")].iloc[0]
    assert raw["mean"] == pytest.approx(-0.5, abs=1e-12)
    assert exc["mean"] == pytest.approx(0.0, abs=1e-12)
    assert bool(raw["floor_mismatch"]) and raw["role"] == "main" and raw["n_pairs"] == 10


# 5. GOC và VC phải cùng tập đánh giá
def test_floor_equal_goc_vc_raise_khi_lech():
    base = dict(campaign="X", episode=1, day="2020-01-01", method="B1_chuan", leiden_seed=42, n_io=6, n_ctrl=10, floor=0.5)
    same = pd.DataFrame([dict(base, protocol="GOC"), dict(base, protocol="VC")])
    assert assert_floor_equal_goc_vc(same)
    with pytest.raises(AssertionError):
        assert_floor_equal_goc_vc(pd.DataFrame([dict(base, protocol="GOC"), dict(base, protocol="VC", floor=0.4)]))
    with pytest.raises(AssertionError):
        assert_floor_equal_goc_vc(pd.DataFrame([dict(base, protocol="GOC")]))


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("qt19")
    w1, ncfg = load_w1_config(), json.loads((ROOT / PATHS["null_config"]).read_text(encoding="utf-8"))
    paths = list(source_paths(w1, ncfg).values())
    before = sha256_files(paths)
    main(["--output-dir", str(out)])
    return out, before, sha256_files(paths)


# 6. Không có cột hay giá trị dạng accountid
def test_khong_co_id_tai_khoan(run_dir):
    out = run_dir[0]
    for name in OUTPUTS:
        assert assert_no_account_ids(pd.read_csv(out / name), name)
    with pytest.raises(AssertionError):
        assert_no_account_ids(pd.DataFrame(dict(accountid=[1])), "x")
    with pytest.raises(AssertionError):
        assert_no_account_ids(pd.DataFrame(dict(node=["1234567890123"])), "x")


# 7. Tệp nguồn không đổi sau khi chạy
def test_tep_nguon_khong_doi(run_dir):
    out, before, after = run_dir
    assert before == after
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))["parts"]["qt19"]
    assert run["sources_sha256_before"] == run["sources_sha256_after"] == before
    s4 = json.loads((out / "qt19_s4.json").read_text(encoding="utf-8"))
    assert s4["s4_i"]["rule_as_locked"]["rule_sidedness"] == "một phía"
    stored = json.loads((ROOT / PATHS["w1_output_dir"] / "w1_s4.json").read_text(encoding="utf-8"))["i"]["descriptive"]["floor_check"]["g_excess_diff"]
    assert np.isclose(s4["s4_i"]["by_metric"]["g_excess"]["mean"], stored["mean_diff"], atol=1e-12)
