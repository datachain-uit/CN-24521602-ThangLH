"""NH23 (Review-2026-12-12 §4 NH23, §6.4, §6.5): Holm, sign-flip theo hàng, cổng kiểm tái lập R1/R3, số của review và bảng đối chiếu, họ Holm, B2 giả lập, bảo toàn bảng nguồn."""
import itertools
import json

import numpy as np
import pandas as pd
import pytest

from scripts import run_d1
from scripts.summarize_nh23 import gate, load_config, main, r1_build, r1_diffs, r1_sources, r3_diffs, read_table, recorded_compare, source_path
from scripts.summarize_qt19 import assert_no_account_ids, sha256_files
from src.eval.episode_rule import add_holm, holm_adjust, sign_flip_exact, sign_flip_row
from src.eval.protocol_v3 import compare
from src.eval.w1 import load_w1_config

CFG, W1 = load_config(), load_w1_config()
SRC = {name: source_path(spec) for name, spec in CFG["sources"].items() if isinstance(spec, dict)}
OUT = CFG["outputs"]
# Bảng mục E của prompt NH23 (Claude Project tính trên a7a1ec7), trọng số đều: n, âm, 0, dương, mean_d, p, p_holm.
TABLE_E = {
    ("R3", "Catalonia", "GOC"): (33, 33, 0, 0, -0.518, 2.33e-10, 1.40e-9), ("R3", "Catalonia", "VC"): (33, 27, 0, 6, -0.190, 7.13e-6, 3.56e-5),
    ("R3", "Iran_5", "GOC"): (11, 11, 0, 0, -0.634, 0.000977, 0.00391), ("R3", "Iran_5", "VC"): (11, 11, 0, 0, -0.464, 0.000977, 0.00391),
    ("R3", "Russia_5", "GOC"): (7, 7, 0, 0, -0.319, 0.015625, 0.03125), ("R3", "Russia_5", "VC"): (7, 7, 0, 0, -0.206, 0.015625, 0.03125),
    ("R1", "Catalonia", "GOC"): (23, 19, 4, 0, -0.113, 3.81e-6, 2.29e-5), ("R1", "Catalonia", "VC"): (23, 8, 15, 0, -0.051, 0.0078125, 0.0390625),
    ("R1", "Iran_5", "GOC"): (10, 7, 3, 0, -0.321, 0.015625, 0.0625), ("R1", "Iran_5", "VC"): (10, 6, 4, 0, -0.074, 0.03125, 0.09375),
    ("R1", "Russia_5", "GOC"): (6, 6, 0, 0, -0.497, 0.03125, 0.09375), ("R1", "Russia_5", "VC"): (6, 6, 0, 0, -0.399, 0.03125, 0.09375),
}


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("nh23")
    main(["--output-dir", str(out)])
    return out


@pytest.fixture(scope="module")
def tables(run_dir):
    read = lambda name: pd.read_csv(run_dir / OUT[name])
    return dict(r3=read("r3"), r1=read("r1"), diff=read("episode_diff"), summary=json.loads((run_dir / OUT["summary"]).read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def r1_parts():
    cfgs, files, b1_files, _ = r1_sources()
    rows, calls = r1_build(cfgs, files, b1_files, strict=False)  # commit của P5 khác HEAD ở tests: tests sửa sau lượt chạy
    return cfgs["d1"], rows, calls


def row_of(table, family, campaign, protocol):
    part = table.loc[table["holm_family"].eq(family) & table["campaign"].eq(campaign) & table["protocol"].eq(protocol)]
    assert len(part) == 1
    return part.iloc[0]


# 1. Holm, ví dụ tính tay
def test_holm_vi_du_tinh_tay():
    p = [0.01, 0.04, 0.03, 0.005]
    assert np.allclose(holm_adjust(p), [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(holm_adjust(p[::-1]), [0.03, 0.06, 0.06, 0.02][::-1])


# 2. Holm, biên
def test_holm_bien():
    p = np.random.default_rng(0).uniform(0, 1, 20)
    adj = holm_adjust(p)
    assert (adj <= 1).all() and (adj >= p).all()
    assert holm_adjust([0.037])[0] == 0.037
    out = holm_adjust([0.01, np.nan, 0.04])
    assert np.isnan(out[1]) and np.allclose(out[[0, 2]], [0.02, 0.04])
    assert np.isnan(holm_adjust([np.nan, np.nan])).all()
    with pytest.raises(ValueError):
        holm_adjust([0.2, 1.2])


# 3. p_min
@pytest.mark.parametrize("diff, p_min", [(-np.arange(1, 8) / 10, 0.015625), (-np.arange(1, 7) / 10, 0.03125), (np.r_[-np.arange(1, 7) / 10, np.zeros(4)], 0.03125), (np.zeros(3), 1.0)])
def test_p_min(diff, p_min):
    row = sign_flip_row(diff, CFG["zero_tol"])
    assert row["p_min"] == p_min and row["n"] == len(diff)
    if (np.abs(diff) > 0).any():
        assert row["p"] == pytest.approx(p_min)


# 4. Hiệu bằng 0
def brute(x):
    sums = np.array([abs(np.dot(signs, x)) for signs in itertools.product((1, -1), repeat=len(x))])
    return float((sums >= abs(x.sum()) - 1e-12).mean())


@pytest.mark.parametrize("seed", range(6))
def test_hieu_bang_0(seed):
    rng = np.random.default_rng(seed)
    x = np.round(rng.normal(-0.1, 0.3, 12), 3)
    x[rng.choice(12, 4, replace=False)] = 0.0
    assert sign_flip_exact(x) == pytest.approx(sign_flip_exact(x[x != 0]), abs=1e-15) == pytest.approx(brute(x), abs=1e-15)


def test_zero_tol_dem_hieu_rat_nho():
    row = sign_flip_row([-0.2, -0.1, 3e-13, 0.0], CFG["zero_tol"])
    assert (row["n_neg"], row["n_zero"], row["n_pos"], row["p_min"]) == (2, 2, 0, 0.5)


# 5. Tái lập bảng (cổng kiểm) và bọc run_d1.compare
def test_cong_kiem_dat(tables):
    gate_log = tables["summary"]["gate"]
    assert len(gate_log["r3"]) == 8 and len(gate_log["r1"]) == 32
    assert all(cell["passed"] for part in gate_log.values() for cell in part)
    assert run_d1.compare is compare


def test_cong_kiem_dung_khi_lech():
    committed = read_table(SRC["r3_compare"])
    diffs = r3_diffs(read_table(SRC["r3_per_episode"]), W1, CFG)
    bad = committed.copy()
    bad.loc[bad["weighting"].eq("equal").idxmax(), "mean_d"] += 1e-9
    with pytest.raises(AssertionError):
        gate(diffs, bad, W1["comparison"]["method"], W1["comparison"], CFG["gate_tol"])


def test_boc_compare_tra_lai_ham_goc_khi_loi():
    with pytest.raises(RuntimeError):
        with recorded_compare():
            assert run_d1.compare is not compare
            raise RuntimeError
    assert run_d1.compare is compare


def test_r1_ghep_lan_goi_voi_dong(r1_parts):
    d1, rows, calls = r1_parts
    committed = read_table(SRC["r1_compare"])
    assert len(calls) == len(rows) == CFG["r1"]["expected_rows"] == 64
    diffs = r1_diffs(rows, calls, committed, d1, CFG)
    assert len(diffs) == 32
    with pytest.raises(AssertionError):
        r1_diffs(rows, calls[:-1], committed, d1, CFG)
    with pytest.raises(AssertionError):
        r1_diffs(rows, calls[1:] + calls[:1], committed, d1, CFG)


# 6. Số của review §4 NH23 (R3)
@pytest.mark.parametrize("protocol", ["GOC", "VC"])
def test_so_review_r3(tables, protocol):
    r3 = tables["r3"]
    russia, iran, catalonia = (row_of(r3, "R3", c, protocol) for c in ("Russia_5", "Iran_5", "Catalonia"))
    assert round(russia["p"], 4) == 0.0156 and (russia["n_neg"], russia["n"]) == (7, 7)
    assert round(iran["p"], 4) == 0.0010 and (iran["n_neg"], iran["n"]) == (11, 11)
    assert catalonia["p"] < 0.0001
    assert (r3.loc[r3["holm_family"].eq("R3"), "p_holm"] <= 0.03125).all()
    assert all(item["match"] for item in tables["summary"]["review_match"])


# 7. Bảng mục E
@pytest.mark.parametrize("key", list(TABLE_E))
def test_bang_muc_e(tables, key):
    family, campaign, protocol = key
    n, neg, zero, pos, mean_d, p, p_holm = TABLE_E[key]
    row = row_of(tables[family.lower()], family, campaign, protocol)
    assert (row["n"], row["n_neg"], row["n_zero"], row["n_pos"]) == (n, neg, zero, pos)
    assert round(row["mean_d"], 3) == mean_d
    assert row["p"] == pytest.approx(p, rel=5e-3) and row["p_holm"] == pytest.approx(p_holm, rel=5e-3)


def test_r1_p_bang_p_min(tables):
    r1 = tables["r1"].loc[tables["r1"]["holm_family"].eq("R1")]
    assert (r1["p"] == r1["p_min"]).all() and r1["n_pos"].eq(0).all()
    assert r1["verdict"].eq("thua").all() and r1["holm_reject"].sum() == 2


# 8. Họ Holm
def test_ho_holm(tables, run_dir):
    for name in ("r1", "r3"):
        table, raw = tables[name], pd.read_csv(run_dir / OUT[name], dtype=str, keep_default_na=False)
        family = table["holm_family"].notna()
        assert family.sum() == (24 if name == "r1" else 6)
        assert table.loc[family].groupby("holm_family")["holm_m"].agg(lambda s: set(s)).eq({6}).all()
        thai = table.loc[table["campaign"].eq("Thailand") & table["weighting"].eq("equal")]
        assert thai["p"].notna().all() and thai[["p_holm", "holm_m", "holm_reject", "agrees_with_verdict", "holm_family"]].isna().all().all()
        other = table.loc[table["weighting"].ne("equal")]
        assert other[["n_neg", "n_pos", "n_zero", "p", "p_min", "p_holm", "holm_m"]].isna().all().all()
        assert set(raw.loc[raw["holm_m"].ne(""), "holm_m"]) == {"6"}
        assert not any("." in value for column in ("n_neg", "n_pos", "n_zero", "holm_m") for value in raw[column])
        assert set(raw["holm_reject"]) <= {"True", "False", ""}
    assert set(tables["r1"]["holm_family"].dropna()) == {"R1", "D1:TRIV_LOCO_v4", "D1:TRIV_LOCO_v3", "D1:TRIV_days_history_low"}


def test_loco_v4_trung_r1(tables):
    diff = tables["diff"]
    a = diff.loc[diff["family"].eq("R1")].drop(columns=["family", "ref"]).reset_index(drop=True)
    b = diff.loc[diff["family"].eq("D1:TRIV_LOCO_v4")].drop(columns=["family", "ref"]).reset_index(drop=True)
    assert a.equals(b) and tables["summary"]["loco_v4_equals_r1"]


# 9. B2 giả lập (không đọc tệp B2 nào)
def test_b2_gia_lap():
    rng = np.random.default_rng(1)
    rows = [dict(pair=pair, mode=mode, campaign=c, protocol=g) for pair in ("B1_vs_TRIV", "B2_vs_TRIV") for mode in ("v4", "W1") for c in ("Catalonia", "Iran_5", "Russia_5") for g in ("GOC", "VC")]
    frame = pd.DataFrame(rows).assign(p=rng.uniform(0.001, 0.2, len(rows)))
    na = frame.index[(frame["pair"] == "B2_vs_TRIV") & (frame["mode"] == "W1")][0]
    by_mask = add_holm(frame, ["pair", "mode"], in_family=frame.index != na)
    with_nan = add_holm(frame.assign(p=frame["p"].where(frame.index != na)), ["pair", "mode"])
    for out in (by_mask, with_nan):
        sizes = out.loc[out.index != na].groupby(["pair", "mode"])["holm_m"].agg(lambda s: set(s))
        assert sizes.loc[("B2_vs_TRIV", "W1")] == {5} and (sizes.drop(("B2_vs_TRIV", "W1")) == {6}).all()
        assert pd.isna(out.loc[na, "p_holm"]) and pd.isna(out.loc[na, "holm_m"]) and str(out["holm_m"].dtype) == "Int64"
    part = frame.loc[(frame["pair"] == "B1_vs_TRIV") & (frame["mode"] == "v4"), "p"]
    assert np.allclose(by_mask.loc[part.index, "p_holm"], holm_adjust(part))


# 10. Bảo toàn
@pytest.mark.parametrize("name, source", [("r3", "r3_compare"), ("r1", "r1_compare")])
def test_bao_toan_bang_nguon(run_dir, name, source):
    original = SRC[source].read_text(encoding="utf-8").replace("\r\n", "\n")
    new = pd.read_csv(run_dir / OUT[name])
    columns = original.split("\n", 1)[0].split(",")
    assert list(new.columns[:len(columns)]) == columns
    assert new[columns].to_csv(index=False, lineterminator="\n") == original


def test_tep_nguon_va_id(run_dir, tables):
    summary = tables["summary"]
    assert summary["sources_sha256_before"] == summary["sources_sha256_after"]
    assert all(key in summary["sources_sha256_before"] for key in ("reports/W1/w1_compare.csv", "reports/W1/w1_real_per_episode.csv", "reports/T9c/B1/D1/d1_compare_q25.csv", "reports/T9c/D1/d1_p5_presence.csv"))
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    assert sha256_files([root / path for path in summary["sources_sha256_before"]]) == summary["sources_sha256_before"]
    for name in ("r3", "r1", "episode_diff"):
        assert_no_account_ids(pd.read_csv(run_dir / OUT[name]), OUT[name])
    run = json.loads((run_dir / OUT["run"]).read_text(encoding="utf-8"))["parts"]["nh23"]
    assert run["config_tag"] == "nh23-v1" and "config_matches_tag" in run and "code_dirty" in run
