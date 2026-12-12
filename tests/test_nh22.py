"""NH22 (Review-2026-12-05 §4): đếm cặp Δt = 0, khớp EdgePairs, đếm theo nhãn, tái tạo mốc T13, không có ID, reports/T13 không đổi."""
import numpy as np
import pandas as pd
import pytest

from scripts import diagnose_nh22 as nh22
from scripts.run_t13 import PATHS, ROOT, load_config as load_t13
from src.eval.t7_checkpoints import checkpoint_pairs

NCFG, T13 = nh22.load_nh22_config(), load_t13()
T13_DIR = ROOT / PATHS["t13_output_dir"]
RESULTS = T13_DIR / NCFG["source_t13"]["results"]
TOL = NCFG["zero_tolerance"]["check_p1_off_minutes"]


def edge_pairs(rows, seconds):
    """rows: (tài khoản, giây, nội dung). seconds = False: làm tròn xuống phút nguyên như p1 = on; True: phút số thực như p1 = off."""
    events = pd.DataFrame(rows, columns=["user_id", "timestamp", "content_id"]).assign(action_type="retweet")
    events["timestamp"] = events["timestamp"] / 60.0 if seconds else events["timestamp"] // 60
    return checkpoint_pairs(events, ["retweet"], 1e6)["retweet"]


def random_pairs(seed=0):
    rng = np.random.default_rng(seed)
    rows = [(f"u{rng.integers(8)}", int(rng.integers(0, 900)), f"c{rng.integers(5)}") for _ in range(150)]
    return edge_pairs(rows, seconds=False), {f"u{k}": k >= 3 for k in range(8)}


def test_cung_phut_mot_cap_khac_giay_khong_co():
    rows = [("u1", 600, "c"), ("u2", 630, "c"), ("u3", 900, "c")]
    control = {"u1": False, "u2": True, "u3": True}
    on, off = nh22.count_layer(edge_pairs(rows, False), control), nh22.count_layer(edge_pairs(rows, True), control, TOL)
    assert (on["n_zero_pairs"], on["n_zero_pairs_io_ctrl"], on["n_edges_zero_only"]) == (1, 1, 1)
    assert off["n_zero_pairs"] == off["n_zero_pairs_tol"] == off["n_edges_any_zero"] == 0
    assert pd.isna(on["n_zero_pairs_tol"])


def test_canh_khop_edge_pairs():
    pairs, control = random_pairs()
    counts = nh22.count_layer(pairs, control)
    assert 0 < counts["n_zero_pairs"] < counts["n_pairs"]
    assert counts["n_edges_zero_only"] == int(pairs.zero_only().sum())
    assert counts["n_edges"] - counts["n_edges_zero_only"] == pairs.nonzero().n_edges
    assert counts["n_pairs"] - counts["n_zero_pairs"] == len(pairs.nonzero())


def test_tong_theo_nhan_bang_n_zero_pairs():
    pairs, control = random_pairs(1)
    counts = nh22.count_layer(pairs, control)
    expected = {"io_io": 0, "io_ctrl": 0, "ctrl_ctrl": 0}
    for edge, (u, v) in enumerate(zip(pairs.edge_u, pairs.edge_v)):
        kind = ["io_io", "io_ctrl", "ctrl_ctrl"][control[pairs.ids[u]] + control[pairs.ids[v]]]
        expected[kind] += int((pairs.delta[pairs.starts[edge]:pairs.starts[edge + 1]] == 0).sum())
    assert {label: counts[f"n_zero_pairs_{label}"] for label in expected} == expected
    assert sum(expected.values()) == counts["n_zero_pairs"] and min(expected.values()) > 0


def test_lop_rong():
    counts = nh22.count_layer(edge_pairs([("u1", 0, "c"), ("u2", 0, "d")], True), {"u1": False, "u2": True}, TOL)
    assert counts["n_pairs"] == counts["n_edges"] == counts["n_zero_pairs"] == 0 and np.isnan(counts["share_zero_pairs"])


def test_dung_sai_lech_thi_bao_loi():
    with pytest.raises(AssertionError):
        nh22.count_layer(edge_pairs([("u1", 0, "c"), ("u2", 1, "c")], True), {"u1": False, "u2": True}, 0.1)


def fake_identity(beta_chuan, f1_chuan, zero):
    """Một mốc giả: n_zero_pairs = zero, mọi chỉ số 0,5 trừ f1_star và beta_hashtag của B1_chuan."""
    key = dict(scenario="sim1", mode="clean", p1_methods="off", data_seed=1, checkpoint_type="q", q=0.25, tau="2020-01-03T00:00:00Z")
    counts = dict.fromkeys(nh22.COUNT_COLUMNS, 0)
    counts.update(n_pairs=10, n_zero_pairs=zero, n_zero_pairs_io_io=zero)
    pairs = nh22.pairs_frame([dict(key, tau_rel_t0=10.0, eligible=True, pre_t0=False, layer="hashtag", n_io=6, n_ctrl=40, share_zero_pairs=zero / 10, n_zero_pairs_tol=zero, **counts)])
    values = dict.fromkeys([*NCFG["identity"]["b1_identical"], *NCFG["identity"]["metrics_beta_identical_extra"]], 0.5)
    values["beta_url"] = np.nan
    rows = pd.DataFrame([dict(key, method="B1_goc", seed=42.0, **values), dict(key, method="B1_chuan", seed=42.0, **{**values, "f1_star": f1_chuan, "beta_hashtag": beta_chuan})])
    identity, bitwise = nh22.identity_table(pairs, rows, NCFG)
    return identity.iloc[0], nh22.build_result(pairs, identity, bitwise, NCFG, {})


def test_co_trung_va_anomalies():
    row, result = fake_identity(0.5, 0.5, 0)
    assert row["f1_identical"] and row["b1_identical"] and row["metrics_beta_identical"] and result["n_anomalies"] == 0
    row, result = fake_identity(0.6, 0.5, 0)
    assert row["b1_identical"] and not row["metrics_beta_identical"] and result["n_anomalies"] == 1
    assert fake_identity(0.5 + 1e-14, 0.5, 0)[1]["n_anomalies"] == 1
    row, result = fake_identity(0.6, 0.7, 3)
    assert not row["f1_identical"] and not row["b1_identical"] and result["n_anomalies"] == 0
    assert result["hypothesis_check"]["b1_identical"]["eligible"] == dict(no_zero_identical=0, no_zero_not_identical=0, zero_identical=0, zero_not_identical=1)
    assert result["clean_off"]["not_f1_identical"]["marks"][0]["n_zero_pairs_by_label"]["io_io"] == 3


@pytest.mark.parametrize("text", ["accountid,n", "x,a00123,1", "hashtag_0001"])
def test_assert_no_ids_bat_duoc_id(text):
    with pytest.raises(AssertionError):
        nh22.assert_no_ids(text, "x")


@pytest.mark.skipif(not RESULTS.is_file(), reason="t13_results.csv nằm ngoài git, không có trên máy này")
def test_tai_tao_mot_the_gioi_khong_id_va_t13_khong_doi(tmp_path):
    before = nh22.tree_hashes(T13_DIR)
    seed, scope = T13["data_seeds"][0], dict(scenarios=[1], combos=[["clean", "on"]])
    t13_rows = nh22.load_t13_rows(RESULTS, T13, NCFG["scope"]["leiden_seed"])
    rows, n_checked = nh22.count_seed(seed, T13, t13_rows, TOL, **scope)
    theirs = t13_rows.loc[t13_rows["scenario"].eq("sim1") & t13_rows["mode"].eq("clean") & t13_rows["p1_methods"].eq("on") & t13_rows["data_seed"].eq(seed)]
    chuan = theirs.loc[theirs["method"].eq("B1_chuan")]
    assert n_checked == len(chuan) > 0
    pairs = nh22.pairs_frame(rows)
    mine = pairs.loc[pairs["layer"].eq("retweet")].set_index(["checkpoint_type", "tau"])[["n_io", "n_ctrl"]].sort_index()
    expected = chuan.loc[chuan["seed"].notna()].set_index(["checkpoint_type", "tau"])[["n_io", "n_ctrl"]].sort_index()
    assert mine.index.tolist() == expected.index.tolist() and np.array_equal(mine.to_numpy(), expected.to_numpy())
    identity, bitwise = nh22.identity_table(pairs, t13_rows, NCFG)
    nh22.write_outputs(tmp_path, pairs, identity, nh22.summary_table(pairs), nh22.build_result(pairs, identity, bitwise, NCFG, {}))
    files = sorted(tmp_path.iterdir())
    assert [path.name for path in files] == sorted(nh22.OUTPUTS[name] for name in ("pairs", "identity", "summary", "result"))
    for path in files:
        nh22.assert_no_ids(path.read_text(encoding="utf-8"), path.name)
    with pytest.raises(RuntimeError):
        nh22.count_seed(seed, T13, theirs.assign(n_io=theirs["n_io"] + 1), TOL, **scope)
    assert nh22.tree_hashes(T13_DIR) == before
