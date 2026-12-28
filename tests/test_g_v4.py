"""G-v4 (Review-2026-12-20 §6.4): neo Russia_5 và W1, gộp seed trước đợt sau, hai họ Holm, ánh xạ giao thức của NullRecorder, cổng kiểm, config."""
import numpy as np
import pandas as pd
import pytest

from scripts import run_b1_r5, run_g_v4
from scripts.run_b1_r5 import NULL_COLUMNS
from scripts.run_g_v4 import GX_COLUMNS, RECORDER_ARGS, ROOT, TABLE4_COLUMNS, cell_row, episode_table, g_excess_table, gate_hashes, gate_unit, load_cfg, make_recorder, null_params, seed_difference, table4, w1_table
from scripts.summarize_qt19 import PATHS, read_json
from src.eval import w1_extras

CFG = load_cfg()
TOL = 5e-5
# Số neo tính từ r5_null_g.csv trước khi chốt config: mean, lo, hi, n_pos, p.
R5 = {"GOC": (0.1629, 0.0521, 0.3237, 5, 0.0625), "VC": (0.2779, 0.1594, 0.4073, 6, 0.03125)}
# Review-2026-12-20 Bảng 5: p_Holm họ 6 ô W1.
W1_HOLM = {("Catalonia", "GOC"): 0.752, ("Iran_5", "GOC"): 0.752, ("Iran_5", "VC"): 0.375, ("Russia_5", "GOC"): 0.3125, ("Russia_5", "VC"): 0.234375}


def fake_null(n=7):
    """g_v4_null_g.csv giả: 2 chiến dịch × 2 giao thức × n đợt, seed 42."""
    rng, rows = np.random.default_rng(1), []
    for campaign in ("Catalonia", "Iran_5"):
        for protocol in ("GOC", "VC"):
            for episode in range(1, n + 1):
                g, null = rng.uniform(0, 1), rng.uniform(0, 0.4)
                rows.append(dict(dict.fromkeys(NULL_COLUMNS, 0), protocol=protocol, campaign=campaign, episode=episode, tau=f"t{episode}", method="B1_chuan", leiden_seed=42, floor=0.3, g=g, g_null_mean=null, above_p95=g > 0.5))
    return pd.DataFrame(rows)[NULL_COLUMNS]


def small(values):
    """values: {đợt: [G vượt null theo seed]}."""
    return pd.DataFrame([dict(episode=e, tau=f"t{e}", leiden_seed=42 + i, g=v, g_null_mean=0.0, floor=0.1, above_p95=True) for e, items in values.items() for i, v in enumerate(items)])


@pytest.fixture(scope="module")
def gx():
    return g_excess_table(fake_null(), CFG)


@pytest.fixture(scope="module")
def t4(gx):
    return table4(gx, CFG)


@pytest.mark.parametrize("protocol", ["GOC", "VC"])
def test_neo_russia5(gx, protocol):
    part = gx.loc[gx["campaign"].eq("Russia_5") & gx["protocol"].eq(protocol)].set_index("role")
    mean3, seed42 = part.loc["main"], part.loc["sensitivity_seed42"]
    mean, lo, hi, n_pos, p = R5[protocol]
    for row in (mean3, seed42):
        assert (row["n"], row["n_pos"], row["verdict"], row["p_sign_flip"], row["p_min"]) == (6, n_pos, "vượt", p, 0.03125)
    assert np.abs(mean3[["mean", "lo", "hi"]].astype(float) - [mean, lo, hi]).max() <= TOL
    assert abs(mean3["mean"] - seed42["mean"]) < 1e-4
    assert (mean3["leiden_seeds"], seed42["leiden_seeds"]) == ("42-44", "42")


def test_neo_w1_holm_va_muc_san():
    w1 = w1_table(CFG).set_index(["campaign", "protocol"])
    assert len(w1) == 6 and w1["holm_m"].eq(6).all()
    for key, value in W1_HOLM.items():
        assert w1.loc[key, "p_holm"] == pytest.approx(value, abs=5e-4)
    assert w1.loc[("Catalonia", "VC"), "p_holm"] < 1e-8
    assert (w1["p"] >= w1["p_min"]).all() and w1.loc[("Russia_5", "VC"), "p_min"] == 2.0**-6
    ref = pd.read_csv(ROOT / "reports/W1/w1_real_per_episode.csv")
    ref = ref.loc[ref["method"].eq("B1_chuan") & ref["mark"].eq("tau_end") & ref["row_kind"].eq("seed")]
    ref = ref.groupby(["campaign", "protocol", "episode"])[["floor", "g"]].mean().groupby(level=[0, 1]).mean().loc[w1.index]
    assert np.allclose(w1[["floor_mean", "g_mean"]].to_numpy(float), ref.to_numpy(), rtol=0, atol=1e-9)


def test_bang_g_excess(gx):
    assert list(gx.columns) == GX_COLUMNS and len(gx) == CFG["expected_rows"]["g_excess"]
    main, extra = gx.loc[gx["role"].eq("main")], gx.loc[gx["role"].eq("sensitivity_seed42")]
    assert len(main) == 6 and main["holm_m"].eq(6).all() and main["p_holm"].notna().all() and set(main["holm_family"]) == {"v4_main"}
    assert len(extra) == 2 and extra["p_holm"].isna().all() and extra["holm_m"].eq(6).all() and set(extra["holm_family"]) == {"v4_seed42"}
    assert gx.loc[gx["p_holm_seed42"].isna(), "campaign"].tolist() == ["Russia_5"] * 2 and extra["p_holm_seed42"].notna().all()
    found = seed_difference(gx, CFG)
    assert found["verdict_differs"] is False and found["max_abs_mean_diff"] < 1e-4


def test_bang_4(t4):
    assert list(t4.columns) == TABLE4_COLUMNS and "p_min" in t4 and len(t4) == CFG["expected_rows"]["table4"] and t4.notna().all().all()
    assert t4["mode"].tolist() == ["v4"] * 6 + ["W1"] * 6
    one = t4["mode"].eq("v4") & t4["campaign"].isin(["Catalonia", "Iran_5"])
    assert set(t4.loc[one, "leiden_seeds_note"]) == {"1 Leiden seed (42)"} and set(t4.loc[~one, "leiden_seeds_note"]) == {"3 Leiden seeds (42–44)"}


def test_gop_seed_truoc_dot_sau():
    table = episode_table(small({1: [0.0, 0.0, 0.9], 2: [0.1]}), 1e-12)
    assert table["value"].mean() == pytest.approx(0.2) and table["value"].mean() != pytest.approx(0.25)


def test_mot_tau_moi_dot_va_dat_ve_0():
    frame = small({1: [0.2, 0.2]})
    frame.loc[1, "tau"] = "khác"
    with pytest.raises(AssertionError, match="1 tau"):
        episode_table(frame, 1e-12)
    assert episode_table(small({1: [5e-13], 2: [-5e-13], 3: [2e-12]}), 1e-12)["value"].tolist() == [0.0, 0.0, 2e-12]
    assert cell_row(small({e: [0.0 if e == 1 else 0.1] for e in range(1, 7)}), [42], CFG)["p_min"] == 2.0**-4


def test_share_above_p95_lay_cot_tho():
    frame = small({e: [0.1] for e in range(1, 5)}).assign(above_p95=[True, False, False, False])
    assert cell_row(frame, [42], CFG)["share_above_p95"] == 0.25


def test_thieu_seed_thi_dung():
    with pytest.raises(AssertionError, match="Leiden seed"):
        cell_row(small({1: [0.1, 0.1], 2: [0.1]}), [42, 43], CFG)


def test_anh_xa_giao_thuc_cua_null_recorder(tmp_path, monkeypatch):
    """D2 main vào là (P6, main), VC là (VC, B1_chuan); cột protocol ghi ra GOC, VC; chỉ dòng B1_chuan; chạy tiếp không ghi lại."""
    accounts = [f"acc{i}" for i in range(12)]
    current = pd.DataFrame(dict(accountid=accounts, is_control=[False] * 5 + [True] * 7))
    monkeypatch.setattr(run_b1_r5, "observe", lambda source, tau, episode: (current, current))
    partition = [set(accounts[:4]), set(accounts[4:8]), set(accounts[8:])]
    mark = dict(episode=1, tau=pd.Timestamp("2020-01-01T00:00:00Z"), q=0.25, checkpoint_type="io_pct", n_io=5, n_ctrl=7)
    path = tmp_path / "null.csv"
    assert RECORDER_ARGS == {"main": ("P6", "main"), "VC": ("VC", "B1_chuan")}
    for _ in range(2):
        recorder = make_recorder(path, CFG)
        for name, method in RECORDER_ARGS.values():
            recorder(name, "X", None, mark, method, 42, partition)
    frame = pd.read_csv(path)
    assert list(frame.columns) == NULL_COLUMNS and not any("account" in column for column in frame.columns)
    assert frame["protocol"].tolist() == [CFG["partitions"]["protocol_labels"][key] for key in RECORDER_ARGS] == ["GOC", "VC"]
    assert set(frame["method"]) == {"B1_chuan"} and set(frame["n_perm"]) == {1000} and set(frame["perm_seed"]) == {0}
    assert "acc" not in path.read_text(encoding="utf-8")


def test_tham_so_null_trung_r5():
    null, r5 = read_json(ROOT / "configs/null.json"), read_json(ROOT / "configs/t9c_b1/d1.json")["null_g"]
    params = null_params(CFG)
    assert params == dict(n_perm=null["null_g"]["n_perm"], seed=null["null_g"]["seed"], quantile=null["null_g"]["quantile"], tolerance=null["reproduction"]["tolerance"])
    assert params == {key: r5[key] for key in params}
    for key in params:
        bad = dict(CFG, null_g=dict(CFG["null_g"], same_as=dict(CFG["null_g"]["same_as"], **{key: -1})))
        with pytest.raises(AssertionError, match="khác của r5"):
            null_params(bad)


def test_cong_3_4():
    history = pd.DataFrame(dict(accountid=["a", "b", "c", "d"]))
    current = pd.DataFrame(dict(accountid=["a", "b", "c"], is_control=[False, False, True]))
    mark, partition = dict(n_io=2, n_ctrl=1), [{"a", "b"}, {"c", "d"}]
    gate_unit(partition, history, current, mark, 1.0, 1e-12, "x")
    bad = [((None, history, current, mark, 1.0), "thiếu"), (([{"a", "b"}], history, current, mark, 1.0), "cổng 3"), ((partition, history, current, dict(n_io=1, n_ctrl=2), 1.0), "cổng 4, tập"), ((partition, history, current, mark, 0.9), "cổng 4, F1")]
    for args, text in bad:
        with pytest.raises(SystemExit, match=text):
            gate_unit(*args, 1e-12, "x")


def test_cong_1(tmp_path):
    path = tmp_path / "X" / "main" / "episode1.parquet"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x")
    good = {"X/main/episode1.parquet": run_g_v4.run_d2.sha256(path)}
    gate_hashes(tmp_path, "X", "main", [1], good)
    for episodes, expected in (([1], {"X/main/episode1.parquet": "0"}), ([1, 2], good)):
        with pytest.raises(SystemExit, match="cổng 1"):
            gate_hashes(tmp_path, "X", "main", episodes, expected)


@pytest.mark.parametrize("dirty, match", [(True, "không sạch"), (False, "thiếu tag")])
def test_run_summarize_tu_choi(monkeypatch, dirty, match):
    monkeypatch.setattr(w1_extras, "code_changes", lambda root: [" M src/x.py"] if dirty else [])
    monkeypatch.setattr(w1_extras, "RUN_TAG", "khong-co")
    monkeypatch.setattr(run_g_v4, "verified_units", lambda cfg: pytest.fail("không được chạy tiếp"))
    for command in (run_g_v4.cmd_run, run_g_v4.cmd_summarize):
        with pytest.raises(SystemExit, match=match):
            command(CFG)


def test_check_khong_tinh_null(monkeypatch, capsys):
    def forbid(*args, **kwargs):
        pytest.fail("check không được tính null hay ghi tệp")
    for target, name in ((run_b1_r5, "null_stats"), (run_g_v4, "NullRecorder"), (run_g_v4, "update_run"), (run_g_v4, "write_csv")):
        monkeypatch.setattr(target, name, forbid)
    monkeypatch.setattr(run_g_v4, "verified_units", lambda cfg: [("X", "main", None, [1, 2])])
    run_g_v4.cmd_check(CFG)
    assert "2 đơn vị" in capsys.readouterr().out


def test_config():
    qt20, d2 = read_json(ROOT / PATHS["qt20_config"]), read_json(ROOT / PATHS["d2_config"])
    keys = ("n_boot", "bootstrap_seed", "ci", "min_episodes")
    assert {key: CFG["reading_rule"][key] for key in keys} == {key: qt20[key] for key in keys}
    assert (CFG["partitions"]["leiden_seed"], CFG["partitions"]["q"], CFG["partitions"]["subdir"]) == (d2["seed"], d2["q"], d2["partitions_subdir"])
    assert CFG["null_g"]["params"] == read_json(ROOT / "configs/null.json")["null_g"] and CFG["episode_value"]["zero_tol"] == 1e-12
    assert CFG["expected_rows"] == dict(null_g=66, g_excess=8, table4=12)
    assert set(CFG["cells"]["campaigns"]) == set(read_json(ROOT / PATHS["w1_config"])["campaigns_main"])
