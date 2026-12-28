"""G-v4b (Review-2026-12-26 §4 NH32, §6.4): gộp seed trước đợt sau, cổng kiểm 2–4, Holm chỉ cho B1, dòng cách đọc, run.json đúng của G-v4b. Không cần data/."""
import json
import re

import numpy as np
import pandas as pd
import pytest

from scripts import run_b1_r5, run_d2, run_g_v4, run_g_v4b as gb
from scripts.run_b1_r5 import NULL_COLUMNS
from scripts.summarize_qt19 import PATHS, ROOT, read_json
from src.eval import w1_extras
from src.eval.episode_rule import ABOVE, BELOW, OPEN

CFG = gb.load_cfg()
SEEDS = [42, 43, 44]


def fake_null():
    """g_v4b_null_g.csv giả đủ 594 dòng: khóa, mốc, F1* và dòng B1 seed 42 lấy từ CSV đã commit; g của phần còn lại là số giả."""
    d2 = pd.read_csv(ROOT / CFG["partitions"]["per_episode"])
    d2 = d2.assign(protocol=d2["protocol"].map(CFG["partitions"]["protocol_labels"]))
    grid = d2[["protocol", "campaign", "episode", "tau", "n_io", "n_ctrl"]].merge(pd.DataFrame(dict(method=CFG["null_g"]["methods"])), how="cross").merge(pd.DataFrame(dict(leiden_seed=SEEDS)), how="cross")
    old = pd.read_csv(ROOT / CFG["gates"]["3"]["file"])
    f1 = pd.concat([gb.b1_reference(CFG), gb.t7_reference(CFG), old])[[*gb.UNIT, "f1_star"]]
    grid = grid.merge(f1, on=gb.UNIT, how="left").merge(old[[*gb.UNIT[:3], "method", "g", "g_null_mean"]], on=[*gb.UNIT[:3], "method"], how="left")
    b0 = grid["method"].ne(gb.B1)
    grid.loc[b0, ["g", "g_null_mean"]] = np.column_stack([np.random.default_rng(0).normal(0, 0.05, b0.sum()), np.zeros(b0.sum())])
    fill = {column: 0 for column in NULL_COLUMNS if column not in grid}
    return grid.assign(**fill).assign(config_hash=gb.config_sha(), f1_star=grid["f1_star"].fillna(0.5), floor=0.3, above_p95=False)[NULL_COLUMNS]


@pytest.fixture(scope="module")
def null():
    return fake_null()


@pytest.fixture(scope="module")
def gx(null):
    return gb.g_excess_table(null, CFG)


# --- Gộp seed ---
def small(values):
    return pd.DataFrame([dict(episode=e, tau=f"t{e}", leiden_seed=s, g=v, g_null_mean=0.0, floor=0.1, above_p95=True) for e, items in values.items() for s, v in items.items()])


def test_gop_seed_truoc_dot_sau():
    row = run_g_v4.cell_row(small({1: {42: 0.0, 43: 0.0, 44: 0.9}, 2: {42: 0.1, 43: 0.1, 44: 0.1}}), SEEDS, CFG)
    assert (row["n"], row["mean"]) == (2, pytest.approx(0.2)) and row["median"] == pytest.approx(0.2)


@pytest.mark.parametrize("change", ["thiếu", "thừa"])
def test_phai_du_dung_3_seed(null, change):
    pick = null["campaign"].eq("Iran_5") & null["protocol"].eq("VC") & null["method"].eq("B1_chuan") & null["leiden_seed"].eq(44)
    row = null.loc[pick].head(1)
    bad = null.drop(row.index) if change == "thiếu" else pd.concat([null, row.assign(leiden_seed=45)])
    with pytest.raises(AssertionError, match="Leiden seed"):
        gb.g_excess_table(bad, CFG)
    with pytest.raises(SystemExit, match="thiếu, thừa dòng"):
        gb.check_null(bad, CFG)


# --- Cổng ---
def test_cong_dat_voi_so_da_commit(null):
    gb.check_null(null, CFG)


@pytest.mark.parametrize("label, method, seed, column, delta", [("cổng 2", "B1_chuan", 43, "f1_star", 1e-8), ("cổng 2", "B1_chuan", 44, "f1_star", np.nan), ("cổng 3", "B1_chuan", 42, "g", 1e-11), ("cổng 3", "B1_chuan", 42, "g_null_mean", 1e-11), ("cổng 4", "B0_K2", 42, "f1_star", 1e-8), ("cổng 4", "B0_K3", 44, "f1_star", 1e-8), ("cổng 1", "B0_K3", 44, "n_io", 1)])
def test_cong_bao_loi_khi_doi_mot_gia_tri(null, label, method, seed, column, delta):
    index = null.index[null["protocol"].eq("GOC") & null["method"].eq(method) & null["leiden_seed"].eq(seed)][3]
    bad = null.copy()
    bad.loc[index, column] = bad.loc[index, column] + delta
    with pytest.raises(SystemExit, match=label):
        gb.check_null(bad, CFG)


def test_sai_config_hash_thi_dung(null):
    with pytest.raises(SystemExit, match="không cùng config"):
        gb.check_null(null.assign(config_hash="khác"), CFG)


# --- Bảng ---
def test_bang_g_excess(gx):
    assert list(gx.columns) == gb.GX_COLUMNS and len(gx) == 18 and gx["n_leiden_seeds"].eq(3).all()
    b1, b0 = gx.loc[gx["method"].eq("B1_chuan")], gx.loc[gx["method"].ne("B1_chuan")]
    assert len(b1) == 6 and b1[["p_holm", "seed_mean_range"]].notna().all().all() and b1["holm_m"].eq(6).all()
    assert len(b0) == 12 and b0[["p_holm", "holm_m", "holm_family", "seed_mean_range"]].isna().all().all() and b0["p_sign_flip"].notna().all()


def test_russia5_va_w1_khop_g_v4(gx):
    table, old = gb.table4(gx, CFG), pd.read_csv(ROOT / CFG["table4"]["previous"])
    assert len(table) == 12 and set(table["leiden_seeds_note"]) == {"3 Leiden seeds (42–44)"}
    pick = lambda frame: frame.loc[frame["mode"].eq("W1") | frame["campaign"].eq("Russia_5")].reset_index(drop=True)  # noqa: E731
    skip = ["p_holm"]  # p_Holm của Russia_5 dưới v4 phụ thuộc 4 ô giả
    pd.testing.assert_frame_equal(pick(table).drop(columns=skip), pick(old).drop(columns=skip), check_dtype=False, rtol=0, atol=1e-12)
    w1 = table["mode"].eq("W1")
    assert np.allclose(table.loc[w1, "p_holm"], old.loc[old["mode"].eq("W1"), "p_holm"], rtol=0, atol=1e-12)


def test_w1_khac_bang_cu_thi_dung(gx, monkeypatch):
    real = run_g_v4.table4
    monkeypatch.setattr(run_g_v4, "table4", lambda g, cfg: real(g, cfg).assign(g_mean=lambda t: t["g_mean"] + 1e-9))
    with pytest.raises(AssertionError, match="Phần W1"):
        gb.table4(gx, CFG)


def test_seed_mean_range(null):
    bad = null.copy()
    pick = bad["campaign"].eq("Iran_5") & bad["protocol"].eq("GOC") & bad["method"].eq("B1_chuan")
    bad.loc[pick & bad["leiden_seed"].eq(43), "g"] += 0.3
    bad.loc[pick & bad["leiden_seed"].eq(44), "g"] -= 0.1
    row = gb.g_excess_table(bad, CFG).set_index(["method", "campaign", "protocol"]).loc[("B1_chuan", "Iran_5", "GOC")]
    assert row["seed_mean_range"] == pytest.approx(0.4)


# --- Cách đọc ---
def with_verdicts(gx, new_b0):
    """Đặt verdict B0 mới: {(phương pháp, chiến dịch, giao thức): verdict}, còn lại chưa kết luận; B1 giữ verdict của G-v4."""
    table = gx.copy()
    fresh = table["method"].ne("B1_chuan") & table["campaign"].ne("Russia_5")
    table.loc[fresh, "verdict"] = OPEN
    table.loc[table["method"].eq("B1_chuan"), "verdict"] = ABOVE
    for (method, campaign, protocol), verdict in new_b0.items():
        table.loc[table["method"].eq(method) & table["campaign"].eq(campaign) & table["protocol"].eq(protocol), "verdict"] = verdict
    return table


UP, DOWN = {("B0_K2", "Iran_5", "VC"): ABOVE}, {("B0_K3", "Catalonia", "GOC"): BELOW}


@pytest.mark.parametrize("cells, line, flagged", [({}, "B0_open", 0), (DOWN, "B0_below", 1), (UP, "B0_above", 1), ({**UP, **DOWN}, "B0_above", 2)])
def test_dong_doc_b0(gx, cells, line, flagged):
    found = gb.reading(with_verdicts(gx, cells), CFG)
    assert found["B0"]["line"] == line and found["B0"]["read"] == CFG["reading_prespecified"][line]["read"]
    assert found["B0"]["n_new_cells"] == 8 and len(found["B0"]["new_cells_flagged"]) == flagged
    assert found["B1"]["line"] == "B1_same"


def test_dong_doc_b1_doi_verdict(gx):
    found = gb.reading(with_verdicts(gx, {("B1_chuan", "Iran_5", "GOC"): OPEN}), CFG)["B1"]
    assert found["line"] == "B1_changed" and len(found["cells"]) == 6
    assert [cell["campaign"] for cell in found["cells"] if cell["verdict"] != cell["verdict_g_v4"]] == ["Iran_5"]


def test_russia5_b0_da_biet_bao_rieng(gx):
    """4 ô Russia_5 đúng như config ghi và không ảnh hưởng dòng đọc, kể cả ô 'dưới'."""
    found = gb.reading(with_verdicts(gx, {}), CFG)["B0"]
    known = {(cell["method"], cell["protocol"]): cell for cell in found["known_russia5"]}
    assert len(known) == 4 and {key for key, cell in known.items() if cell["verdict"] != OPEN} == {("B0_K3", "VC")}
    cell = known[("B0_K3", "VC")]
    assert (cell["verdict"], cell["n"], cell["p_sign_flip"]) == (BELOW, 6, 0.03125) and cell["mean"] == pytest.approx(-0.0061, abs=5e-5)
    assert found["line"] == "B0_open"


# --- Phân cụm ---
MARK = dict(episode=1, q=0.25, tau=pd.Timestamp("2020-01-01T00:00:00Z"), n_io=1, n_ctrl=1)


@pytest.mark.parametrize("protocol, name", [("main", "p6_rows"), ("VC", "method_rows")])
def test_phan_cum_mot_lan_va_chay_tiep(tmp_path, monkeypatch, protocol, name):
    calls = []

    def fake(*args, partition_fn=None):
        seeds = args[4] if name == "p6_rows" else args[6]
        calls.append(list(seeds))
        for seed in seeds:
            partition_fn("x", seed, [{"a"}, {"b", str(seed)}])
            yield dict(seed=seed, f1_star=0.5)

    monkeypatch.setattr(gb, name, fake)
    paths = {seed: tmp_path / f"s{seed}" / "episode1.parquet" for seed in (43, 44)}
    run = lambda refs: gb.ensure_partitions(protocol, None, MARK, "Iran_5", paths, refs, dict(cap_k_p6=dict(Iran_5=1)), {}, 1e-9)  # noqa: E731
    with pytest.raises(SystemExit, match="cổng 2"):
        run({43: 0.5, 44: 0.6})
    assert not any(path.exists() for path in paths.values())  # một seed lệch thì không ghi seed nào
    good = {43: 0.5, 44: 0.5}
    assert run(good) is True and run(good) is False and calls == [[43, 44]] * 2
    assert run_d2.read_partition(paths[44], MARK, 44) == [{"a"}, {"b", "44"}]
    paths[44].write_bytes(b"x")  # tệp hỏng: chạy lại cả hai seed
    assert run(good) is True and len(calls) == 3


def test_recorder_ghi_b1_va_b0(tmp_path, monkeypatch):
    accounts = [f"acc{i}" for i in range(12)]
    current = pd.DataFrame(dict(accountid=accounts, is_control=[False] * 5 + [True] * 7))
    monkeypatch.setattr(run_b1_r5, "observe", lambda source, tau, episode: (current, current))
    mark, path = dict(MARK, checkpoint_type="io_pct", n_io=5, n_ctrl=7), tmp_path / "null.csv"
    recorder = gb.make_recorder(path, CFG)
    for seed in SEEDS:
        recorder("P6", "X", None, mark, "main", seed, [set(accounts[:4]), set(accounts[4:])])
    frame = pd.read_csv(path)
    assert len(frame) == 9 and set(frame["method"]) == set(CFG["null_g"]["methods"]) and set(frame["config_hash"]) == {gb.config_sha()}
    assert not any("account" in column for column in frame) and "acc" not in path.read_text(encoding="utf-8")


# --- run.json, bảo vệ, config ---
def test_run_json_la_cua_g_v4b(tmp_path):
    path, state = tmp_path / "run.json", dict(commit="c", tags=[], run_tag=None, code_dirty=False)
    old = read_json(ROOT / "reports/G_v4/run.json")
    for part in ("run", "summarize"):
        gb.write_run(path, part, state, CFG, rows=1)
        found = read_json(path)
        assert (found["task"], found["tag"], found["config"], found["config_sha256"]) == ("G-v4b", "g-v4-v2", "configs/g_v4b.json", gb.config_sha())
        assert all(found[key] != old[key] for key in ("task", "tag", "config", "config_sha256", "review"))
        assert part in found and not re.search(r"[A-Za-z]:[\\/]|Users|/home/", path.read_text(encoding="utf-8"))
    for key in ("task", "tag", "config", "config_sha256"):
        path.write_text(json.dumps(dict(found, **{key: old[key]})), encoding="utf-8")
        with pytest.raises(SystemExit, match=key):
            gb.check_run(path, CFG)


@pytest.mark.parametrize("dirty, match", [(True, "không sạch"), (False, "thiếu tag")])
def test_run_summarize_tu_choi(monkeypatch, dirty, match):
    monkeypatch.setattr(w1_extras, "code_changes", lambda root: [" M src/x.py"] if dirty else [])
    monkeypatch.setattr(w1_extras, "RUN_TAG", "khong-co")
    monkeypatch.setattr(run_g_v4, "verified_units", lambda cfg: pytest.fail("không được chạy tiếp"))
    for command in (gb.cmd_run, gb.cmd_summarize):
        with pytest.raises(SystemExit, match=match):
            command(CFG)


def test_check_khong_tinh_so_moi(monkeypatch, capsys):
    def forbid(*args, **kwargs):
        pytest.fail("check không được phân cụm, tính null hay ghi tệp")
    for target, name in ((run_b1_r5, "null_stats"), (gb, "NullRecorder"), (gb, "ensure_partitions"), (gb, "write_run"), (gb, "write_csv")):
        monkeypatch.setattr(target, name, forbid)
    monkeypatch.setattr(run_g_v4, "verified_units", lambda cfg: [("X", "main", None, [1, 2])])
    gb.cmd_check(CFG)
    assert "2 đơn vị" in capsys.readouterr().out


def test_config():
    text = (ROOT / PATHS["g_v4b_config"]).read_text(encoding="utf-8")
    assert '{"file"' in text and '"key"' not in json.dumps(CFG)  # mọi tham chiếu đã phân giải
    qt20, d2 = read_json(ROOT / PATHS["qt20_config"]), read_json(ROOT / PATHS["d2_config"])
    assert {key: CFG["reading_rule"][key] for key in ("n_boot", "bootstrap_seed", "ci", "min_episodes")} == {key: qt20[key] for key in ("n_boot", "bootstrap_seed", "ci", "min_episodes")}
    assert (CFG["partitions"]["leiden_seed"], CFG["partitions"]["q"], CFG["partitions"]["subdir"]) == (d2["seed"], d2["q"], d2["partitions_subdir"])
    assert run_g_v4.null_params(CFG) == run_g_v4.null_params(run_g_v4.load_cfg()) and CFG["null_g"]["b0_clusters"] == [2, 3]
    assert CFG["cells"]["seeds"] == [CFG["partitions"]["leiden_seed"], *CFG["new_partitions"]["seeds"]] == SEEDS
    assert CFG["tag"] == "g-v4-v2" and PATHS["g_v4b_output_dir"] == "reports/G_v4b"
    for path in ("verify_sha256_from", "per_episode"):
        assert (ROOT / CFG["partitions"][path]).is_file()


def test_csv_khong_co_cot_dinh_danh(null, gx):
    for frame in (null, gx, gb.table4(gx, CFG)):
        assert not [column for column in frame.columns if re.search("account|user|post", column)]
