"""R5-goc: tham số method của p6_rows, SHA256 đầu vào, ghép một-một, H11, H12, bộ nhớ, G10, dòng đọc. Chỉ dùng luồng giả; không cần data/."""
import argparse

import numpy as np
import pandas as pd
import pytest
from test_p6_variants import build_campaign, eligible_mark
from test_w1_ext import old_code

from scripts import run_b1_r5 as r5, run_r5_goc as rg, summarize_gd2 as sg
from src.eval import w1_extras as wx
from src.eval.p6_variants import append_rows, io_marks, p6_rows
from src.eval.protocol_v3 import INCONCLUSIVE, LOSE, WIN
from src.eval.t7_checkpoints import load_config

BASE = "4df98ab12dddf5b80e5e86e8c9ce9fcec7d00a7c"
CFG, T7 = rg.load_cfg(), load_config()
STATE = dict(commit="c")


# 1. Mặc định của p6_rows
def without_time(rows):
    return pd.DataFrame(rows).drop(columns="runtime_s")


def test_mac_dinh_p6_rows_trung_4df98ab(tmp_path):
    old = old_code("src/eval/p6_variants.py", "p6_variants_4df98ab", tmp_path, BASE)
    stream, _, _, checkpoints, _ = build_campaign()
    marks = io_marks(checkpoints, [0.25, 1.0]).to_dict("records")
    assert {bool(mark["eligible"]) for mark in marks} == {True, False}
    for mark in marks:
        a, b = (list(fn(stream, mark, "X", ["main", "without_hashtag", "shuffle_account_day"], [42, 43], 1, T7, "h", set())) for fn in (p6_rows, old.p6_rows))
        pd.testing.assert_frame_equal(without_time(a), without_time(b), check_exact=True)
        assert {row["method"] for row in a} == {"B1_chuan"}
        done = {old.unit_key({key: row[key] for key in old.KEY_COLUMNS}) for row in b}
        assert not list(p6_rows(stream, mark, "X", ["main", "without_hashtag", "shuffle_account_day"], [42, 43], 1, T7, "h", done))


def test_p6_rows_b1_goc_ghi_dung_ten():
    stream, _, _, checkpoints, _ = build_campaign()
    rows = list(p6_rows(stream, eligible_mark(checkpoints), "X", ["main"], [42], 1, T7, "h", set(), method="B1_goc"))
    assert [row["method"] for row in rows] == ["B1_goc"]


# Một lượt trên luồng giả
@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Chiến dịch giả chỉ đủ điều kiện ở q = 100%, nên lượt này dùng q = 1; mốc 25% không đạt có test riêng."""
    cfgs = dict(r5.load_cfgs(), t7=T7)
    data = rg.build_marks(build_campaign(), dict(CFG, q=1.0), cfgs)
    folder, stores = tmp_path_factory.mktemp("r5"), {}
    for protocol, (source, marks) in data.items():
        store = wx.PartStore(folder / protocol, rg.TABLES, STATE)
        stores[protocol] = rg.run_protocol(store, protocol, source, marks, CFG, cfgs, "h")
    return data, stores


def test_luot_chay_du_dong_va_co_null(run):
    data, stores = run
    for protocol, store in stores.items():
        marks, results = data[protocol][1], store.read("results")
        n_ok = int(marks["eligible"].sum())
        assert n_ok and len(results) == 3 * n_ok + (len(marks) - n_ok) and len(store.read("null_g")) == 3 * n_ok
        assert set(results["method"]) == {"B1_goc"} and set(results["protocol"]) == {protocol}


def test_moc_khong_dat_ghi_mot_dong_khong_co_null(tmp_path):
    cfgs = dict(r5.load_cfgs(), t7=T7)
    for protocol, (source, marks) in rg.build_marks(build_campaign(), CFG, cfgs).items():
        store = rg.run_protocol(wx.PartStore(tmp_path / protocol, rg.TABLES, STATE), protocol, source, marks, CFG, cfgs, "h")
        assert not marks["eligible"].any() and len(store.read("results")) == len(marks) == 1 and store.read("null_g").empty


def test_cot_moc_cung_dang_chu_voi_run_p6_vc_va_g10(run, tmp_path):
    """G10 so dạng chữ: cột mốc ghi bởi PartStore trùng cột mốc ghi bởi append_rows của run_p6_vc."""
    data, stores = run
    results = pd.concat([store.read("results") for store in stores.values()], ignore_index=True)
    rows = [dict(dict.fromkeys(rg.COLUMNS, np.nan), **mark, protocol=protocol) for protocol, (_, marks) in data.items() for mark in marks.to_dict("records")]
    append_rows(tmp_path / "ref.csv", rows)
    ref = pd.read_csv(tmp_path / "ref.csv", dtype=str, keep_default_na=False)
    assert rg.gate_marks(results, ref, 1.0)["passed"]
    assert rg.gate_marks(results.assign(n_io=results["n_io"].str.replace("5", "6")), ref, 1.0)["columns_diff"] == ["n_io"]
    assert not rg.gate_marks(results.loc[results["protocol"].eq("GOC")], ref, 1.0)["passed"]


# Bộ nhớ
def test_bo_nho_b1_goc_25_byte_moi_cap():
    cfgs = r5.load_cfgs()
    plan, old = rg.memory_plan(CFG, cfgs), {}
    pairs, edges = r5.pair_counts(cfgs), r5.edge_counts(cfgs)
    for key, value in plan.items():
        old[key] = 800 + (8 * pairs[key] + 400 * edges[key]) / 2**20
        assert value - old[key] == pytest.approx(17 * pairs[key] / 2**20)
    assert round(plan[("GOC", 24)]) == 10821 and round(old[("GOC", 24)]) == 8529


def test_bao_ve_bo_nho_dung_truoc_khi_chay(run, tmp_path):
    data, _ = run
    cfgs = dict(r5.load_cfgs(), t7=T7)
    source, marks = data["GOC"]
    plan = {("GOC", int(episode)): 800.0 for episode in marks["episode"]}
    with pytest.raises(SystemExit, match="BẢO VỆ BỘ NHỚ"):
        rg.run_protocol(wx.PartStore(tmp_path / "x", rg.TABLES, STATE), "GOC", source, marks.loc[marks["eligible"]], CFG, cfgs, "h", plan, lambda: 1000.0)


# 11. SHA256
def test_sha256_nhan_lf_va_crlf_tu_choi_khi_doi_mot_ky_tu(tmp_path):
    text = "a,b\n1,2\n"
    (tmp_path / "x.csv").write_bytes(text.encode())
    files = {"x.csv": rg.lf_sha256(tmp_path / "x.csv")}
    for content, ok in ((text, True), (text.replace("\n", "\r\n"), True), (text.replace("2", "3"), False)):
        (tmp_path / "x.csv").write_bytes(content.encode())
        if ok:
            rg.check_inputs(files, tmp_path)
        else:
            with pytest.raises(SystemExit, match="SHA256"):
                rg.check_inputs(files, tmp_path)
    with pytest.raises(SystemExit, match="thiếu"):
        rg.check_inputs({"khong_co.csv": "0"}, tmp_path)


def test_muoi_tep_dau_vao_trung_config():
    files = CFG["inputs_sha256"]["files"]
    assert len(files) == 10 and CFG["gates"]["G10"]["reference"] in files
    rg.check_inputs(files)


# Ghép với bảng đã có
def test_bang_da_co_ghep_mot_mot():
    """Chỉ kiểm cấu trúc của các bảng đã commit: đủ 6 ô TRIV, B1_chuan và 4 ô B1_goc cũ, ghép một-một."""
    goc, refs, choices = rg.load_refs(CFG)
    assert set(refs["TRIV_LOCO_v4"]) == set(refs["B1_chuan"]) == set(sg.R5_CELLS) == set(choices) and len(goc) == 4
    sizes = {cell: len(sg.pair_units(refs["B1_chuan"][cell], refs["TRIV_LOCO_v4"][cell], "x")[0]) for cell in sg.R5_CELLS}
    assert sizes == {(name, protocol): n for name, n in (("Catalonia", 23), ("Iran_5", 10), ("Russia_5", 6)) for protocol in ("GOC", "VC")}
    for cell, own in goc.items():
        for ref in refs.values():
            sg.pair_units(own, ref[cell], "x")


def p5_table():
    """P5 giả: đợt 1 có mốc q = 25% và mốc theo ngày trùng tau (như Catalonia), kèm q khác và mốc không đạt."""
    row = dict(protocol="GOC", campaign="X", method="days_history", direction="high", n_io=5, n_ctrl=6, eligible=True)
    return pd.DataFrame([
        dict(row, episode=1, checkpoint_type="io_pct", q=0.25, tau="2020-01-01T00:05:00Z", f1_mean20=0.9),
        dict(row, episode=1, checkpoint_type="day", q=np.nan, tau="2020-01-01T00:05:00Z", f1_mean20=0.9),
        dict(row, episode=1, checkpoint_type="io_pct", q=0.5, tau="2020-01-02T00:05:00Z", f1_mean20=0.8),
        dict(row, episode=2, checkpoint_type="io_pct", q=0.25, tau="2020-02-01T00:05:00Z", f1_mean20=0.7),
        dict(row, episode=3, checkpoint_type="io_pct", q=0.25, tau="2020-03-01T00:05:00Z", f1_mean20=0.7, eligible=False),
    ])


def test_loc_p5_truoc_khi_ghep():
    spec, p5 = CFG["sources"]["TRIV_LOCO_v4"], p5_table()
    triv = sg.triv_v4(p5, "X", "GOC", ("days_history", "high"), spec)
    assert triv["episode"].tolist() == [1, 2] and triv["f1"].tolist() == [0.9, 0.7]
    own = triv.assign(f1=[0.5, 0.6])
    assert sg.pair_units(own, triv, "x")[1].to_dict() == {1: 0.9, 2: 0.7}
    # Không lọc checkpoint_type: mốc theo ngày trùng (đợt, tau) làm nhân dòng; phép ghép phải báo lỗi.
    doubled = p5.loc[p5["eligible"] & p5["tau"].isin(own["tau"])].rename(columns=dict(f1_mean20="f1"))[[*sg.UNIT_COLUMNS, "f1"]]
    assert len(own.merge(doubled, on=["episode", "tau"])) == 3
    with pytest.raises(pd.errors.MergeError):
        sg.pair_units(own, doubled, "x")


@pytest.mark.parametrize("harm,message", [(lambda f: f.iloc[1:], "tập đợt"), (lambda f: f.assign(tau="2021-01-01T00:00:00Z"), "tau"), (lambda f: f.assign(n_ctrl=7), "n_ctrl")])
def test_hai_ve_lech_moc_thi_bao_loi(harm, message):
    triv = sg.triv_v4(p5_table(), "X", "GOC", ("days_history", "high"), CFG["sources"]["TRIV_LOCO_v4"])
    with pytest.raises(AssertionError, match=message):
        sg.pair_units(harm(triv), triv, "x")


def test_thieu_leiden_seed_thi_bao_loi():
    rows = pd.DataFrame([dict(episode=1, tau="2020-01-01T00:05:00Z", n_io=5, n_ctrl=5, seed=seed, f1_star=0.1 * seed) for seed in CFG["seeds"]])
    assert sg.unit_f1(rows, CFG["seeds"])["f1"].tolist() == pytest.approx([4.3])
    with pytest.raises(ValueError):
        sg.unit_f1(rows.iloc[1:], CFG["seeds"])


# 8, 9. H11, H12 và dòng đọc
def fake_sides(gap):
    """Ba vế giả của 6 ô; gap: {ô: B1_goc − TRIV}, mặc định −0,2."""
    n, goc, chuan, triv = dict(Catalonia=23, Iran_5=10, Russia_5=6), {}, {}, {}
    for cell in sg.R5_CELLS:
        rng = np.random.default_rng(sg.R5_CELLS.index(cell))
        base = pd.DataFrame(dict(episode=np.arange(1, n[cell[0]] + 1), tau="2020-01-01T00:05:00Z", n_io=5, n_ctrl=5))
        noise = lambda: 0.01 * rng.random(len(base))  # noqa: E731,B023
        triv[cell], chuan[cell] = base.assign(f1=0.9 + noise()), base.assign(f1=0.7 + noise())
        goc[cell] = base.assign(f1=0.9 + gap.get(cell, -0.2) + noise())
    return goc, dict(B1_chuan=chuan, TRIV_LOCO_v4=triv), dict.fromkeys(sg.R5_CELLS, ("days_history", "high"))


def test_h11_h12_du_o_va_gioi_han_russia_5():
    table, reading = sg.summarize_r5(*fake_sides({}), CFG)
    assert table.groupby("family").size().to_dict() == {"H11": 6, "H12": 6} and table["holm_m"].eq(6).all()
    russia = table.loc[table["campaign"].eq("Russia_5") & table["family"].eq("H11")]
    assert russia["p"].tolist() == [0.03125] * 2 and russia["p_holm"].tolist() == [0.0625] * 2 and russia["p_holm_min"].ge(0.0625).all()
    assert reading["H11"]["id"] == "goc_all_lose" and reading["H11"]["read"] == "Kết luận không phụ thuộc cách xử lý Δt = 0."
    assert "read" not in reading["H12"] and len(reading["H12"]["cells"]) == 6


@pytest.mark.parametrize("gap,verdict", [(0.2, WIN), (0.0, INCONCLUSIVE)])
def test_mot_o_khong_thua_thi_bao_gvhd(gap, verdict):
    _, reading = sg.summarize_r5(*fake_sides({("Iran_5", "VC"): gap}), CFG)
    assert reading["H11"]["id"] == "goc_mixed" and reading["H11"]["report_gvhd"] and reading["H11"]["cells"]["Iran_5 VC"] == verdict


def test_dong_doc_goc_phu_thuoc_loai_ci():
    table, _ = sg.summarize_r5(*fake_sides({}), CFG)
    row = table.index[table["family"].eq("H11")][0]
    table.loc[row, ["verdict_t", "ci_dependent"]] = [INCONCLUSIVE, True]
    found = sg.checked_goc(table, CFG)["H11"]
    assert found["id"] == "goc_all_lose" and found["ci_check"]["changed"] and found["ci_check"]["id_t"] == "goc_mixed" and set(found["cells"].values()) == {LOSE}


# Config
def test_config_r5_goc():
    identity = rg.identity_of("run", "GOC", STATE, CFG)
    assert identity["pair_store"] == CFG["common"]["pair_store"] == "edges" and CFG["k_c"] == 13 and CFG["seeds"] == [42, 43, 44]
    assert "paper1-final cần config mới" in CFG["run_note"] and CFG["memory"]["bytes_per_pair"] == 25
    assert {"configs/r5_goc.json", "configs/t9c_b1/d1.json", "configs/w1_ext.json"} <= set(identity["config_sha256"])


@pytest.mark.parametrize("command", [rg.cmd_run, rg.cmd_merge])
def test_lenh_chinh_thuc_tu_choi_khi_ma_khac_tag(monkeypatch, tmp_path, command):
    monkeypatch.setattr(wx, "RUN_TAG", "khong-co")
    monkeypatch.setenv("KLTN_MACHINE", "may_khoa")
    with pytest.raises(SystemExit, match="TỪ CHỐI"):
        command(argparse.Namespace(work_dir=str(tmp_path), output_dir=None, protocol=None), CFG)
    assert not list(tmp_path.iterdir())
