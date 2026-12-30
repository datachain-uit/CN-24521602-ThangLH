"""B2-run: các bước của scripts/run_b2.py và scripts/summarize_b2.py trên dữ liệu giả và CSV đã commit (không dùng dữ liệu gốc, không tính chỉ số B2 thật)."""
import json
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from scripts import run_b2, summarize_b2
from scripts.summarize_qt19 import assert_no_account_ids, sha256_files
from scripts.summarize_qt20 import cell_row
from src.eval import w1_extras
from src.eval.episode_rule import OPEN
from src.eval.w1 import g_observed, g_permutation_null

SETUP = run_b2.load_setup()
CFG = SETUP["cfg"]
SPECS = run_b2.config_specs(CFG)
QCFG = summarize_b2.load_cfgs()[1]
NF = SETUP["null"]
NOF = run_b2.nofilter_id(CFG)
EXP = run_b2.expected_counts(CFG, SPECS, SETUP["seeds"])
EXP_ALL = CFG["outputs"]["expected_rows"]
N_RUNS = sum(len(run_b2.runs_of(spec, SETUP["seeds"])) for spec in SPECS.values())


def unit_of(n_io, n_ctrl, **extra):
    return {**dict.fromkeys(run_b2.KEY, ""), "campaign": "X", "protocol": "GOC", "mode": "W1", "role": "main", "episode": 1, "q": np.nan, "n_io": n_io, "n_ctrl": n_ctrl, **extra}


def frames(n_io, n_ctrl, extra_nodes=0):
    ids = [f"i{k}" for k in range(n_io)] + [f"c{k}" for k in range(n_ctrl)]
    current = pd.DataFrame(dict(accountid=pd.array(ids, dtype="string"), is_control=[False] * n_io + [True] * n_ctrl))
    history = pd.concat([current, pd.DataFrame(dict(accountid=pd.array([f"h{k}" for k in range(extra_nodes)], dtype="string"), is_control=True))], ignore_index=True)
    return history, current


def empty_nets():
    return {name: nx.Graph() for name in SPECS}


def all_applicable():
    return {name: (True, "") for name in SPECS}


# --- Số đơn vị, số dòng ---
def test_so_don_vi_tu_bang_dem_1c():
    pre = pd.DataFrame(CFG["pre_registration_counts"]["rows"], columns=CFG["pre_registration_counts"]["columns"])
    v4, w1 = int(pre["v4_n_marks"].sum()), int(pre["w1_n_valid_days"].sum())
    assert (v4, w1, v4 + w1) == (84, 1320, EXP["n_units"])
    assert (v4 + w1) * len(SPECS) == EXP["flag_summary"] and (v4 + w1) * N_RUNS == EXP["per_unit"] and len(SPECS) * 16 == EXP["na_cells"]
    methods = summarize_b2.gx_methods(CFG)
    assert len(methods) == len(set(methods)) == 22 and len(methods) * 16 == EXP["g_excess"] and NOF in methods and f"{NOF}_cc" not in methods


def test_expected_rows_lech_cong_thuc_thi_dung():
    cfg = json.loads(json.dumps(CFG))
    cfg["outputs"]["expected_rows"]["per_unit"]["value"] += 1
    with pytest.raises(SystemExit, match="per_unit"):
        run_b2.expected_counts(cfg, SPECS, SETUP["seeds"])


def test_runs_of_nofilter_khong_co_cc():
    for name, spec in SPECS.items():
        runs = run_b2.runs_of(spec, SETUP["seeds"])
        assert runs[:3] == [("leiden", s) for s in SETUP["seeds"]] and runs[3:] == ([] if name == NOF else [("cc", None)])
    history, current = frames(4, 6)
    rows, vectors = run_b2.score_unit(unit_of(4, 6), history, current, empty_nets(), all_applicable(), SPECS, SETUP["seeds"], NF)
    assert [r["method"] for r in rows if r["config"] == NOF] == [NOF] * 3 and f"{NOF}_cc" not in {key[1] for key in vectors}


@pytest.mark.parametrize("na_names", [(), ("hseq_L6", run_b2.REPO), (NOF,)])
def test_so_dong_ky_vong_cua_dot_khop_so_dong_sinh_ra(na_names):
    cells = {(name, "X", "GOC", "W1"): (name not in na_names, "no_flag_any_unit" if name in na_names else "") for name in SPECS}
    per_unit, nulls, collected = [], [], {}
    for day in ("d1", "d2"):
        history, current = frames(4, 6)
        unit = unit_of(4, 6, day=day)
        rows, vectors = run_b2.score_unit(unit, history, current, empty_nets(), {name: cells[(name, "X", "GOC", "W1")] for name in SPECS}, SPECS, SETUP["seeds"], NF)
        per_unit += rows
        nulls += run_b2.null_rows_unit(rows, NF["n_perm"], NF["seed"])
        for key, pair in vectors.items():
            collected.setdefault(key, []).append(pair)
    found = (len(per_unit), len(nulls), len(run_b2.episode_null_rows(unit, collected, NF)))
    assert found == run_b2.expected_episode_rows(2, "X", "GOC", "W1", cells, SPECS, SETUP["seeds"])


# --- na_cells ---
def flag_frame(rows):
    return pd.DataFrame([dict(config=c, campaign=ca, protocol=p, mode=m, n_flagged=n) for c, ca, p, m, n in rows])


def test_na_cells_hai_ly_do_va_uu_tien():
    rows = [("hseq_L6", "Catalonia", "VC", "W1", 0), ("hseq_L6", "Catalonia", "VC", "W1", 0), ("coRT_a05_k05", "Catalonia", "GOC", "v4", 0), ("coRT_a05_k05", "Catalonia", "GOC", "v4", 0), ("coRT_a10_k05", "Catalonia", "GOC", "v4", 0), ("coRT_a10_k05", "Catalonia", "GOC", "v4", 3), ("hseq_L3", "Catalonia", "VC", "W1", 0), (run_b2.REPO, "Iran_5", "VC", "v4", 0)]
    na = run_b2.na_cells(flag_frame(rows), SPECS, SETUP["k_c"]).set_index(["config", "campaign", "protocol", "mode"])
    assert na.loc[("hseq_L6", "Catalonia", "VC", "W1"), "na_reason"] == "by_design"
    assert na.loc[("coRT_a05_k05", "Catalonia", "GOC", "v4"), "na_reason"] == "no_flag_any_unit"
    assert bool(na.loc[("coRT_a10_k05", "Catalonia", "GOC", "v4"), "applicable"])
    assert na.loc[("hseq_L3", "Catalonia", "VC", "W1"), "na_reason"] == "no_flag_any_unit"
    assert na.loc[(run_b2.REPO, "Iran_5", "VC", "v4"), "na_reason"] == "no_flag_any_unit"


def test_don_vi_rong_trong_o_co_ap_dung_van_duoc_cham():
    history, current = frames(4, 6)
    rows, vectors = run_b2.score_unit(unit_of(4, 6), history, current, empty_nets(), all_applicable(), SPECS, SETUP["seeds"], NF)
    assert len(rows) == N_RUNS
    assert all(row["applicable"] and row["n_flagged"] == 0 and not np.isnan(row["f1_star"]) for row in rows)
    na_rows, _ = run_b2.score_unit(unit_of(4, 6), history, current, empty_nets(), {name: (False, "no_flag_any_unit") for name in SPECS}, SPECS, SETUP["seeds"], NF)
    assert all(not row["applicable"] and np.isnan(row["f1_star"]) and row["na_reason"] == "no_flag_any_unit" for row in na_rows)


# --- Nhiễu số thực ---
def test_toan_cum_don_g_vuot_null_bang_0_va_chua_ket_luan():
    parts = []
    for episode, (n_io, n_ctrl) in enumerate([(10, 20), (7, 13), (5, 30), (12, 9), (6, 6), (9, 40)], 1):
        history, current = frames(n_io, n_ctrl, extra_nodes=3)
        rows, _ = run_b2.score_unit(unit_of(n_io, n_ctrl, episode=episode), history, current, empty_nets(), all_applicable(), SPECS, SETUP["seeds"], NF)
        assert all(row["g_excess"] == 0.0 and not row["above_p95"] for row in rows)
        parts += [dict(episode=episode, day="d", value=row["g_excess"]) for row in rows if row["method"] == "hseq_L3"]
    found = cell_row(pd.DataFrame(parts), QCFG)
    assert (found["verdict"], found["n_pos"], found["mean"]) == (OPEN, 0, 0.0)


def test_catalonia_dot_35_khong_vuot_p95_gia():
    valid = pd.read_csv(run_b2.ROOT / run_b2.PATHS["w1_output_dir"] / "w1_valid_days.csv")
    valid = valid.loc[valid["campaign"].eq("Catalonia") & valid["episode"].eq(35) & valid["valid"].astype(str).eq("True")]
    assert len(valid) == 2 * 11
    for _, days in valid.groupby("protocol"):
        gains, nulls = [], []
        for row in days.to_dict("records"):
            history, current = frames(int(row["n_io"]), int(row["n_ctrl"]))
            population, truth = set(current["accountid"]), set(current.loc[~current["is_control"], "accountid"])
            partition = [{node} for node in sorted(population)]
            gains.append(g_observed(partition, population, truth)[0])
            nulls.append(g_permutation_null(partition, population, truth, NF["n_perm"], NF["seed"]))
        found = run_b2.episode_null_row({}, gains, nulls, NF["quantile"])
        assert found["above_p95"] is False and found["g_excess"] == 0.0


def test_null_luu_tam_trung_ban_khong_luu():
    rng = np.random.default_rng(0)
    history, current = frames(8, 15, extra_nodes=4)
    nodes = sorted(history["accountid"].astype(str))
    nets = empty_nets()
    for name in ("coRT_a05_k05", "coRT_a10_k05", "hseq_L3", run_b2.REPO):
        graph = nx.Graph()
        for _ in range(12):
            u, v = rng.choice(nodes, 2, replace=False)
            graph.add_edge(str(min(u, v)), str(max(u, v)), weight=int(rng.integers(1, 4)))
        nets[name] = graph
    a, _ = run_b2.score_unit(unit_of(8, 15), history, current, nets, all_applicable(), SPECS, SETUP["seeds"], NF, cache=True)
    b, _ = run_b2.score_unit(unit_of(8, 15), history, current, nets, all_applicable(), SPECS, SETUP["seeds"], NF, cache=False)
    strip = lambda rows: [{k: v for k, v in row.items() if k != "runtime_s"} for row in rows]  # noqa: E731
    assert pd.DataFrame(strip(a)).equals(pd.DataFrame(strip(b)))


def test_tai_khoan_khong_gan_co_phai_la_cum_don():
    run_b2.check_unflagged_singletons([{"a", "b"}, {"c"}], {"a", "b"})
    with pytest.raises(AssertionError):
        run_b2.check_unflagged_singletons([{"a", "c"}], {"a"})


# --- cmd_stage_b đầu cuối trên dữ liệu giả (ghi tệp, chạy tiếp, đọc lại bằng summarize_b2) ---
def test_stage_b_dau_cuoi_tren_du_lieu_gia(tmp_path, monkeypatch):
    from types import SimpleNamespace
    def fake_cut(stream, unit, cfg):
        day = pd.Timestamp("2020-01-01", tz="UTC")
        history = gate_history([(a, f"2020-01-01 0{h}:00", p) for a, h, p in (("i0", 1, "p"), ("i1", 1, "p"), ("c0", 2, "q"), ("i0", 2, "q"))], [(a, "2020-01-01 03:00", ["x"]) for a in ("i0", "i1", "c0", "c1", "c2")])
        history["is_control"] = history["accountid"].str.startswith("c")
        return history, history, day, 1
    def fake_plan(campaign, data, valid, cfg, modes, protocols):
        base = dict(campaign=campaign, protocol="GOC", role="main", tau_ts=None, n_io=2, n_ctrl=3)
        w1 = [dict(base, mode="W1", episode=e, day=d, q=np.nan, tau=f"{d}T23:59:00Z") for e, d in ((1, "2020-01-01"), (1, "2020-01-02"), (2, "2020-01-03"))]
        return w1 + [dict(base, mode="v4", episode=1, day="", q=0.25, tau="2020-01-01T05:00:00Z")]
    for name, value in dict(load_data=lambda *a, **k: dict(streams={"GOC": None}), unit_plan=fake_plan, cut_unit=fake_cut, check_reference=lambda *a: None, load_valid_days=lambda: None, reference_units=lambda setup: None, source_files=lambda setup: {}).items():
        monkeypatch.setattr(run_b2, name, value)
    files, flags = run_b2.output_files(tmp_path, CFG), []
    for unit in fake_plan("Iran_5", None, None, CFG, None, None):
        history, current, t0, days = fake_cut(None, unit, CFG)
        nodes = set(history["accountid"])
        flags += run_b2.flag_rows(unit, run_b2.unit_networks(history, t0, days, SPECS), SPECS, nodes, nodes)
    flags = pd.DataFrame(flags, columns=run_b2.FLAG_COLUMNS)
    na = run_b2.na_cells(flags, SPECS, SETUP["k_c"])
    run_b2.write_csv(flags, files["flag_summary"], run_b2.FLAG_COLUMNS)
    run_b2.write_csv(na, files["na_cells"], run_b2.NA_COLUMNS)
    stage_a = dict(code_tag="b2-run-v4", config_tag="b2-v4", runtime_s_by_run={"stage_a": 1.0}, invocations=[])
    files["run"].write_text(json.dumps(dict(experiment="B2", parts=dict(stage_a=stage_a))), encoding="utf-8")
    args = SimpleNamespace(campaigns=["Iran_5"], modes=None, protocols=["GOC"])
    run = lambda: run_b2.cmd_stage_b(args, SETUP, tmp_path, False, files, "t")  # noqa: E731
    run()
    first = {key: files[key].read_text(encoding="utf-8").splitlines() for key in ("per_unit", "null_g")}
    n_app = sum(len(run_b2.runs_of(SPECS[c], SETUP["seeds"])) for c in na.loc[na["applicable"] & na["mode"].eq("W1"), "config"])
    assert len(first["per_unit"]) == 1 + 4 * N_RUNS and len(first["null_g"]) == 1 + (4 + 3) * n_app and n_app > 0
    null = run_b2.read_rows(files["null_g"], run_b2.NULL_COLUMNS)
    assert null.loc[null["level"].eq("episode") & null["mode"].eq("W1"), "tau"].eq("").all() and null.loc[null["mode"].eq("v4"), "tau"].eq("2020-01-01T05:00:00Z").all()
    files["null_g"].write_text("\n".join(first["null_g"][:-1]) + "\n", encoding="utf-8")
    run()
    again = run_b2.read_rows(files["null_g"], run_b2.NULL_COLUMNS)
    assert again.equals(null) and len(run_b2.read_rows(files["per_unit"], run_b2.UNIT_COLUMNS)) == 4 * N_RUNS
    assert json.loads(files["run"].read_text(encoding="utf-8"))["parts"]["stage_b"]["rerun_episodes"] == 1
    run_b2.write_part(files["run"], "summarize", dict(code_tag=run_b2.CODE_TAG), args, {}, "t")
    parts = json.loads(files["run"].read_text(encoding="utf-8"))["parts"]
    assert set(parts) == {"stage_a", "stage_b", "summarize"} and parts["stage_a"] == stage_a and parts["stage_b"]["code_tag"] == parts["summarize"]["code_tag"] == "b2-run-v5"
    per_unit, nulls, _, _, _ = summarize_b2.read_outputs(tmp_path, CFG)
    ep = summarize_b2.episode_table(summarize_b2.unit_table(per_unit), nulls)
    assert len(ep) == 3 * (n_app - 2 * sum(1 for c in na.loc[na["applicable"] & na["mode"].eq("W1"), "config"])) and not ep[["f1", "g", "g_excess", "share_above_p95_episode"]].isna().any().any()


def test_append_rows_trung_tung_byte_voi_run_t13(tmp_path):
    from scripts import run_t13
    rows, nulls = [], []
    for extra in (dict(mode="W1", day="2017-04-28", tau="2017-04-28T23:59:00Z"), dict(mode="v4", q=0.25, tau="2017-05-02T07:31:00Z")):
        history, current = frames(5, 7, extra_nodes=2)
        applicability = all_applicable() | {"hseq_L6": (False, "by_design")}
        rows += run_b2.score_unit(unit_of(5, 7, **extra), history, current, empty_nets(), applicability, SPECS, SETUP["seeds"], NF)[0]
    nulls = run_b2.null_rows_unit(rows, NF["n_perm"], NF["seed"])
    for name, part, columns in (("per_unit", rows, run_b2.UNIT_COLUMNS), ("null_g", nulls, run_b2.NULL_COLUMNS)):
        for half in (part[:10], part[10:]):
            run_b2.append_rows(tmp_path / f"{name}_b2.csv", half, columns)
            run_t13.append_rows(tmp_path / f"{name}_t13.csv", half, columns)
        assert (tmp_path / f"{name}_b2.csv").read_bytes() == (tmp_path / f"{name}_t13.csv").read_bytes()
    blank = [dict(nulls[0], level="episode", day="", tau="")]
    run_b2.append_rows(tmp_path / "blank.csv", blank, run_b2.NULL_COLUMNS)
    assert run_b2.read_rows(tmp_path / "blank.csv", run_b2.NULL_COLUMNS)["tau"].tolist() == [""]
    with pytest.raises(ValueError):
        run_b2.append_rows(tmp_path / "blank.csv", [dict(blank[0], thua=1)], run_b2.NULL_COLUMNS)


# --- LOCO ---
def loco_units(rows):
    return pd.DataFrame([dict(campaign=c, protocol="GOC", mode="v4", role="main", episode=e, unit_id=str(e), config=cfg, method=cfg, clustering="leiden", family=summarize_b2.cfg_family(CFG, cfg), f1_star=f1) for c, cfg, e, f1 in rows])


def na_all(overrides=()):
    rows = [dict(config=c, campaign=ca, protocol=p, mode=m, applicable=True, na_reason="") for c in SPECS for ca in run_b2.campaigns_of(CFG) for p in run_b2.PROTOCOLS for m in run_b2.MODES]
    na = pd.DataFrame(rows)
    for config, campaign, protocol, mode in overrides:
        mask = na["config"].eq(config) & na["campaign"].eq(campaign) & na["protocol"].eq(protocol) & na["mode"].eq(mode)
        na.loc[mask, ["applicable", "na_reason"]] = [False, "no_flag_any_unit"]
    return na


def test_loco_bo_o_khong_ap_dung_va_hoa_theo_chu_cai():
    rows = [(c, cfg, 1, 0.5) for c in ("Iran_5", "Russia_5", "Thailand") for cfg in ("coRT_a05_k05", "coRT_a10_k05", "hseq_L3")]
    rows += [("Iran_5", "coRT_a10_k10", 1, 0.9)]
    loco, choices = summarize_b2.loco_tables(loco_units(rows), na_all([("coRT_a10_k10", "Catalonia", "GOC", "v4")]), CFG)
    assert choices[("B2_coRT_LOCO", "v4", "GOC", "Catalonia")] == "coRT_a05_k05"
    assert choices[("B2_LOCO", "v4", "GOC", "Catalonia")] == "coRT_a05_k05"
    row = loco.set_index(["loco", "mode", "protocol", "campaign", "config"]).loc[("B2_coRT_LOCO", "v4", "GOC", "Catalonia", "coRT_a05_k05")]
    assert row["tied_with"] == "coRT_a10_k05" and row["n_campaigns"] == 3
    assert not loco.set_index(["loco", "mode", "protocol", "campaign", "config"]).loc[("B2_coRT_LOCO", "v4", "GOC", "Catalonia", "coRT_a10_k10"), "candidate"]
    none = na_all([(c, "Catalonia", "GOC", "v4") for c in ("hseq_L3", "hseq_L4", "hseq_L5", "hseq_L6")])
    loco2, choices2 = summarize_b2.loco_tables(loco_units(rows), none, CFG)
    assert choices2[("B2_hseq_LOCO", "v4", "GOC", "Catalonia")] is None
    assert (loco2.loc[loco2["loco"].eq("B2_hseq_LOCO") & loco2["campaign"].eq("Catalonia") & loco2["mode"].eq("v4") & loco2["protocol"].eq("GOC"), "choice"] == run_b2.NA_TEXT).all()
    assert len(loco) == EXP_ALL["loco_choice"]["value"]


# --- Holm ---
def test_holm_bo_o_nan_va_thailand():
    rows = []
    for campaign, p in (("Catalonia", 0.01), ("Iran_5", np.nan), ("Russia_5", 0.03), ("Thailand", 0.02)):
        for protocol in run_b2.PROTOCOLS:
            rows.append(dict.fromkeys(summarize_b2.COMPARE_COLUMNS, np.nan) | dict(pair="B2_coRT_LOCO|TRIV_LOCO", role="chính", mode="W1", protocol=protocol, campaign=campaign, p=p))
    rows.append(dict.fromkeys(summarize_b2.COMPARE_COLUMNS, np.nan) | dict(pair="B2_coRT_LOCO|TRIV_LOCO", role="độ nhạy", mode="W1", protocol="GOC", campaign="Catalonia", p=0.01))
    out = summarize_b2.with_holm(pd.DataFrame(rows), CFG)
    main = out.loc[out["role"].eq("chính") & out["campaign"].ne("Thailand")]
    assert set(main.loc[main["p"].notna(), "holm_m"]) == {4}
    assert out.loc[out["campaign"].eq("Thailand"), "p_holm"].isna().all() and out.loc[out["role"].eq("độ nhạy"), "p_holm"].isna().all()
    assert main.loc[main["p"].isna(), "p_holm"].isna().all()


# --- Nguồn đã commit ---
@pytest.fixture(scope="module")
def refs():
    return summarize_b2.load_refs(strict=False)  # commit của P5 khác HEAD ở tests: tests sửa sau lượt chạy


def test_pool4_chon_days_history_high_o_8_o(refs):
    picks = summarize_b2.pool4_picks(refs, CFG)
    assert len(picks) == 8 and set(picks.values()) == {("days_history", "high")}


def test_cong_kiem_b1_triv_tai_lap_hai_bang_va_nguon_khong_doi(refs):
    before = sha256_files(refs["inputs"])
    log = summarize_b2.gate_b1_triv(refs, CFG)
    assert len(log) == 16 and all(item["passed"] for item in log)
    cell = {(r["mode"], r["protocol"], r["campaign"]): r for r in log}
    assert cell[("W1", "GOC", "Catalonia")]["n"] == 33 and abs(cell[("W1", "GOC", "Catalonia")]["mean_d"] + 0.5176) < 5e-5
    assert cell[("v4", "GOC", "Catalonia")]["n"] == 23 and abs(cell[("v4", "GOC", "Catalonia")]["mean_d"] + 0.1128) < 5e-5
    assert sha256_files(refs["inputs"]) == before


def test_ngay_w1_khop_nguon_b1_triv():
    valid = run_b2.load_valid_days()
    refs = run_b2.reference_units(SETUP)
    for row in valid.to_dict("records"):
        unit = dict(campaign=row["campaign"], protocol=row["protocol"], mode="W1", episode=int(row["episode"]), day=str(row["day"]), tau=str(row["tau_end"]), n_io=int(row["n_io"]), n_ctrl=int(row["n_ctrl"]))
        run_b2.check_reference(unit, refs)
    assert len(valid) == 1320


# --- Quyền riêng tư, điều kiện chạy ---
def test_khong_cot_id_tai_khoan(tmp_path):
    for columns in (run_b2.FLAG_COLUMNS, run_b2.FILTER_COLUMNS, run_b2.NA_COLUMNS, run_b2.WEIGHT_COLUMNS, run_b2.UNIT_COLUMNS, run_b2.NULL_COLUMNS, run_b2.ESTIMATE_COLUMNS, summarize_b2.LOCO_COLUMNS, summarize_b2.COMPARE_COLUMNS, summarize_b2.GX_COLUMNS, summarize_b2.EPISODE_COLUMNS):
        assert assert_no_account_ids(pd.DataFrame(columns=columns), "x")
    with pytest.raises(AssertionError):
        run_b2.write_csv(pd.DataFrame(dict(accountid=["1"])), tmp_path / "x.csv", ["accountid"])


def test_stage_b_tu_choi_khi_thieu_giai_doan_a(tmp_path):
    with pytest.raises(SystemExit, match="giai đoạn A"):
        run_b2.main(["stage-b", "--output-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        run_b2.main(["stage-a", "--output-dir", str(run_b2.ROOT / "reports" / "B2_tmp")])


def test_chay_vao_reports_can_dieu_kien_chung(tmp_path, monkeypatch):
    monkeypatch.setattr(w1_extras, "RUN_TAG", "khong-co")
    monkeypatch.setattr(w1_extras, "code_changes", lambda root: [])
    with pytest.raises(SystemExit, match="thiếu tag khong-co"):
        run_b2.guard(SimpleNamespace(output_dir=None))
    assert run_b2.guard(SimpleNamespace(output_dir=str(tmp_path))) == (tmp_path.resolve(), False)
    with pytest.raises(SystemExit, match="ngoài reports/"):
        run_b2.guard(SimpleNamespace(output_dir=str(run_b2.ROOT / "reports/x")))


def test_sv_decisions_ghi_ra_run_json():
    assert "1e-12" in run_b2.SV_DECISIONS_POST_TAG["1_float_noise"] and "P95" in run_b2.SV_DECISIONS_POST_TAG["1_float_noise"]
    assert json.dumps(run_b2.SV_DECISIONS_POST_TAG, ensure_ascii=False)


# --- Nguồn bài repost (b2-v3, sv_decisions.coretweet_grouping) ---
def repost_frame(rows):
    """rows: (ngày, bài, reposted_accountid)."""
    return pd.DataFrame([dict(post_time=f"2020-01-0{d} 10:00:00+00:00", is_repost=True, reposted_postid=p, reposted_accountid=a) for d, p, a in rows])


def test_repost_source_dem_trong_ngoai_d_prime():
    days = {pd.Timestamp("2020-01-01", tz="UTC"), pd.Timestamp("2020-01-02", tz="UTC")}
    frame = repost_frame([(1, "p1", "a"), (1, "p1", "b"), (3, "p2", "a"), (3, "p2", "c"), (2, "p3", "a"), (2, "p3", " a "), (1, "p4", "x"), (3, "p4", "y")])
    counts = run_b2.repost_source_counts(frame, days)
    assert (counts["n_multi_source"], counts["in_D_prime"], counts["only_outside_D_prime"], counts["n_rows_multi_source"], counts["n_missing_accountid_rows"]) == (3, 2, 1, 6, 0)


def test_repost_source_ghi_nhan_chi_khi_dung_expected():
    params = dict(on_fail="ghi nhận", expected_violations=dict(columns=["in_D_prime", "only_outside_D_prime"], X=[2, 1], missing_accountid_rows=0))
    counts = dict(n_multi_source=3, in_D_prime=2, only_outside_D_prime=1, n_missing_accountid_rows=0)
    assert run_b2.apply_source_rule("X", counts, params)["matches_expected"]
    for bad in (dict(in_D_prime=3), dict(only_outside_D_prime=0), dict(n_missing_accountid_rows=1)):
        with pytest.raises(SystemExit):
            run_b2.apply_source_rule("X", counts | bad, params)
    with pytest.raises(SystemExit):
        run_b2.apply_source_rule("X", counts, params | dict(on_fail="dừng"))
    clean = dict(n_multi_source=0, in_D_prime=0, only_outside_D_prime=0, n_missing_accountid_rows=0)
    assert run_b2.apply_source_rule("Y", clean, dict(on_fail="dừng", expected_violations=dict(columns=["in_D_prime", "only_outside_D_prime"], Y=[0, 0], missing_accountid_rows=0)))["matches_expected"]


def test_expected_violations_cua_config():
    params = CFG["sv_decisions"]["coretweet_grouping"]["params"]
    assert params["on_fail"] == "ghi nhận" and params["check_unique_source"] is True and "assert_unique_source" not in params
    assert {c: params["expected_violations"][c] for c in run_b2.campaigns_of(CFG)} == {"Catalonia": [8, 1], "Iran_5": [0, 0], "Thailand": [39, 4], "Russia_5": [11, 0]}
    assert (run_b2.CONFIG_TAG, run_b2.CODE_TAG) == ("b2-v4", "b2-run-v5")


# --- Cổng kiểm theo định nghĩa của bảng 1c (SV_DECISIONS_POST_TAG 20) ---
def gate_history(rows_repost, rows_posts):
    """rows_repost: (tài khoản, thời điểm, bài); rows_posts: (tài khoản, thời điểm, hashtag list)."""
    rep = [dict(accountid=a, t_min=pd.Timestamp(t, tz="UTC"), is_repost=True, reposted_postid=p, hashtags=[]) for a, t, p in rows_repost]
    post = [dict(accountid=a, t_min=pd.Timestamp(t, tz="UTC"), is_repost=False, reposted_postid=pd.NA, hashtags=h) for a, t, h in rows_posts]
    frame = pd.DataFrame(rep + post)
    frame["accountid"] = frame["accountid"].astype("string")
    frame["day"] = frame["t_min"].dt.floor("D")
    return frame.sort_values("t_min", kind="stable").reset_index(drop=True)


def test_hai_diem_neo_cho_tong_khac_nhau():
    from src.graph.b2_network import coretweet_graphs, raw_weight
    t0 = pd.Timestamp("2020-01-01 12:00", tz="UTC")
    history = gate_history([("a", "2020-01-08 06:00", "p"), ("b", "2020-01-08 06:00", "p"), ("a", "2020-01-08 13:00", "p"), ("c", "2020-01-08 13:00", "p")], [])
    config_sum = raw_weight(coretweet_graphs(history, t0, 7))
    gate = run_b2.gate_counts_1c(history, t0)["cort_1c"]
    assert (config_sum, gate) == (1 + 1, 3)


def test_cap_x_ngay_khac_so_cap_khac_nhau():
    from src.graph.b2_network import hashtag_network
    tags = ["x", "y", "z"]
    posts = [(acc, f"2020-01-0{d} 0{k}:00", [tag]) for acc in ("A", "B") for d in (1, 2) for k, tag in enumerate(tags)]
    history = gate_history([], posts)
    gate = run_b2.gate_counts_1c(history, history["t_min"].min())
    assert gate["hp3_1c"] == 2 and gate["hp5_1c"] == 0
    assert hashtag_network(history, 3)[0].number_of_edges() == 1


def test_cong_kiem_chay_het_roi_moi_dung():
    flags = pd.DataFrame([dict(campaign="Iran_5", protocol="GOC", mode="v4", episode=1, config=c, n_flagged=0, cort_weight_raw=1, hseq_n_pairs=0) for c in SPECS])
    extra = [dict(check="cong_them", found=1, expected=0, passed=False)]
    na = run_b2.na_cells(flags, SPECS, SETUP["k_c"])
    with pytest.raises(AssertionError) as found:
        run_b2.stage_a_gates(flags, na, CFG, SPECS, [dict(campaign="Iran_5", protocol="GOC", episode=1, cort_1c=1, hp3_1c=0, hp5_1c=0)], tuple(EXP[key] for key in ("n_units", "flag_summary", "na_cells")), extra)
    text = str(found.value)
    assert "n_units" in text and "cort_max_1c_and_episode" in text and "hseq_L3_pair_days_1c_max" in text and "row_counts" in text and "cong_them" in text


# --- Cổng nofilter, cổng trùng giai đoạn A trước, phân phối trọng số thô (SV_DECISIONS_POST_TAG 23–25) ---
def graph_of(*edges):
    graph = nx.Graph()
    graph.add_weighted_edges_from(edges)
    return graph


def two_windows():
    """Hai cửa sổ có cặp (a, b) lặp lại: tổng số cạnh cửa sổ = 4, số cặp khác nhau = 3."""
    return [(0, graph_of(("a", "b", 1), ("c", "d", 2))), (1, graph_of(("a", "b", 3), ("b", "c", 1)))]


def gate_flags(mode="v4", **nofilter_over):
    from src.graph.b2_network import coretweet_network
    graphs, rows = two_windows() if mode == "v4" else two_windows()[:1], []
    union = {tuple(sorted(edge)) for _, g in graphs for edge in g.edges()}
    for name, spec in SPECS.items():
        if spec["family"] != "coretweet":
            continue
        net, _ = coretweet_network(graphs, spec["params"]["alpha"], spec["params"]["k_overlap"], spec["variant"])
        row = dict(campaign="X", protocol="GOC", mode=mode, episode=1, day="", config=name, n_edges_raw=sum(g.number_of_edges() for _, g in graphs), n_edges_raw_union=len(union), n_edges_after_filter=net.number_of_edges(), n_flagged=len(run_b2.flagged_nodes(net)))
        rows.append(row | (nofilter_over if name == NOF else {}))
    return pd.DataFrame(rows)


def failed(log):
    return [item["check"] for item in log if not item["passed"]]


def test_cong_nofilter_so_voi_hop_cua_so_khong_voi_tong():
    flags, zero = gate_flags(), {("X", "GOC", "v4"): 0}
    row = flags.set_index("config").loc[NOF]
    assert (row["n_edges_raw"], row["n_edges_raw_union"], row["n_edges_after_filter"]) == (4, 3, 3)
    assert failed(run_b2.nofilter_gates(flags, SPECS, NOF, zero)) == []
    assert failed(run_b2.nofilter_gates(gate_flags(n_edges_after_filter=4), SPECS, NOF, zero)) == ["nofilter_units_union"]
    w1 = {("X", "GOC", "W1"): 0}
    assert failed(run_b2.nofilter_gates(gate_flags("W1"), SPECS, NOF, w1)) == []
    assert failed(run_b2.nofilter_gates(gate_flags("W1", n_edges_raw=5), SPECS, NOF, w1)) == ["nofilter_units_raw"]


def test_cong_nofilter_theo_cua_so():
    from src.graph.b2_network import coretweet_network
    clean = coretweet_network(two_windows(), None, None, "nofilter")[1]
    assert run_b2.count_filtered_windows(clean) == 0
    assert run_b2.count_filtered_windows([clean[0], clean[1] | dict(n_edges_overlap=1)]) == 1
    assert failed(run_b2.nofilter_gates(gate_flags(), SPECS, NOF, {("X", "GOC", "v4"): 1})) == ["nofilter_windows"]


def test_cong_nofilter_don_dieu():
    flags = gate_flags()
    flags.loc[flags["config"].eq(run_b2.REPO), "n_flagged"] = 99
    log = run_b2.nofilter_gates(flags, SPECS, NOF, {("X", "GOC", "v4"): 0})
    assert failed(log) == ["nofilter_monotone_n_flagged"]


def test_unit_networks_hop_cua_so():
    history = gate_history([("a", "2020-01-01 00:00", "p"), ("b", "2020-01-01 00:00", "p"), ("b", "2020-01-09 00:00", "q"), ("a", "2020-01-09 00:00", "q"), ("c", "2020-01-09 00:00", "q")], [("a", "2020-01-02 00:00", ["x"])])
    built = run_b2.unit_networks(history, history["t_min"].min(), 7, SPECS)
    assert (built["n_edges_raw"], built["n_edges_raw_union"], built["nets"][NOF].number_of_edges()) == (4, 3, 3)
    rows = {r["config"]: r for r in run_b2.flag_rows(unit_of(1, 2), built, SPECS, {"a", "b", "c"}, {"a", "b", "c"})}
    assert all(rows[name]["n_edges_raw_union"] == 3 for name, spec in SPECS.items() if spec["family"] == "coretweet") and np.isnan(rows["hseq_L3"]["n_edges_raw_union"])


def test_cong_trung_giai_doan_a_truoc():
    frame = pd.DataFrame(dict(config=["coRT_a05_k05", NOF], n=[1, 2], cot_moi=[7, 8], x=[0.1, np.nan]))
    text = "config,n,x\ncoRT_a05_k05,1,0.1\n"
    gate = lambda f, t: run_b2.prior_gates(dict(flag_summary=f), dict(flag_summary="f.csv"), NOF, read=lambda name: t)[0]  # noqa: E731
    assert gate(frame, text)["passed"] and gate(frame, text.replace("\n", "\r\n"))["passed"]
    changed = gate(frame.assign(n=[3, 2]), text)
    assert not changed["passed"] and (changed["found"], changed["first_bad_line"]) == (1, 2)
    assert not gate(frame, text + "coRT_a05_k10,1,0.1\n")["passed"]


@pytest.mark.parametrize("old, new", [("0.1", "0.2"), ("0.1", "0.10"), ("a05", "a06"), ("config,n", "config,N"), ("0.1\n", "0.1 \n"), ("0.1\n", "0.1\r"), ("0.1\n", "0.1")])
def test_cong_trung_doi_mot_ky_tu_thi_lech(old, new):
    """Chỉ "\\r\\n" → "\\n" được chuẩn hóa; mọi ký tự khác (kể cả khoảng trắng, "\\r" đơn lẻ, thiếu dòng cuối) đều làm cổng lệch."""
    frame, text = pd.DataFrame(dict(config=["coRT_a05_k05"], n=[1], x=[0.1])), "config,n,x\ncoRT_a05_k05,1,0.1\n"
    assert run_b2.prior_gate("f.csv", frame, text)["passed"] and text.count(old) == 1
    assert not run_b2.prior_gate("f.csv", frame, text.replace(old, new))["passed"]


@pytest.mark.parametrize("q, n, extra, passed", [(0.25, 7, "", True), (0.25 + 1e-12, 7, "", True), (0.25 + 1e-6, 7, "", False), (np.nan, 7, "", False), (0.25, 8, "", False), (0.25 + 1e-12, 8, "", False), (0.25, 7, "b,0.5,1\n", False)])
def test_cong_trung_chi_cot_q_duoc_lech(q, n, extra, passed):
    """Cột q lệch tối đa 1e-9; số đếm, tập dòng và thứ tự phải trùng hẳn."""
    found = run_b2.prior_gate("f.csv", pd.DataFrame(dict(config=["a"], q=[q], n=[n])), "config,q,n\na,0.25,7\n" + extra)
    assert found["passed"] is passed and (found["found"] == 0) is passed
    if q == 0.25 + 1e-12 and n == 7:
        assert 0 < found["max_dev"] <= 2e-12
    swapped = run_b2.prior_gate("f.csv", pd.DataFrame(dict(config=["a", "b"], q=[0.25, 0.25], n=[1, 1])), "config,q,n\nb,0.25,1\na,0.25,1\n")
    assert not swapped["passed"] and swapped["found"] == 2


def test_run_json_tach_ban_ghi_theo_tag(tmp_path):
    from types import SimpleNamespace
    path, args = tmp_path / "run.json", SimpleNamespace(command="stage-a")
    old = dict(part="stage_a", code_tag="b2-run-v3", config_tag="b2-v3", runtime_s_by_run={"stage_a": 201.0}, invocations=[dict(started_utc="t0", pid=1)], sources_sha256_before={"f": "cũ"})
    path.write_text(json.dumps(dict(experiment="B2", parts=dict(estimate=dict(code_tag="b2-run-v3"), stage_a=old)), ensure_ascii=False), encoding="utf-8")
    payload = dict(code_tag=run_b2.CODE_TAG, config_tag=run_b2.CONFIG_TAG, sources_sha256_before={"f": "mới"})
    run_b2.write_part(path, "stage_a", payload, args, {"stage_a": 5.0}, "t1")
    parts = json.loads(path.read_text(encoding="utf-8"))["parts"]
    assert set(parts) == {"estimate", "stage_a_b2-run-v3", "stage_a"} and parts["stage_a_b2-run-v3"] == old and parts["estimate"] == dict(code_tag="b2-run-v3")
    new = parts["stage_a"]
    assert (new["code_tag"], new["config_tag"], new["runtime_s_by_run"], len(new["invocations"]), new["sources_sha256_before"]) == ("b2-run-v5", "b2-v4", {"stage_a": 5.0}, 1, {"f": "mới"})
    run_b2.write_part(path, "stage_a", payload, args, {"stage_a": 2.0}, "t2")
    again = json.loads(path.read_text(encoding="utf-8"))["parts"]
    assert set(again) == set(parts) and again["stage_a"]["runtime_s_by_run"] == {"stage_a": 7.0}


def test_phan_phoi_trong_so_tho():
    graphs = [(0, graph_of(("a", "b", 5))), (1, graph_of(("a", "b", 1), ("b", "c", 1), ("a", "c", 1))), (2, graph_of(("a", "b", 1), ("b", "c", 2)))]
    row = run_b2.weight_row("X", "GOC", "v4", 2, run_b2.window_stats(graphs))
    assert (row["n_units"], row["n_windows_with_edges"], row["n_edges_raw"]) == (2, 3, 6)
    assert row["share_weight_eq_1"] == 4 / 6 and row["share_edges_dyad"] == 1 / 6 and row["share_windows_all_equal_weight"] == 2 / 3
    assert (row["weight_p50"], row["weight_p90"], row["weight_p99"], row["weight_max"]) == (1, 5, 5, 5)
    empty = run_b2.weight_row("X", "VC", "W1", 4, [])
    assert empty["n_edges_raw"] == 0 and np.isnan(empty["weight_p50"]) and np.isnan(empty["share_edges_dyad"])
    dist = pd.DataFrame([row], columns=run_b2.WEIGHT_COLUMNS)
    flags = pd.DataFrame([dict(config="coRT_a05_k05", campaign="X", protocol="GOC", mode="v4", n_edges_raw=n) for n in (4, 2)])
    assert failed(run_b2.weight_gates(dist, flags, "coRT_a05_k05", 1)) == []
    assert failed(run_b2.weight_gates(dist, flags.iloc[:1], "coRT_a05_k05", EXP["raw_weight_dist"])) == ["raw_weight_dist_edges", "raw_weight_dist_rows"]


# --- Tổng hợp b2-run-v4: Holm, cột A1/A6, câu đọc định trước (số giả) ---
NOF_SPEC = CFG["sensitivity"]["nofilter"]
ROWS = [row[2] for row in NOF_SPEC["reading_table"]["rows"]]
MAIN_PAIR, NOF_PAIR = "B2_coRT_LOCO|TRIV_LOCO", "B2_coRT_nofilter|TRIV_LOCO"
WIN, LOSE, OPEN_D, NA = summarize_b2.WIN, summarize_b2.LOSE, summarize_b2.INCONCLUSIVE, summarize_b2.NA


def test_holm_nofilter_la_ho_rieng():
    rows = []
    for pair, role in ((MAIN_PAIR, summarize_b2.ROLE_MAIN), (NOF_PAIR, summarize_b2.ROLE_NOFILTER), ("B2_coRT_LOCO|TRIV_LOCO_v4_pool4", summarize_b2.ROLE_SENS)):
        for campaign in run_b2.campaigns_of(CFG):
            for protocol in run_b2.PROTOCOLS:
                p = np.nan if pair == MAIN_PAIR and campaign == "Iran_5" else 0.01
                rows.append(dict.fromkeys(summarize_b2.COMPARE_COLUMNS, np.nan) | dict(pair=pair, role=role, mode="W1", protocol=protocol, campaign=campaign, p=p))
    out = summarize_b2.with_holm(pd.DataFrame(rows), CFG)
    family = out["campaign"].ne("Thailand") & out["p"].notna()
    assert set(out.loc[family & out["pair"].eq(MAIN_PAIR), "holm_m"]) == {4} and set(out.loc[family & out["pair"].eq(NOF_PAIR), "holm_m"]) == {6}
    assert out.loc[out["campaign"].eq("Thailand") | out["role"].eq(summarize_b2.ROLE_SENS), ["p_holm", "holm_m"]].isna().all().all()


def test_holm_g_vuot_null_theo_phuong_phap_x_che_do():
    rows = []
    for method in (NOF, "hseq_L3", f"{run_b2.REPO}_cc"):
        for mode in run_b2.MODES:
            for campaign in run_b2.campaigns_of(CFG):
                ok = not (method == "hseq_L3" and campaign == "Catalonia")
                rows += [dict.fromkeys(summarize_b2.GX_COLUMNS, np.nan) | dict(method=method, mode=mode, protocol=p, campaign=campaign, applicable=ok, p_sign_flip=0.01 if ok else np.nan) for p in run_b2.PROTOCOLS]
    out = summarize_b2.gx_with_holm(pd.DataFrame(rows), CFG)
    family = out["applicable"].astype(bool) & out["campaign"].ne("Thailand")
    assert out.loc[family].groupby("method")["holm_m"].agg(lambda s: set(s)).to_dict() == {NOF: {6}, "hseq_L3": {4}, f"{run_b2.REPO}_cc": {6}}
    assert np.allclose(out.loc[family & out["method"].eq(NOF), "p_holm"], 0.06) and out.loc[~family, ["p_holm", "holm_m"]].isna().all().all()


def test_cot_a6_tu_flag_summary():
    flags = pd.DataFrame([dict(config=NOF, campaign="X", protocol="VC", mode="v4", n_flagged_eval=e, n_eval=10, n_flagged=a, n_nodes=50) for e, a in ((0, 5), (2, 20), (0, 0))])
    assert summarize_b2.flag_stats(flags)[(NOF, "X", "VC", "v4")] == dict(n_units_flagged=1, n_units=3, flagged_share=2 / 30, n_units_flagged_all=2, flagged_share_all=25 / 150)


def reading_cmp(cells, mode="W1"):
    """cells: 6 cặp verdict (B2_coRT_LOCO, nofilter) của `mode`; chế độ kia mọi ô (thua, thua)."""
    rows = []
    for m in run_b2.MODES:
        keys = [(p, c) for p in run_b2.PROTOCOLS for c in CFG["campaigns_main"]]
        for (p, c), pair in zip(keys, cells if m == mode else [(LOSE, LOSE)] * 6):
            for name, verdict in zip((MAIN_PAIR, NOF_PAIR), pair):
                rows.append(dict.fromkeys(summarize_b2.COMPARE_COLUMNS, np.nan) | dict(pair=name, mode=m, protocol=p, campaign=c, verdict=verdict, holm_m=pd.NA))
    return pd.DataFrame(rows)


def read_mode(cells):
    return summarize_b2.nofilter_reading(reading_cmp(cells), CFG)["W1"]


def test_bang_doc_nofilter_bon_dong_va_ngoai_bang():
    out = read_mode([(LOSE, LOSE), (LOSE, WIN), (OPEN_D, LOSE), (WIN, NA), (NA, WIN), (LOSE, NA)])
    assert [c["row"] for c in out["cells"]] == [1, 2, 3, 3, 4, "ngoài bảng"]
    assert [c["sentence"] for c in out["cells"]] == [ROWS[0], ROWS[1], ROWS[2], ROWS[2], ROWS[3], None]
    assert out["n_cells_per_row"] == {"1": 1, "2": 1, "3": 2, "4": 1, "ngoài bảng": 1} and out["sentence_mode"] == "theo từng ô"
    assert out["summary"] == "B2_coRT_nofilter thua TRIV ở 2/4 ô có áp dụng; 2 ô không áp dụng"


def test_bang_doc_nofilter_khong_ket_luan_va_cau_theo_che_do():
    clause = "đồ thị thô chưa kết luận so với điểm số tầm thường"
    assert clause in NOF_SPEC["sv_interpretation"]["items"][2]
    out = read_mode([(LOSE, OPEN_D)] * 6)
    assert out["sentence_mode"] == ROWS[1].replace("đồ thị thô không thua điểm số tầm thường", clause) and "không thua" not in out["sentence_mode"]
    assert read_mode([(LOSE, WIN)] * 6)["sentence_mode"] == ROWS[1]
    assert read_mode([(LOSE, WIN)] * 5 + [(LOSE, OPEN_D)])["sentence_mode"] == "theo từng ô"
    assert read_mode([(LOSE, LOSE)] * 5 + [(OPEN_D, LOSE)])["sentence_mode"] == "theo từng ô"
    assert read_mode([(LOSE, NA)] * 6)["sentence_mode"] == "theo từng ô"
    part = read_mode([(LOSE, LOSE)] * 5 + [(NA, WIN)])
    assert part["sentence_mode"] == ROWS[0] and part["n_main_not_applicable"] == 1


def scope_of_verdicts(verdicts):
    keys = [(m, mode) for m in ("B2_coRT_LOCO", "B2_hseq_LOCO") for mode in ("v4", "W1")]
    return pd.DataFrame([dict.fromkeys(summarize_b2.COMPARE_COLUMNS, np.nan) | dict(method=keys[i % 4][0], mode=keys[i % 4][1], verdict=v) for i, v in enumerate(verdicts)])


def test_reading_rule_b2_v4_ba_ket_qua():
    block = lambda v: summarize_b2.reading_rule_block(scope_of_verdicts(v), CFG)  # noqa: E731
    lose = block([LOSE, LOSE, LOSE, NA])
    assert (lose["outcome"], lose["n_lose"], lose["n_not_applicable"]) == ("thua", 3, 1) and lose["sentence"] == "B2 thua điểm số tầm thường dưới cả v4 và W1" and lose["sentence"] in lose["text"]
    open_ = block([LOSE, OPEN_D, NA, LOSE])
    assert (open_["outcome"], open_["sentence"], open_["n_inconclusive"]) == ("không vượt", "không vượt", 1)
    win = block([LOSE, WIN, OPEN_D, NA])
    assert (win["outcome"], win["sentence"], len(win["win_cells"])) == ("theo từng ô", None, 1)


def test_khong_o_nao_ap_dung_khong_ghi_thua():
    out = summarize_b2.reading_rule_block(scope_of_verdicts([NA] * 12), CFG)
    assert (out["outcome"], out["sentence"], out["n_lose"], out["n_not_applicable"]) == ("không áp dụng", None, 0, 12)
    for nof in (NA, WIN, LOSE):
        mode = read_mode([(NA, nof)] * 6)
        assert mode["sentence_mode"] == "không áp dụng" and mode["n_cells_per_row"]["4"] == mode["n_main_not_applicable"] == 6


def test_cau_mau_a2_dem_a_b_c():
    out = summarize_b2.template_a2(scope_of_verdicts([LOSE, LOSE, NA, NA, LOSE, OPEN_D, NA, LOSE, OPEN_D, NA, NA, WIN]), CFG)
    assert {(r["method"], r["mode"]): r["sentence"] for r in out} == {
        ("B2_coRT_LOCO", "v4"): "B2_coRT_LOCO thua TRIV ở 2/3 ô có áp dụng; 0 ô không áp dụng",
        ("B2_coRT_LOCO", "W1"): "B2_coRT_LOCO thua TRIV ở 1/2 ô có áp dụng; 1 ô không áp dụng",
        ("B2_hseq_LOCO", "v4"): "B2_hseq_LOCO thua TRIV ở 0/0 ô có áp dụng; 3 ô không áp dụng",
        ("B2_hseq_LOCO", "W1"): "B2_hseq_LOCO thua TRIV ở 1/2 ô có áp dụng; 1 ô không áp dụng"}
    assert [r["n_inconclusive"] for r in out] == [1, 1, 0, 0]


def test_tong_hop_dau_cuoi_tren_so_gia(refs):
    """Chạy cả chuỗi tổng hợp trên F1*, G giả ngẫu nhiên (đợt lấy từ bảng TRIV đã commit): số dòng, cột A1/A6, JSON ghi được. Không phải chỉ số B2."""
    rng, cfgs = np.random.default_rng(0), summarize_b2.load_cfgs()
    na = na_all([("coRT_a05_k05", "Russia_5", "VC", "W1"), ("coRT_a05_k10", "Russia_5", "VC", "W1"), ("coRT_a10_k05", "Russia_5", "VC", "W1"), ("coRT_a10_k10", "Russia_5", "VC", "W1"), (NOF, "Iran_5", "VC", "W1")])
    applicable = summarize_b2.cell_lookup(na)
    units, nulls, flags = [], [], []
    for (config, campaign, protocol, mode), (ok, _) in applicable.items():
        triv = summarize_b2.ref_tables(refs, mode, protocol, campaign)[1]
        for episode, floor in zip(triv["episode"], triv["floor"]):
            base = dict(campaign=campaign, protocol=protocol, mode=mode, role=run_b2.role_of(CFG, campaign), episode=episode, day="2020-01-01" if mode == "W1" else np.nan, tau="t", config=config)
            flags.append(dict(base, n_flagged=int(ok) * 3, n_nodes=30, n_flagged_eval=0 if config == "coRT_repo" else int(ok), n_eval=10))
            for clustering, seed in run_b2.runs_of(SPECS[config], SETUP["seeds"]):
                method = config if clustering == "leiden" else f"{config}_cc"
                units.append(dict(base, method=method, clustering=clustering, leiden_seed=seed, applicable=ok, family=SPECS[config]["family"], f1_star=rng.uniform(floor, 1), g=rng.uniform(), nmi=0.1, floor=floor))
                nulls += [dict(base, level=level, method=method, clustering=clustering, leiden_seed=seed, g_excess=rng.normal(0.1, 0.2), above_p95=bool(rng.integers(2))) for level in ("unit", "episode") if ok]
    null, flags = pd.DataFrame(nulls), pd.DataFrame(flags)
    table = summarize_b2.unit_table(pd.DataFrame(units))
    ep = summarize_b2.episode_table(table, null)
    loco, choices = summarize_b2.loco_tables(table, na, CFG)
    ep_all = pd.concat([ep, summarize_b2.loco_episodes(ep, choices)], ignore_index=True)
    pool4 = summarize_b2.pool4_picks(refs, CFG)
    cmp = summarize_b2.compare_table(ep_all, choices, refs, CFG, cfgs[2]["zero_tol"], pool4, summarize_b2.b1_p6_tables(refs, CFG), loco, na, flags)
    gx = summarize_b2.g_excess_table(null, ep_all, na, choices, CFG, QCFG | dict(n_boot=20))
    assert (len(loco), len(cmp), len(gx)) == tuple(EXP_ALL[key]["value"] for key in ("loco_choice", "compare", "g_excess"))
    six = summarize_b2.COMPARE_COLUMNS[-6:]
    assert six == CFG["outputs"]["compare_note"]["new_columns"] and not cmp.loc[cmp["applicable"].astype(bool), six[1:]].isna().any().any() and cmp.loc[~cmp["applicable"].astype(bool), six].isna().all().all()
    row = cmp.set_index(["pair", "mode", "protocol", "campaign"])
    used = loco.loc[loco["chosen"]].set_index(["loco", "mode", "protocol", "campaign"])["campaigns_used"]
    for pair, loco_name in ((MAIN_PAIR, "B2_coRT_LOCO"), ("B1_chuan|B2_LOCO", "B2_LOCO"), ("B2_hseq_LOCO|TRIV_LOCO_v4_pool4", "B2_hseq_LOCO"), ("B1_chuan_p6_main|B2_LOCO", "B2_LOCO")):
        assert row.loc[(pair, "v4", "GOC", "Catalonia"), "choice_campaigns"] == used[(loco_name, "v4", "GOC", "Catalonia")]
    nof = cmp.loc[cmp["pair"].eq(NOF_PAIR)]
    assert len(nof) == 16 and nof["choice_campaigns"].isna().all() and row.loc[(NOF_PAIR, "W1", "VC", "Iran_5"), "verdict"] == row.loc[(MAIN_PAIR, "W1", "VC", "Russia_5"), "verdict"] == NA
    assert set(nof.loc[nof["p_holm"].notna()].groupby("mode")["holm_m"].first()) == {5, 6}
    summary = summarize_b2.summary_block(na, loco, cmp, gx, CFG, cfgs[2], [], pool4, flags)
    text = json.dumps(summarize_b2.to_json(summary), ensure_ascii=False)
    assert "hỏi GVHD ở review 08" not in text
    assert summary["nofilter_reading"]["W1"]["cells"][5]["row"] == 4 and summary["nofilter_reading"]["W1"]["cells"][5]["campaign"] == "Russia_5"
    assert summary["zero_flag_eval"]["n_config_cells"] == 16 and {c["config"] for c in summary["zero_flag_eval"]["config_cells"]} == {run_b2.REPO}
    assert len(summary["g_excess_holm"][f"{NOF}|v4"]) == 6 and summary["na_per_method_mode"]["B2_coRT_nofilter|W1"]["n_na"] == 1
