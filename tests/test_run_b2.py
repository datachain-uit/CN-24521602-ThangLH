"""B2-run: các bước của scripts/run_b2.py và scripts/summarize_b2.py trên dữ liệu giả và CSV đã commit (không dùng dữ liệu gốc, không tính chỉ số B2 thật)."""
import json

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from scripts import run_b2, summarize_b2
from scripts.summarize_qt19 import assert_no_account_ids, sha256_files
from scripts.summarize_qt20 import cell_row
from src.eval.episode_rule import OPEN
from src.eval.w1 import g_observed, g_permutation_null

SETUP = run_b2.load_setup()
CFG = SETUP["cfg"]
SPECS = run_b2.config_specs(CFG)
QCFG = summarize_b2.load_cfgs()[1]
NF = SETUP["null"]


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
    assert (v4, w1, v4 + w1) == (84, 1320, 1404)
    assert (v4 + w1) * len(SPECS) == 12636 and (v4 + w1) * len(SPECS) * (len(SETUP["seeds"]) + 1) == 50544
    assert len(summarize_b2.gx_methods(CFG)) * 16 == 336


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
    assert len(rows) == len(SPECS) * (len(SETUP["seeds"]) + 1)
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
    assert len(loco) == 256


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
    return summarize_b2.load_refs()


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
    for columns in (run_b2.FLAG_COLUMNS, run_b2.FILTER_COLUMNS, run_b2.NA_COLUMNS, run_b2.UNIT_COLUMNS, run_b2.NULL_COLUMNS, run_b2.ESTIMATE_COLUMNS, summarize_b2.LOCO_COLUMNS, summarize_b2.COMPARE_COLUMNS, summarize_b2.GX_COLUMNS, summarize_b2.EPISODE_COLUMNS):
        assert assert_no_account_ids(pd.DataFrame(columns=columns), "x")
    with pytest.raises(AssertionError):
        run_b2.write_csv(pd.DataFrame(dict(accountid=["1"])), tmp_path / "x.csv", ["accountid"])


def test_stage_b_tu_choi_khi_thieu_giai_doan_a(tmp_path):
    with pytest.raises(SystemExit, match="giai đoạn A"):
        run_b2.main(["stage-b", "--output-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        run_b2.main(["stage-a", "--output-dir", str(run_b2.ROOT / "reports" / "B2_tmp")])


def test_dieu_kien_trung_tag():
    good = dict(tag="b2-run-v3", tag_exists=True, code_dirty=False, changed_code=[], tests_match_tag=False)
    assert run_b2.check_official(good)
    for bad in (dict(tag_exists=False), dict(changed_code=["src/x.py"]), dict(code_dirty=True)):
        with pytest.raises(SystemExit):
            run_b2.check_official(good | bad)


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
    assert (run_b2.CONFIG_TAG, run_b2.CODE_TAG) == ("b2-v3", "b2-run-v3")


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
    na = run_b2.na_cells(flags, SPECS, SETUP["k_c"])
    with pytest.raises(AssertionError) as found:
        run_b2.stage_a_gates(flags, na, CFG, SPECS, [dict(campaign="Iran_5", protocol="GOC", episode=1, cort_1c=1, hp3_1c=0, hp5_1c=0)], (1404, 12636, 144))
    text = str(found.value)
    assert "n_units" in text and "cort_max_1c_and_episode" in text and "hseq_L3_pair_days_1c_max" in text and "row_counts" in text
