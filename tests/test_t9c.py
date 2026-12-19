"""T9c (Review-2026-11-28 §6.1, §6.4, §6.6): config mặc định/T9c, tắt P6, --no-b1, đủ phần, bảng số ngày hiện diện, LOCO 7/8, K_c/K, giấy phép."""
import json
import math
import re
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from scripts import analyze_p6_vc, run_d1, run_p6_vc
from scripts.run_t7 import campaign_files
from src.eval import t9c
from src.eval.p6_variants import ceil_k
from src.eval.seckin_protocol import harmonize_time
from test_p6_variants import build_campaign

ROOT = Path(__file__).resolve().parents[1]
T9C = "configs/t9c"
T9C_DIR = ROOT / "reports" / "T9c"


# --- Config mặc định và T9c ---
def test_t9_settings_mac_dinh_va_t9c():
    default = t9c.t9_settings(ROOT)
    assert default["campaigns"] == t9c.DEFAULT_CAMPAIGNS and default["run_p6"] is True and default["expected_parts"] == {}
    assert default["out_dir"] == (ROOT / "reports" / "T9_EDA_Seckin").resolve()
    assert default["paths"] == json.loads((ROOT / "configs" / "paths.json").read_text(encoding="utf-8"))
    new = t9c.t9_settings(ROOT, T9C)
    assert new["campaigns"] == (*t9c.DEFAULT_CAMPAIGNS, "Russia_5") and new["run_p6"] is False and new["expected_parts"] == {"Russia_5": 15}
    assert new["out_dir"] == (ROOT / "reports" / "T9c" / "T9").resolve()


def test_t9_settings_tu_choi_thu_muc_ngoai_t9c(tmp_path):
    base = tmp_path / "cfg"
    base.mkdir()
    paths = json.loads((ROOT / T9C / "paths.json").read_text(encoding="utf-8"))
    for bad in ("reports/T9_EDA_Seckin", "reports/VC", "reports/T9c"):
        (base / "paths.json").write_text(json.dumps({**paths, "t9_output_dir": bad}), encoding="utf-8")
        with pytest.raises(ValueError, match="không được phép"):
            t9c.t9_settings(ROOT, base)


def without_russia5(value):
    if isinstance(value, dict):
        return {k: v for k, v in value.items() if k != "Russia_5"}
    return [v for v in value if v != "Russia_5"] if isinstance(value, list) else value


def test_config_t9c_chi_them_russia5_khong_doi_tieu_chi():
    read = lambda path: json.loads((ROOT / path).read_text(encoding="utf-8"))
    for name, extra in (("vc.json", {"output_dir", "t9c_note", "t9c_k_note"}), ("p6.json", {"output_dir", "t9c_note", "t9c_k_note"}), ("d1.json", {"t9c_note", "b1_inputs", "t9c_k_note"}), ("t9.json", {"review", "campaigns", "run_p6", "run_p6_note", "expected_parts", "expected_parts_note"})):
        old, new = read(f"configs/{name}"), read(f"{T9C}/{name}")
        for key in (set(old) | set(new)) - extra:
            assert without_russia5(old.get(key)) == without_russia5(new.get(key)), (name, key)
    assert read(f"{T9C}/vc.json")["method_campaigns"] == read("configs/vc.json")["method_campaigns"]
    assert read(f"{T9C}/d1.json")["method_campaigns"] == read("configs/d1.json")["method_campaigns"]
    assert read(f"{T9C}/p6.json")["campaigns"] == read("configs/p6.json")["campaigns"]


def test_run_p6_vc_mac_dinh_va_config_dir():
    paths, _, p6, vc = run_p6_vc.load_all()
    assert paths["t9_output_dir"] == "reports/T9_EDA_Seckin" and p6["output_dir"] == "reports/P6" and vc["output_dir"] == "reports/VC"
    assert run_p6_vc.config_files()["p6"] == ROOT / "configs" / "p6.json"
    paths, _, p6, vc = run_p6_vc.load_all(T9C)
    assert paths["t9_output_dir"] == "reports/T9c/T9" and p6["output_dir"] == "reports/T9c/P6" and vc["output_dir"] == "reports/T9c/VC"
    assert run_p6_vc.parse_args(["--campaigns", "Catalonia"]).config_dir is None
    with pytest.raises(SystemExit):
        run_p6_vc.parse_args(["--campaigns", "Catalonia", "--no-b1"])
    assert run_p6_vc.parse_args(["--campaigns", "Catalonia", "--no-b1", "--config-dir", T9C]).no_b1


def test_analyze_mac_dinh_va_config_dir():
    args = analyze_p6_vc.parse_args([])
    _, _, p6, vc = run_p6_vc.load_all(args.config_dir)
    assert analyze_p6_vc.output_dirs(args, p6, vc) == {"P6": ROOT / "reports" / "P6", "VC": ROOT / "reports" / "VC"}
    args = analyze_p6_vc.parse_args(["--config-dir", T9C, "--p5-only"])
    _, _, p6, vc = run_p6_vc.load_all(args.config_dir)
    assert analyze_p6_vc.output_dirs(args, p6, vc) == {"P6": ROOT / "reports" / "T9c" / "P6", "VC": ROOT / "reports" / "T9c" / "VC"}
    with pytest.raises(SystemExit):
        analyze_p6_vc.parse_args(["--p5-only"])


def test_run_d1_mac_dinh_va_config_dir():
    paths, d1, vc, p6, _, _ = run_d1.load_cfgs()
    dirs = run_d1.input_dirs(paths, vc, p6)
    files = run_d1.input_files(d1, dirs, d1["campaigns"])
    assert paths["d1_output_dir"] == "reports/D1" and dirs["vc_output_dir"] == ROOT / "reports" / "VC" and dirs["t9_output_dir"] == ROOT / "reports" / "T9_EDA_Seckin"
    assert run_d1.b1_input_files(d1, dirs, d1["campaigns"], files) is files
    paths, d1, vc, p6, _, _ = run_d1.load_cfgs(T9C)
    dirs = run_d1.input_dirs(paths, vc, p6)
    files = run_d1.input_files(d1, dirs, d1["campaigns"])
    b1 = run_d1.b1_input_files(d1, dirs, d1["campaigns"], files)
    assert paths["d1_output_dir"] == "reports/T9c/D1" and dirs["vc_output_dir"] == ROOT / "reports" / "T9c" / "VC" and dirs["t9_output_dir"] == ROOT / "reports" / "T9c" / "T9"
    assert b1["vc_compare_q25"] == ROOT / "reports" / "VC" / "vc_compare_q25.csv"
    assert b1["vc_results:Catalonia"] == ROOT / "reports" / "VC" / "results_Catalonia.csv" and b1["p6_results:Thailand"] == ROOT / "reports" / "P6" / "results_Thailand.csv"
    assert b1["p5_baselines"] == files["p5_baselines"] == ROOT / "reports" / "T9c" / "T9" / "p5_baselines.csv"


# --- Notebook: ô P6 ---
def notebook_cell(index):
    nb = json.loads((ROOT / "notebooks" / "T9_EDA_Seckin.ipynb").read_text(encoding="utf-8"))
    return "".join(nb["cells"][index]["source"])


@pytest.mark.parametrize("run_p6", [False, True])
def test_o_p6_notebook_theo_co_run_p6(run_p6):
    source = notebook_cell(14)
    assert "evaluate_ablations" in source
    ablations = mock.MagicMock(return_value=(mock.MagicMock(), mock.MagicMock()))
    namespace = dict(ADAPTER="pkg:fn", RUN_P6=run_p6, CAMPAIGNS=("A",), streams={"A": None}, checkpoints={"A": None}, SEEDS=(42,), CAP_K={"A": 1}, RESET_CAMPAIGN="A", evaluate_ablations=ablations, import_module=mock.MagicMock(), pd=mock.MagicMock(), ablation_summary=mock.MagicMock(), ablation_deltas=mock.MagicMock(), selection=mock.MagicMock(), export=mock.MagicMock(), display=mock.MagicMock(), LAYERS=())
    exec(compile(source, "cell14", "exec"), namespace)
    assert ablations.called is run_p6
    assert (namespace["p6_status"] == "Tắt P6 (run_p6 = false)") is (not run_p6)


def test_notebook_doc_config_qua_bien_moi_truong():
    source = notebook_cell(1)
    assert 'os.environ.get("KLTN_CONFIG_DIR"' in source and "t9_settings(ROOT, CONFIG_DIR)" in source and "CAMPAIGNS = (" not in source
    assert "axes.flat[len(CAMPAIGNS):]" in notebook_cell(8) and "check_parts(files, campaign" in notebook_cell(4)


# --- --no-b1 ---
@pytest.mark.parametrize("no_b1", [True, False])
def test_no_b1_ke_hoach_khoa_khong_co_b1(no_b1):
    paths, t7, p6, vc = run_p6_vc.load_all(T9C)
    args = types.SimpleNamespace(seeds=None, episodes=None, q=None, config_hash="h", no_b1=no_b1)
    jobs = run_p6_vc.plan_jobs("Catalonia", build_campaign(), t7, p6, vc, args)
    methods = {key["method"] for job in jobs for key in job["keys"]}
    assert any(m.startswith("P5_") for m in methods) and any(m.startswith("TRIV_") for m in methods)
    assert any(m.startswith("B1") for m in methods) is (not no_b1)
    assert any(job["protocol"] == "P6" for job in jobs) is (not no_b1)


def test_guard_tu_choi_khi_no_b1_khac_run_json(tmp_path):
    run = tmp_path / "run.json"
    run.write_text(json.dumps(dict(commit="abc", config_hash="h", code_dirty=False, no_b1=True)), encoding="utf-8")
    state = dict(commit="abc", tags=[], code_dirty=False)
    run_p6_vc.guard(run, state, "h", types.SimpleNamespace(allow_dirty=False, no_b1=True))
    with pytest.raises(SystemExit, match="no_b1"):
        run_p6_vc.guard(run, state, "h", types.SimpleNamespace(allow_dirty=False, no_b1=False))


# --- Đủ phần ---
def make_parts(directory, numbers, name="Russia_5"):
    directory.mkdir(parents=True, exist_ok=True)
    for i in numbers:
        (directory / f"{name}_part_{i}.gzip.parquet").write_bytes(b"")


def test_campaign_files_va_check_parts_15_phan(tmp_path):
    make_parts(tmp_path / "ok", range(1, 16))
    make_parts(tmp_path / "ok", [1, 2], name="Russia_50")
    files = campaign_files(tmp_path / "ok", "Russia_5")
    assert [Path(f).name for f in files] == [f"Russia_5_part_{i}.gzip.parquet" for i in range(1, 16)]
    assert t9c.check_parts(files, "Russia_5", 15) == list(range(1, 16))
    make_parts(tmp_path / "missing", [i for i in range(1, 16) if i != 7])
    missing = campaign_files(tmp_path / "missing", "Russia_5")
    assert len(missing) == 14
    with pytest.raises(ValueError, match=r"thiếu \[7\]"):
        t9c.check_parts(missing, "Russia_5", 15)
    make_parts(tmp_path / "dup", range(1, 16))
    (tmp_path / "dup" / "Russia_5_part_3.parquet").write_bytes(b"")
    with pytest.raises(ValueError, match="trùng thứ tự"):
        campaign_files(tmp_path / "dup", "Russia_5")
    make_parts(tmp_path / "whole", [])
    (tmp_path / "whole" / "Russia_5.parquet").write_bytes(b"")
    with pytest.raises(ValueError, match="_part_"):
        t9c.check_parts(campaign_files(tmp_path / "whole", "Russia_5"), "Russia_5", 15)
    with pytest.raises(ValueError):
        t9c.check_parts(files[:-1] + [files[0]], "Russia_5", 15)


def test_expected_parts_mac_dinh_rong_t9c_15():
    assert t9c.expected_parts(ROOT, run_p6_vc.load_all()[0]) == {}
    assert t9c.expected_parts(ROOT, run_p6_vc.load_all(T9C)[0]) == {"Russia_5": 15}


def test_load_campaign_kiem_du_phan(tmp_path, monkeypatch):
    make_parts(tmp_path, [i for i in range(1, 16) if i != 7])
    paths = {**run_p6_vc.load_all(T9C)[0], "seckin_dir": str(tmp_path)}
    with pytest.raises(ValueError, match=r"thiếu \[7\]"):
        run_p6_vc.load_campaign("Russia_5", paths, {"control_min": 1})


# --- Bảng số ngày hiện diện ---
def presence_frame():
    start = pd.Timestamp("2020-01-01", tz="UTC")
    rows = [("io1", False, 0), ("io1", False, 0), ("io1", False, 1), ("io1", False, 3), ("io2", False, 0), ("c1", True, 0), ("c2", True, 0), ("c2", True, 1), ("c3", True, 2), ("c4", True, 2), ("c4", True, 5), ("c4", True, 6)]
    return harmonize_time(pd.DataFrame([dict(accountid=a, is_control=c, post_time=start + pd.Timedelta(days=d, minutes=i), is_repost=False, reposted_postid=None, in_reply_to_postid=None, hashtags=[], account_mentions=[], urls=[]) for i, (a, c, d) in enumerate(rows)]))


def test_presence_row_vi_du_nho():
    row = t9c.presence_row(presence_frame(), "X", "all_observed")
    assert (row["accounts_io"], row["account_days_io"], row["accounts_ctrl"], row["account_days_ctrl"]) == (2, 4, 4, 7)
    assert row["days_per_account_io"] == 2.0 and row["days_per_account_ctrl"] == 1.75
    assert row["ctrl_one_day_share_lower_bound"] == pytest.approx(1 - 3 / 4) and row["ctrl_one_day_share_exact"] == 0.5
    assert row["ctrl_one_day_share_lower_bound"] <= row["ctrl_one_day_share_exact"]
    assert row["io_days_median"] == 2.0 and row["io_one_day_share_exact"] == 0.5
    assert list(row) == t9c.PRESENCE_COLUMNS


@pytest.mark.parametrize("seed", range(5))
def test_presence_can_duoi_khong_vuot_chinh_xac(seed):
    rng = np.random.default_rng(seed)
    frame = presence_frame()
    frame = frame.iloc[rng.integers(0, len(frame), 30)].copy()
    frame["day"] = frame["day"] + pd.to_timedelta(rng.integers(0, 4, len(frame)), unit="D")
    row = t9c.presence_row(frame, "X", "s")
    assert row["ctrl_one_day_share_lower_bound"] <= row["ctrl_one_day_share_exact"] + 1e-12


def test_check_presence_bat_lech():
    table = pd.DataFrame([dict(campaign="Catalonia", scope="all_observed", accounts_io=76, account_days_io=3698, accounts_ctrl=2607, account_days_ctrl=2896)])
    p2 = pd.DataFrame([dict(campaign="Catalonia", scope="all_observed", label="IO", account_days=3698), dict(campaign="Catalonia", scope="all_observed", label="Control", account_days=2896)])
    assert t9c.check_presence(table, p2) == []
    assert t9c.check_presence(table.assign(accounts_io=75), p2)
    assert t9c.check_presence(table, p2.assign(account_days=1))


# --- Đối chiếu dòng cũ ---
def test_compare_old_rows(tmp_path):
    old = pd.DataFrame(dict(campaign=["A", "B", "A"], x=["1.0", "2", "3"]))
    old.to_csv(tmp_path / "old.csv", index=False)
    pd.concat([old, pd.DataFrame(dict(campaign=["Russia_5"], x=["9"]))]).to_csv(tmp_path / "new.csv", index=False)
    assert t9c.compare_old_rows(tmp_path / "new.csv", tmp_path / "old.csv", ["A", "B"])["identical"]
    old.assign(x=["1", "2", "3"]).to_csv(tmp_path / "new2.csv", index=False)
    result = t9c.compare_old_rows(tmp_path / "new2.csv", tmp_path / "old.csv", ["A", "B"])
    assert not result["identical"] and result["columns_diff"] == ["x"]
    old.assign(method=["B1_chuan", "P5", "P5"]).to_csv(tmp_path / "old3.csv", index=False)
    old.assign(method=["B1_chuan", "P5", "P5"]).iloc[1:].to_csv(tmp_path / "new3.csv", index=False)
    assert t9c.compare_old_rows(tmp_path / "new3.csv", tmp_path / "old3.csv", ["A", "B"], old_filter=lambda f: ~f["method"].str.startswith("B1"))["identical"]


# --- LOCO 7 so với 8 ---
def loco_pool(extra=None):
    rows = []
    for i, campaign in enumerate([f"C{k}" for k in range(7)]):
        rows += [dict(campaign=campaign, method="a", direction="low", F1_star=0.8, eligible=True), dict(campaign=campaign, method="a", direction="high", F1_star=0.2, eligible=True), dict(campaign=campaign, method="b", direction="high", F1_star=0.7, eligible=True), dict(campaign=campaign, method="b", direction="low", F1_star=0.3, eligible=True)]
    return pd.DataFrame(rows + (extra or []))


def test_loco_7_vs_8_doi_lua_chon():
    old = [f"C{k}" for k in range(7)]
    same = t9c.loco_7_vs_8(loco_pool([dict(campaign="N", method="a", direction="low", F1_star=0.8, eligible=True), dict(campaign="N", method="b", direction="high", F1_star=0.7, eligible=True)]), old, ["N"], "F1_star")
    assert not same.loc[same["campaign"].isin(old), "changed"].any() and same["score_8"].eq("a").all()
    flip = loco_pool([dict(campaign="N", method="a", direction="low", F1_star=0.0, eligible=True)] + [dict(campaign="N", method="b", direction="high", F1_star=1.0, eligible=True)] * 10)
    table = t9c.loco_7_vs_8(flip, old, ["N"], "F1_star")
    assert table.loc[table["campaign"].isin(old), "changed"].all()
    assert table.loc[table["campaign"].isin(old), ["score_7", "direction_7"]].eq(["a", "low"]).all().all()
    new = table.loc[table["campaign"].eq("N")].iloc[0]
    assert pd.isna(new["score_7"]) and pd.isna(new["changed"]) and new["score_8"] == "a"
    assert table.loc[0, "mean_F1_other_7"] == pytest.approx(0.8)
    ref = pd.DataFrame(dict(campaign=old, score="a", direction="low", mean=0.8))
    assert t9c.check_loco_reference(table, ref, ("score", "direction", "mean")) == []
    assert t9c.check_loco_reference(table, ref.assign(mean=0.8 + 1e-9), ("score", "direction", "mean"))
    assert t9c.check_loco_reference(table, ref.assign(direction="high"), ("score", "direction", "mean"))


# --- K_c, K ---
def test_k_ceil_va_khop_check_k(tmp_path):
    assert [ceil_k(v) for v in (3.0, 3.2, 3.0000000001, 0.5)] == [3, 4, 3, 1]
    p2 = pd.DataFrame([dict(campaign="X", scope="covered_c1", label="IO", median=2.0, p10=1.0, p90=4.3), dict(campaign="X", scope="covered_c1", label="Control", median=1.0, p10=1.0, p90=2.0), dict(campaign="X", scope="all_observed", label="IO", median=9.0, p10=1.0, p90=99.0)])
    values = t9c.k_values(p2, "X", 1)
    assert (values["k_c"], values["cap_k"]) == (5, 2) and values["k_c"] == math.ceil(4.3)
    p2.to_csv(tmp_path / "p2.csv", index=False)
    run_p6_vc.check_k(dict(campaigns=["X"], cap_k_p6={"X": values["cap_k"]}), dict(p5_campaigns=["X"], k_c={"X": values["k_c"]}), tmp_path / "p2.csv", 1)
    run_d1.check_k(dict(campaigns=["X"], k_c={"X": values["k_c"]}), dict(k_c={"X": values["k_c"]}), tmp_path / "p2.csv", 1)
    with pytest.raises(ValueError, match="DỪNG"):
        run_p6_vc.check_k(dict(campaigns=["X"], cap_k_p6={"X": 3}), dict(p5_campaigns=[], k_c={}), tmp_path / "p2.csv", 1)


def test_k_cua_7_chien_dich_cu_khop_config():
    p2 = pd.read_csv(ROOT / "reports" / "T9_EDA_Seckin" / "p2_account_day_activity.csv")
    _, _, p6, vc = run_p6_vc.load_all()
    for campaign, k in vc["k_c"].items():
        assert t9c.k_values(p2, campaign, 1)["k_c"] == k
    for campaign, k in p6["cap_k_p6"].items():
        assert t9c.k_values(p2, campaign, 1)["cap_k"] == k


# --- Ước tính thời gian ---
def test_runtime_fit_luat_luy_thua():
    x = np.array([1e3, 2e3, 5e3, 1e4, 5e4])
    fit = t9c.runtime_fit(x, 0.01 * x ** 1.5)
    assert fit["b"] == pytest.approx(1.5) and fit["r2"] == pytest.approx(1.0) and fit["n_points"] == 5
    hours = t9c.predict_hours(fit, [1e4], 3)
    assert hours["hours"] == pytest.approx(3 * 0.01 * 1e6 / 3600) and hours["hours_p10"] <= hours["hours"] * (1 + 1e-9) <= hours["hours_p90"] * (1 + 1e-9)


def test_paired_compare_dung_compare():
    tau = pd.Timestamp("2020-01-01", tz="UTC")
    m = pd.DataFrame(dict(episode=range(6), tau=tau, n_io=5, n_ctrl=5, io_actions_episode=[1, 2, 3, 4, 5, 6], f1=0.9))
    out = t9c.paired_compare(m, m.assign(f1=0.5), "B1_chuan", "TRIV_LOCO", dict(weightings={"equal": None, "io_actions_episode": "io_actions_episode"}, delta=0.03, n_boot=200, bootstrap_seed=42, min_episodes=5))
    assert out["equal"]["mean"] == pytest.approx(0.4) and out["equal"]["verdict"] == "vượt" and out["io_actions_episode"]["n"] == 6
    with pytest.raises(AssertionError, match="n_io"):
        t9c.paired_compare(m, m.assign(n_io=4), "B1_chuan", "TRIV_LOCO", dict(weightings={"equal": None}, delta=0.03, n_boot=10, bootstrap_seed=42, min_episodes=5))


# --- Giấy phép CC BY-NC-ND ---
def test_forbidden_columns():
    frame = pd.DataFrame(dict(accounts_io=[1], io_accounts=[2], hashtag=[3], account_list=["x"], post=["y"]))
    assert t9c.forbidden_columns(frame) == ["account_list", "post"]


def json_leaves(value, key="", path=()):
    """(khóa, giá trị, đường dẫn khóa) của mọi lá; khóa của nhánh config/configs (chép config) không xét theo tên, giá trị vẫn được quét accountid."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield from json_leaves(v, str(k), (*path, str(k)))
    elif isinstance(value, list):
        for v in value:
            yield from json_leaves(v, key, path)
    else:
        yield ("" if {"config", "configs"} & set(path) else key), value, path


def is_finite_number(text):
    try:
        return math.isfinite(float(text))
    except ValueError:
        return False


def allowed_text(value, path):
    """Chuỗi được phép dưới khóa account/post/hashtag/url/mention: đường dẫn, câu ghi chú, số hữu hạn (β theo lớp), sha256 khi có khóa cha chứa 'sha256'."""
    if value.endswith((".csv", ".json", ".parquet")) or "/" in value or " " in value:
        return True
    return is_finite_number(value) or bool(re.fullmatch(r"[0-9a-f]{64}", value)) and any("sha256" in parent.lower() for parent in path[:-1])


def check_json_file(path, accountids):
    """Thông báo lỗi chỉ có tệp, đường dẫn khóa và số giá trị trùng; không in giá trị (có thể là ID)."""
    leaves = list(json_leaves(json.loads(path.read_text(encoding="utf-8"))))
    bad = sorted({".".join(keys) for key, value, keys in leaves if any(token in key.lower() for token in t9c.FORBIDDEN_TOKENS) and isinstance(value, str) and not allowed_text(value, keys)})
    if bad:
        raise AssertionError(f"{path}: giá trị chuỗi không được phép ở khóa {bad}")
    check_no_accountid(path, {str(value) for _, value, _ in leaves}, accountids)


def check_no_accountid(path, values, accountids):
    count = len(values & accountids)
    if count:
        raise AssertionError(f"{path}: {count} giá trị trùng accountid")


class AccountIds(set):
    """Tập accountid có repr chỉ in số phần tử: pytest in tham số fixture khi test lỗi nên không được lộ ID."""

    def __repr__(self):
        return f"<{len(self)} accountid>"

    __str__ = __repr__


@pytest.fixture(scope="module")
def input_accountids():
    source = ROOT / "data" / "Seckin"
    if not source.is_dir():
        pytest.skip("Không có data/Seckin.")
    return AccountIds(set().union(*(set(pd.read_parquet(path, columns=["accountid"])["accountid"].astype(str)) for path in source.glob("*.parquet"))))


def test_repr_tap_accountid_khong_in_id(input_accountids):
    text = repr(input_accountids) + str(input_accountids)
    leaked = sum(value in text for value in input_accountids)
    wrapped, count = isinstance(input_accountids, AccountIds), len(input_accountids)  # tính trước để assert không in tập
    assert wrapped and count and leaked == 0


def t9c_outputs():
    return sorted(T9C_DIR.rglob("*.csv")) + sorted(T9C_DIR.rglob("*.json")) if T9C_DIR.is_dir() else []


@pytest.mark.skipif(not t9c_outputs(), reason="Chưa có reports/T9c/.")
def test_t9c_khong_co_cot_dinh_danh_hay_accountid(input_accountids):
    for path in t9c_outputs():
        if path.suffix == ".csv":
            frame = pd.read_csv(path, low_memory=False)
            assert t9c.forbidden_columns(frame) == [], path
            check_no_accountid(path, set(pd.read_csv(path, dtype=str, keep_default_na=False).to_numpy().ravel()), input_accountids)
        else:
            check_json_file(path, input_accountids)


FAKE_ID, FAKE_SHA = "ab" * 21, "ab" * 32


@pytest.mark.parametrize("content, accountids, error", [
    ({"account": FAKE_ID}, set(), "account"),
    ({"account": FAKE_SHA}, set(), "account"),
    ({"x": {"account": FAKE_SHA}}, set(), "x.account"),
    ({"account_sha256": FAKE_SHA}, set(), "account_sha256"),  # sha256 phải nằm ở khóa cha
    ({"edges_sha256_by_layer": {"hashtag": FAKE_ID}}, set(), "edges_sha256_by_layer.hashtag"),
    ({"beta_by_layer": {"hashtag": "nan"}}, set(), "beta_by_layer.hashtag"),
    ({"beta_by_layer": {"hashtag": "inf"}}, set(), "beta_by_layer.hashtag"),
    ({"hashtag": "0.0123"}, set(), None),
    ({"beta_by_layer": {"hashtag": "0.0123"}}, set(), None),
    ({"edges_sha256_by_layer": {"hashtag": FAKE_SHA}}, set(), None),
    ({"note": FAKE_ID}, {FAKE_ID}, "1 giá trị trùng accountid"),
    ({"edges_sha256_by_layer": {"hashtag": FAKE_SHA}}, {FAKE_SHA}, "1 giá trị trùng accountid"),
    ({"beta_by_layer": {"hashtag": "123456"}}, {"123456"}, "1 giá trị trùng accountid"),
])
def test_kiem_json_bat_id_nhung_cho_so_va_sha256(content, accountids, error, tmp_path):
    path = tmp_path / "x.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    if error is None:
        return check_json_file(path, accountids)
    with pytest.raises(AssertionError) as caught:
        check_json_file(path, accountids)
    message = str(caught.value)
    assert error in message and "x.json" in message and not any(value in message for value in (FAKE_ID, "123456"))


# --- Ghi và kiểm K_c, K (Bước 4, không ghi tay) ---
@pytest.mark.parametrize("set_name", ["main", "appendix"])
def test_config_with_k_va_verify_k(set_name, tmp_path):
    read = lambda path: json.loads((ROOT / path).read_text(encoding="utf-8"))
    vc, d1, p6 = ({key: without_russia5(value) for key, value in read(f"{T9C}/{name}").items() if key != "t9c_k_note"} for name in ("vc.json", "d1.json", "p6.json"))  # bản trước khi chốt K (đúng cả trước và sau tag t9c-k)
    old_vc, old_p6 = read("configs/vc.json"), read("configs/p6.json")
    values = {c: dict(k_c=k, cap_k=old_p6["cap_k_p6"].get(c, 1)) for c, k in old_vc["k_c"].items()}
    values["Russia_5"] = dict(k_c=7, cap_k=2)
    sets = {"Russia_5": set_name}
    before = json.dumps([vc, d1, p6], sort_keys=True)
    new_vc, new_d1, new_p6 = t9c.config_with_k(vc, d1, p6, {"Russia_5": values["Russia_5"]}, sets)
    assert json.dumps([vc, d1, p6], sort_keys=True) == before and "Russia_5" not in vc["k_c"] and "t9c_k_note" in new_vc  # không sửa config đầu vào
    assert new_vc["k_c"]["Russia_5"] == new_d1["k_c"]["Russia_5"] == 7 and new_vc["p5_campaigns"][-1] == new_d1["campaigns"][-1] == "Russia_5"
    assert new_vc["method_campaigns"] == vc["method_campaigns"] and new_d1["method_campaigns"] == d1["method_campaigns"] and new_p6["campaigns"] == p6["campaigns"]
    assert ("Russia_5" in new_p6["cap_k_p6"]) is (set_name == "main")
    assert t9c.verify_k(new_vc, new_d1, new_p6, values, sets, old_vc, old_p6) == []
    assert t9c.verify_k(vc, d1, p6, values, sets, old_vc, old_p6)
    assert t9c.verify_k(new_vc, new_d1, new_p6, {**values, "Catalonia": dict(k_c=6, cap_k=2)}, sets, old_vc, old_p6)
    assert t9c.verify_k({**new_vc, "method_campaigns": [*vc["method_campaigns"], "Russia_5"]}, new_d1, new_p6, values, sets, old_vc, old_p6)
    t9c.dump_config(tmp_path / "vc.json", new_vc)
    assert json.loads((tmp_path / "vc.json").read_text(encoding="utf-8")) == new_vc


def test_run_t9c_tham_so_k():
    from scripts import run_t9c
    assert run_t9c.parse_args(["k", "--verify"]).verify
    for bad in (["k", "--write", "--verify"], ["k", "--write", "--output-root", "x"], ["loco", "--verify"]):
        with pytest.raises(SystemExit):
            run_t9c.parse_args(bad)


def test_preexisting_entries_bo_pham_vi_code_va_t9c():
    porcelain = " M README.md\n M notebooks/T4_EDA_Pote_German.ipynb\n M notebooks/T9_EDA_Seckin.ipynb\n M scripts/run_d1.py\n?? configs/t9c/\n?? reports/T9c/\n?? reports/T9_EDA_Seckin/p3_episodes.csv\n D reports/T8_EDA_Seckin/x.csv\n?? AGENTS.md\n?? src/eval/t9c.py\n?? tests/test_t9c.py\n"
    assert t9c.preexisting_entries(porcelain) == sorted([" M README.md", " M notebooks/T4_EDA_Pote_German.ipynb", "?? reports/T9_EDA_Seckin/p3_episodes.csv", " D reports/T8_EDA_Seckin/x.csv", "?? AGENTS.md"])


def test_preexisting_hien_tai_khong_doi_boi_t9c():
    import subprocess
    entries = t9c.preexisting_entries(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True).stdout)
    assert not any("T9c" in line or "t9c" in line for line in entries)


def test_k_russia5_trong_config_t9c():
    """Sau tag t9c-k: K_c = ceil(P90), K = ceil(median) của IO (covered_c1) của Russia_5 trong configs/t9c khớp reports/T9c/T9/p2; Russia_5 ở p5_campaigns (vc), campaigns (d1), không ở method_campaigns hay campaigns của p6; verify_k không lệch."""
    read = lambda path: json.loads((ROOT / path).read_text(encoding="utf-8"))
    vc, d1, p6 = read(f"{T9C}/vc.json"), read(f"{T9C}/d1.json"), read(f"{T9C}/p6.json")
    assert "Russia_5" not in vc["method_campaigns"] and "Russia_5" not in d1["method_campaigns"] and "Russia_5" not in p6["campaigns"]
    if "Russia_5" not in vc["k_c"]:
        pytest.skip("configs/t9c chưa chốt K_c của Russia_5 (trước tag t9c-k).")
    p2_path = ROOT / "reports" / "T9c" / "T9" / "p2_account_day_activity.csv"
    if not p2_path.is_file():
        pytest.skip("Chưa có reports/T9c/T9/p2_account_day_activity.csv.")
    p2 = pd.read_csv(p2_path)
    io = p2.loc[p2["campaign"].eq("Russia_5") & p2["scope"].eq("covered_c1") & p2["label"].eq("IO")].iloc[0]
    assert vc["k_c"]["Russia_5"] == d1["k_c"]["Russia_5"] == math.ceil(io["p90"] - 1e-9) == t9c.k_values(p2, "Russia_5", 1)["k_c"]
    assert "Russia_5" in vc["p5_campaigns"] and "Russia_5" in d1["campaigns"]
    selection = pd.read_csv(ROOT / "reports" / "T9c" / "T9" / "p3_campaign_selection.csv")
    sets = selection.loc[selection["control_min"].eq(1)].set_index("campaign")["set"].to_dict()
    if sets["Russia_5"] == "main":
        assert p6["cap_k_p6"]["Russia_5"] == math.ceil(io["median"] - 1e-9) == t9c.k_values(p2, "Russia_5", 1)["cap_k"]
    else:
        assert "Russia_5" not in p6["cap_k_p6"]
    values = {c: t9c.k_values(p2, c, 1) for c in vc["k_c"]}
    assert t9c.verify_k(vc, d1, p6, values, sets, read("configs/vc.json"), read("configs/p6.json")) == []
    run_p6_vc.check_k(p6, vc, p2_path, 1)
    run_d1.check_k(d1, vc, p2_path, 1)


# --- russia5_summary.json: đủ 5 điểm × 2 chiều, cờ số đợt eligible ---
def test_auc_q25_table_du_10_to_hop():
    d1 = json.loads((ROOT / T9C / "d1.json").read_text(encoding="utf-8"))
    rows = [dict(protocol=p, campaign="X", checkpoint_type=t, q=q, method=m, direction=d, auc_mean=0.5, n_episodes=6) for p in ("GOC", "VC") for m in d1["scores"] for d in d1["directions"] for t, q in (("io_pct", 0.25), ("io_pct", 0.5), ("day", np.nan))]
    rows += [dict(protocol="GOC", campaign="X", checkpoint_type="io_pct", q=0.25, method="TRIV_best_v4", direction="max10", auc_mean=np.nan, n_episodes=6), dict(protocol="GOC", campaign="Y", checkpoint_type="io_pct", q=0.25, method="first_seen", direction="high", auc_mean=0.9, n_episodes=1)]
    table = t9c.auc_q25_table(pd.DataFrame(rows), "X", d1["scores"], d1["directions"], 0.25)
    assert set(table) == {"GOC", "VC"} and all(len(v) == 10 for v in table.values())
    assert set(table["GOC"]) == {f"TRIV_{m}_{d}" for m in d1["scores"] for d in d1["directions"]} and table["VC"]["TRIV_first_seen_high"] == dict(auc_mean=0.5, n_episodes=6)
    with pytest.raises(AssertionError, match="tổ hợp AUC"):
        t9c.auc_q25_table(pd.DataFrame(rows[1:]), "X", d1["scores"], d1["directions"], 0.25)


def test_eligible_flags():
    assert t9c.eligible_flags({"GOC": 6, "VC": 4}, 5) == {"GOC": True, "VC": False}
    assert t9c.eligible_flags({"GOC": 5}, 5) == {"GOC": True}


def test_russia5_summary_du_auc_va_co():
    path = T9C_DIR / "russia5_summary.json"
    body = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if "n_eligible_q25_ge5" not in body:
        pytest.skip("russia5_summary.json chưa chạy lại từ tag t9c-v2.")
    assert set(body["auc_q25"]) == {"GOC", "VC"} and all(len(v) == 10 for v in body["auc_q25"].values())
    assert body["n_eligible_q25_ge5"] == {p: n >= 5 for p, n in body["n_eligible_marks_q25"].items()}
