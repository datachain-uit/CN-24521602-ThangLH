"""B1-R5 (Review-2026-12-05 §6.1, §6.6, §6.3): tùy chọn mới của run_p6_vc giữ nguyên mặc định; kế hoạch configs/t9c_b1 chỉ có B1-chuẩn Russia_5 q = 25%; K trùng tag t9c-k; callback null không đổi CSV B1; null trên phân hoạch giả; resume giữa hai lần ghi; không accountid; đường so sánh D1 tái lập trên P5 đã commit.

Dùng luồng tổng hợp build_campaign của tests/test_p6_variants.py (không cần data/); phần so sánh chỉ đọc reports/ đã commit.
"""
import ast
import copy
import importlib.util
import json
import re
import subprocess
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import run_b1_r5, run_d1, run_p6_vc
from src.eval.p6_variants import unit_key
from src.eval.seckin_protocol import daily_coverage, make_checkpoints, make_episodes
from test_p6_variants import RULES, campaign_rows, posts
from test_t9c import check_json_file


def build_campaign():
    """Luồng tổng hợp của test_p6_variants + một đợt (ngày 20–21) có mốc q = 25% eligible (7 IO, 7 control); đợt cũ có q = 25% không eligible."""
    rows = campaign_rows() + [(20, m, f"io_acct_{m}", False, "s" if m % 2 else "t") for m in range(20)] + [(20, m, f"ctrl_acct_{m}", True, "s") for m in range(10)] + [(21, m, f"io_acct_{m}", False, "u") for m in range(6)] + [(21, m, f"ctrl_acct_{m}", True, "u") for m in range(6)]
    frame = posts(rows)
    daily = daily_coverage(frame, RULES)
    stream, episodes = make_episodes(frame, daily, RULES, 1)
    return stream, daily, episodes, make_checkpoints(stream, episodes, RULES), RULES

ROOT = Path(__file__).resolve().parents[1]
OLD_TAG = "null-v1.1"  # run_p6_vc.py trước B1-R5 (HEAD cedd141)


def git_show(ref, path):
    return subprocess.run(["git", "show", f"{ref}:{path}"], cwd=ROOT, capture_output=True, check=True).stdout


@pytest.fixture(scope="module")
def old_module(tmp_path_factory):
    """scripts/run_p6_vc.py tại tag null-v1.1, nạp thành module riêng (plan_jobs, config_hash không dùng ROOT)."""
    path = tmp_path_factory.mktemp("old") / "run_p6_vc_old.py"
    path.write_bytes(git_show(OLD_TAG, "scripts/run_p6_vc.py"))
    spec = importlib.util.spec_from_file_location("run_p6_vc_old", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def plan_keys(module, campaign, cfgs, **extra):
    paths, t7, p6, vc = cfgs
    args = types.SimpleNamespace(seeds=None, episodes=None, q=None, config_hash="h", **extra)
    jobs = module.plan_jobs(campaign, build_campaign(), t7, p6, vc, args)
    return [(job["protocol"], job["qual"], tuple(unit_key(key) for key in job["keys"])) for job in jobs]


# --- Mặc định không đổi ---
@pytest.mark.parametrize("config_dir", [None, "configs/t9c"])
@pytest.mark.parametrize("no_b1", [False, True])
def test_ke_hoach_va_config_hash_mac_dinh_trung_ban_truoc_b1_r5(old_module, config_dir, no_b1, tmp_path):
    cfgs = run_p6_vc.load_all(config_dir)
    paths, t7, p6, vc = cfgs
    campaigns = sorted(set(p6["campaigns"]) | set(vc["p5_campaigns"]))
    for campaign in campaigns:
        assert plan_keys(run_p6_vc, campaign, cfgs, no_b1=no_b1) == plan_keys(old_module, campaign, cfgs, no_b1=no_b1)
    p2 = tmp_path / "p2.csv"  # hàm cũ băm byte của tệp, nên so trên bản CRLF
    p2.write_bytes(run_p6_vc.crlf_bytes(ROOT / paths["t9_output_dir"] / run_p6_vc.P2_FILE))
    assert run_p6_vc.config_hash(t7, p6, vc, p2) == old_module.config_hash(t7, p6, vc, p2)


def test_ham_tinh_cua_run_d1_khong_doi_so_voi_truoc_b1_r5():
    """Mọi hàm trừ main (chỉ đổi điều kiện chạy và khóa run_tag) giữ nguyên mã."""
    def functions(source):
        return {node.name: ast.dump(node) for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name != "main"}
    assert functions((ROOT / "scripts/run_d1.py").read_text(encoding="utf-8")) == functions(git_show(OLD_TAG, "scripts/run_d1.py").decode("utf-8"))


def test_b1_only_chi_kem_config_dir_va_cam_no_b1(monkeypatch):
    paths, t7, p6, vc = run_p6_vc.load_all()
    monkeypatch.setattr(run_p6_vc, "load_all", lambda config_dir=None: (paths, t7, p6, {**vc, "b1_only": True}))
    with pytest.raises(SystemExit, match="b1_only"):
        run_p6_vc.main(["--campaigns", "Catalonia", "--check"])
    monkeypatch.undo()
    with pytest.raises(SystemExit, match="b1_only"):
        run_p6_vc.main(["--campaigns", "Russia_5", "--config-dir", run_b1_r5.CONFIG_DIR, "--no-b1", "--check"])


# --- Kế hoạch của configs/t9c_b1 ---
@pytest.mark.parametrize("only", [None, "P6", "VC"])
def test_ke_hoach_t9c_b1_chi_b1_chuan_russia5_q25(only):
    cfgs = run_p6_vc.load_all(run_b1_r5.CONFIG_DIR)
    jobs = plan_keys(run_p6_vc, "Russia_5", cfgs, no_b1=False, only=only)
    keys = [key for _, _, group in jobs for key in group]
    marks = run_p6_vc.io_marks(build_campaign()[3], [0.25])
    assert len(marks) > 0 and marks["eligible"].any()
    protocols = {"P6", "VC"} if only is None else {only}
    assert {protocol for protocol, _, _ in jobs} == protocols and not any(qual for _, qual, _ in jobs)
    per_protocol = int(marks["eligible"].sum()) * 3 + int((~marks["eligible"].astype(bool)).sum())
    assert len(keys) == per_protocol * len(protocols)
    for protocol, campaign, variant, method, episode, kind, value, q, seed, digest in keys:
        assert (campaign, method, kind, q, digest) == ("Russia_5", "B1_chuan", "io_pct", "0.2500", "h")
        assert (protocol, variant) in {("P6", "main"), ("VC", "vc")}
        assert seed in {"42", "43", "44", "nan"}


def test_k_trung_tag_t9c_k_va_lech_thi_dung():
    cfgs = run_b1_r5.load_cfgs()
    info = run_b1_r5.check_config(cfgs)
    assert (info["k_c"], info["cap_k_p6"]) == (13, 3)
    tagged = json.loads(git_show("t9c-k", "configs/t9c/vc.json"))
    assert tagged["k_c"]["Russia_5"] == cfgs["vc"]["k_c"]["Russia_5"] == cfgs["d1"]["k_c"]["Russia_5"]
    for change in (lambda c: c["vc"]["k_c"].update(Russia_5=14), lambda c: c["p6"]["cap_k_p6"].update(Russia_5=2), lambda c: c["d1"]["null_g"].update(n_perm=999), lambda c: c["vc"].update(b1_methods=["B1_chuan", "B1_goc"]), lambda c: c["p6"].update(variants=["main", "cap_account_day"])):
        bad = copy.deepcopy(cfgs)
        change(bad)
        with pytest.raises(AssertionError):
            run_b1_r5.check_config(bad)


# --- Chạy tổng hợp: callback tắt / bật ---
def drive(monkeypatch, root, partition_fn=None):
    monkeypatch.setattr(run_p6_vc, "load_campaign", lambda campaign, paths, t7: build_campaign())
    for part in ("P6", "VC"):
        run_p6_vc.main(["--campaigns", "Russia_5", "--config-dir", run_b1_r5.CONFIG_DIR, "--only", part, "--resume", "--output-root", str(root), "--allow-dirty"], partition_fn=partition_fn)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    monkeypatch = pytest.MonkeyPatch()
    plain, with_null = tmp_path_factory.mktemp("plain"), tmp_path_factory.mktemp("null")
    cfgs = run_b1_r5.load_cfgs()
    drive(monkeypatch, plain)
    recorder = run_b1_r5.NullRecorder(with_null / cfgs["d1"]["b1_r5"]["null_file"], cfgs, run_b1_r5.digest(cfgs))
    drive(monkeypatch, with_null, recorder)
    monkeypatch.undo()
    return plain, with_null, cfgs


def test_callback_null_khong_doi_csv_b1(runs):
    plain, with_null, _ = runs
    for part in ("P6", "VC"):
        a = pd.read_csv(plain / part / "results_Russia_5.csv", dtype=str, keep_default_na=False).drop(columns="runtime_s")
        b = pd.read_csv(with_null / part / "results_Russia_5.csv", dtype=str, keep_default_na=False).drop(columns="runtime_s")
        assert a.to_csv(index=False).encode() == b.to_csv(index=False).encode()
        run = json.loads((with_null / part / "run.json").read_text(encoding="utf-8"))
        assert run["sessions"][-1]["options"]["only"] == part and run["sessions"][-1]["options"]["b1_only"] is True and "NullRecorder" in run["sessions"][-1]["options"]["partition_fn"]
        assert run["campaigns"]["Russia_5"]["complete"] and set(run["configs"]["vc"]) >= {"b1_only"}


def test_null_du_dong_khop_b1_va_bat_lech(runs):
    _, root, cfgs = runs
    null = pd.read_csv(root / cfgs["d1"]["b1_r5"]["null_file"])
    n_seed_rows = sum(int(pd.read_csv(root / part / "results_Russia_5.csv")["seed"].notna().sum()) for part in ("P6", "VC"))
    assert len(null) == n_seed_rows * 3 and set(null["method"]) == {"B1_chuan", "B0_K2", "B0_K3"} and set(null["protocol"]) == {"GOC", "VC"}
    assert null["n_perm"].eq(1000).all() and null["perm_seed"].eq(0).all() and null["g_null_p95"].notna().all()
    assert np.allclose(null["g_excess"], null["g"] - null["g_null_mean"])
    checked = run_b1_r5.check_null_vs_b1(cfgs, root)
    assert all(item["passed"] for item in checked.values())
    broken = null.copy()
    index = broken.index[broken["method"].eq("B1_chuan")][0]
    broken.loc[index, "f1_star"] += 1e-9
    backup = (root / "r5_null_g.csv").read_bytes()
    broken.to_csv(root / "r5_null_g.csv", index=False)
    with pytest.raises(AssertionError, match="Null và B1"):
        run_b1_r5.check_null_vs_b1(cfgs, root)
    (root / "r5_null_g.csv").write_bytes(backup)


def test_khong_accountid_trong_tep_moi(runs, tmp_path):
    _, root, _ = runs
    ids = {i for i in build_campaign()[0]["accountid"].astype(str) if len(i) >= 6}  # như account_ids: bỏ ID < 6 ký tự
    assert len(ids) >= 30
    hits, bad = run_b1_r5.scan_identifiers(root, ids)
    assert hits == {} and bad == {}
    (tmp_path / "leak.csv").write_text(f"x,accountid\n1,{sorted(ids)[0]}\n", encoding="utf-8")
    hits, bad = run_b1_r5.scan_identifiers(tmp_path, ids)
    assert hits == {"leak.csv": 1} and bad == {"leak.csv": ["accountid"]}


# --- Null trên phân hoạch giả ---
def eligible():
    stream, *_, checkpoints, _ = build_campaign()
    mark = run_p6_vc.io_marks(checkpoints, [0.25])
    return stream, mark.loc[mark["eligible"]].iloc[0].to_dict()


def recorder(tmp_path):
    cfgs = run_b1_r5.load_cfgs()
    return run_b1_r5.NullRecorder(tmp_path / "r5_null_g.csv", cfgs, "h")


def test_null_phan_hoach_gia_gia_tri_biet_truoc(tmp_path):
    from src.eval.t7_checkpoints import observe
    stream, mark = eligible()
    history, current = observe(stream, mark["tau"], mark["episode"])
    nodes = sorted(history["accountid"].unique())
    population, truth = set(current["accountid"]), set(current.loc[~current["is_control"], "accountid"])
    n_io, n = len(truth), len(population)
    floor = 2 * n_io / (n_io + n)
    rec = recorder(tmp_path)
    rec("VC", "Russia_5", stream, mark, "B1_chuan", 42, [set(nodes)])
    rec("VC", "Russia_5", stream, mark, "B1_chuan", 43, [{node} for node in nodes])
    rows = pd.read_csv(tmp_path / "r5_null_g.csv")
    one = rows.loc[rows["method"].eq("B1_chuan") & rows["leiden_seed"].eq(42)].iloc[0]
    assert abs(one["floor"] - floor) < 1e-12 and abs(one["g"]) < 1e-12 and abs(one["g_null_mean"]) < 1e-12 and abs(one["g_null_p95"]) < 1e-12 and not one["above_p95"]
    single = rows.loc[rows["method"].eq("B1_chuan") & rows["leiden_seed"].eq(43)].iloc[0]
    expected = (2 / (1 + n_io) - floor) / (1 - floor)
    assert abs(single["g"] - expected) < 1e-12 and abs(single["g_null_mean"] - expected) < 1e-12 and abs(single["g_null_p95"] - expected) < 1e-12 and not single["above_p95"]
    assert (single["n_io"], single["n_eval"]) == (n_io, n)


def test_resume_ngat_giua_null_va_b1(tmp_path):
    from src.eval.t7_checkpoints import observe
    stream, mark = eligible()
    history, _ = observe(stream, mark["tau"], mark["episode"])
    nodes = sorted(history["accountid"].unique())
    partition = [set(nodes[: len(nodes) // 2]), set(nodes[len(nodes) // 2:])]
    first = recorder(tmp_path)
    first("P6", "Russia_5", stream, mark, "main", 42, partition)
    # Ngắt sau khi ghi null, trước khi ghi dòng B1; thêm nửa dòng cắt dở như bị giết khi đang ghi.
    path = tmp_path / "r5_null_g.csv"
    with path.open("ab") as handle:
        handle.write(b"GOC,Russia_5,9,io_pct,0.25")
    before = len(pd.read_csv(path, on_bad_lines="skip"))
    second = recorder(tmp_path)
    assert path.read_bytes().endswith(b"\n") and len(second.done) == 3
    second("P6", "Russia_5", stream, mark, "main", 42, partition)
    rows = pd.read_csv(path)
    assert len(rows) == 3 and before >= 3 and not rows[["protocol", "episode", "method", "leiden_seed"]].duplicated().any()
    with pytest.raises(AssertionError, match="Resume"):
        recorder(tmp_path)("P6", "Russia_5", stream, mark, "main", 42, [set(nodes)])
    with pytest.raises(AssertionError, match="main"):
        recorder(tmp_path)("P6", "Russia_5", stream, mark, "cap_account_day", 42, partition)


# --- Đường so sánh D1 trên P5 đã commit (không cần data/, không cần B1 Russia_5) ---
def test_so_sanh_d1_tai_lap_3_chien_dich_cu_tren_p5_da_commit():
    cfgs = run_b1_r5.load_cfgs()
    d1 = copy.deepcopy(cfgs["d1"])
    d1["method_campaigns"] = ["Catalonia", "Iran_5", "Thailand"]
    dirs = {**run_d1.input_dirs(cfgs["paths"], cfgs["vc"], cfgs["p6"]), **{key: ROOT / value for key, value in d1["input_dirs"].items() if key != "note"}}
    files = run_d1.input_files(d1, dirs, d1["campaigns"])
    b1_files = run_d1.b1_input_files(d1, dirs, d1["campaigns"], files)
    p5, _ = run_b1_r5.load_p5(cfgs, strict=False)
    loco, picks = run_d1.loco_tables(p5, d1, files)
    same, column = run_b1_r5.frames_equal(pd.read_csv(run_b1_r5.io.StringIO(loco.to_csv(index=False))), pd.read_csv(ROOT / "reports/T9c/D1/d1_loco_v4_choice.csv"), 1e-12)
    assert same, column
    assert all(item["passed"] for item in run_b1_r5.check_loco(loco, d1).values())
    tables, _ = run_d1.b1_tables(d1, b1_files, "")
    compare_rows = run_d1.compare_table(p5, d1, picks, tables)
    out = run_b1_r5.check_old_campaigns(compare_rows, d1, 1e-12)
    assert all(item["passed"] for item in out.values())
    with pytest.raises(AssertionError, match=r"\(a\)"):
        run_b1_r5.check_old_campaigns(compare_rows.assign(mean_d=compare_rows["mean_d"] + 1e-6), d1, 1e-12)


@pytest.mark.parametrize("dirty, same", [(False, True), (True, True), (False, False)])
def test_p5_cua_luot_chay_can_ma_khong_doi(monkeypatch, tmp_path, capsys, dirty, same):
    cfgs = copy.deepcopy(run_b1_r5.load_cfgs())
    path = tmp_path / "run.json"
    path.write_text(json.dumps(dict(commit=FAKE_COMMIT, code_dirty=dirty, run_tag=run_b1_r5.RUN_TAG)), encoding="utf-8")
    cfgs["d1"]["p5_committed"]["run_json"] = str(path)
    monkeypatch.setattr(run_b1_r5, "same_code", lambda *args: same)
    if same and not dirty:
        assert run_b1_r5.load_p5(cfgs)[1]["same_code"]
        return
    with pytest.raises(AssertionError, match="mã đổi"):
        run_b1_r5.load_p5(cfgs)
    assert not run_b1_r5.load_p5(cfgs, strict=False)[1]["same_code"] and "CẢNH BÁO" in capsys.readouterr().out


# --- estimate --count-pairs: đếm cặp không dựng bảng ---
@pytest.mark.parametrize("trial", range(12))
def test_dem_cap_trung_find_next_action_pairs(trial):
    from src.graph.time_aware import find_next_action_pairs
    rng = np.random.default_rng(trial)
    n = int(rng.integers(5, 300))
    ids = rng.integers(0, 25, n)
    users = [f"u{i}" for i in ids] if trial % 2 else [int(i) * 7 for i in ids]
    events = pd.DataFrame(dict(user_id=users, content_id=rng.choice(["a", "b", "c"], n), timestamp=rng.integers(0, 20, n), action_type=rng.choice(["retweet", "hashtag"], n))).sort_values("timestamp", kind="stable")
    layers = ("retweet", "hashtag", "url")
    real = {layer: len(find_next_action_pairs(events.loc[events["action_type"].eq(layer)])) if events["action_type"].eq(layer).any() else 0 for layer in layers}
    assert run_b1_r5.count_pairs(events, layers) == real


# --- Phương án 2 + điều kiện 8 (EdgePairs, cộng theo khối): chỉ đổi cách lưu cặp, kết quả B1 không đổi ---
@pytest.mark.parametrize("variant", ["main", "vc"])
def test_phuong_an_2_cung_cap_beta_do_thi_va_leiden(variant):
    from src.eval.seckin_protocol import MODEL_COLUMNS, build_events, prepare_variant
    from src.eval.t7_checkpoints import build_b1_graphs, checkpoint_pairs, leiden_multiplex, load_config, observe
    from src.graph.time_aware import prepare_action_pairs
    cfg = load_config()
    stream, mark = eligible()
    history, current = observe(stream, mark["tau"], mark["episode"])
    if variant == "main":
        posts_, layers = prepare_variant(history, current, "main", 3, 42)
        events = build_events(posts_, layers)
    else:
        layers = tuple(cfg["ds1_layers"])
        events = build_events(history[MODEL_COLUMNS], layers)
    nodes = sorted(history["accountid"].unique())
    new = checkpoint_pairs(events, layers, mark["tau"])
    old = {layer: prepare_action_pairs(events, layer, keep_zero=True, with_time=True) for layer in layers}
    assert sum(len(frame) for frame in new.values()) > 0
    for layer in layers:
        assert new[layer].matches_frame(old[layer])
    args = (nodes, True, mark["tau"], tuple(cfg["beta_bounds"]), cfg["community_seeds"][0], cfg["edge_tolerance"], cfg["brent_xatol"])
    graphs_new, info_new = build_b1_graphs(new, *args)
    graphs_old, info_old = build_b1_graphs(old, *args)
    for a, b in zip(graphs_new, graphs_old, strict=True):
        assert list(a.nodes) == list(b.nodes) and list(a.edges(data=True)) == list(b.edges(data=True))
    assert {k: (repr(v["beta"]), v["edges_author"], v["zero_only_pairs"]) for k, v in info_new.items()} == {k: (repr(v["beta"]), v["edges_author"], v["zero_only_pairs"]) for k, v in info_old.items()}
    weights = [info_new[layer]["edges_author"] for layer in layers]
    for seed in (42, 43, 44):
        assert leiden_multiplex(graphs_new, nodes, seed, weights) == leiden_multiplex(graphs_old, nodes, seed, weights)


def test_bang_tuong_duong_du_lieu_that_da_dat():
    """Bằng chứng trên dữ liệu thật (lệnh equivalence, chạy trước tag): mọi mốc bảng cặp cũ = mới, F1* trùng kết quả đã commit."""
    payload = json.loads(run_b1_r5.equivalence_path().read_text(encoding="utf-8"))
    rows = payload["rows"]
    assert payload["passed"] and len(rows) == 37
    assert {row["campaign"] for row in rows} == {"Catalonia", "Iran_5", "Russia_5"}
    assert all(row["pairs_equal"] and row["betas_equal"] and row["edges_equal"] and row["partition_equal"] and row["f1_equal_paths"] and row["weights_max_abs_diff"] <= 1e-9 for row in rows)
    assert all(row["f1_equal_committed"] and row["f1_abs_diff_committed"] <= 1e-12 for row in rows if row["campaign"] != "Russia_5")


# --- KLTN_SECKIN_DIR ---
def test_config_hash_khong_doi_khi_doi_seckin_dir(monkeypatch, tmp_path):
    base = run_b1_r5.digest(run_b1_r5.load_cfgs())
    paths = run_b1_r5.load_cfgs()["paths"]
    assert run_p6_vc.seckin_dir(paths) == ROOT / paths["seckin_dir"]
    monkeypatch.setenv("KLTN_SECKIN_DIR", str(tmp_path))
    cfgs = run_b1_r5.load_cfgs()
    assert run_b1_r5.digest(cfgs) == base and run_p6_vc.seckin_dir(cfgs["paths"]) == tmp_path
    monkeypatch.delenv("KLTN_EXTRA_INPUT_DIR", raising=False)
    host = run_b1_r5.host_info(cfgs, "x")
    assert (host["hostname"], host["seckin_dir"], host["extra_input_dir"]) == ("x", tmp_path.name, None)
    monkeypatch.setenv("KLTN_EXTRA_INPUT_DIR", str(tmp_path / "extra"))
    assert run_b1_r5.host_info(cfgs, "x")["extra_input_dir"] == "extra"
    monkeypatch.delenv("KLTN_SECKIN_DIR")
    text = json.dumps(run_b1_r5.host_info(cfgs, "x"))
    assert run_b1_r5.host_info(cfgs, "x")["seckin_dir"] == cfgs["paths"]["seckin_dir"] and not re.search(r"[A-Za-z]:[\\/]|Users|/home/", text)


# --- tệp đơn vị ---
def test_parse_units_gop_seed_va_tu_choi_trung(tmp_path):
    path = tmp_path / "units.txt"
    path.write_text("# header\nGOC 24 42 mem_mb=9000 p50_h=2.0 p90_h=3.0\nGOC 24 43 mem_mb=9000 p50_h=2.0 p90_h=3.0\nVC 17 -\n", encoding="utf-8")
    items = run_b1_r5.parse_units(path)
    assert [(i["protocol"], i["episode"], i["seeds"]) for i in items] == [("GOC", 24, [42, 43]), ("VC", 17, [])]
    assert items[0]["mem_mb"] == 9000.0 and abs(items[0]["p50_h"] - 4.0) < 1e-12
    path.write_text("GOC 24 42\nGOC 24 42\n", encoding="utf-8")
    with pytest.raises(ValueError, match="trùng"):
        run_b1_r5.parse_units(path)


# --- crosscheck ---
def test_crosscheck_phat_hien_sua_mot_canh():
    import networkx as nx
    graph = nx.Graph()
    graph.add_nodes_from(["a", "b", "c"])
    graph.add_edge("a", "b", weight=0.5)
    graph.add_edge("b", "c", weight=0.25)
    base = run_b1_r5.edges_sha256(graph, ["a", "b", "c"])
    changed = graph.copy()
    changed["b"]["c"]["weight"] = 0.25 + 1e-15
    assert run_b1_r5.edges_sha256(changed, ["a", "b", "c"]) != base
    unit = dict(protocol="GOC", episode=12, seed=42, n_rows_D_tau=10, pairs_by_layer={"hashtag": 3}, edges_by_layer={"hashtag": 2}, edges_sha256_by_layer={"hashtag": base}, beta_by_layer={"hashtag": "0.5"}, n_clusters=2, n_clusters_ge2=1, f1_star=0.5, G=0.4, timing=dict(total_s=10.0))
    ref = dict(units=[unit])
    assert run_b1_r5.crosscheck_compare(ref, copy.deepcopy(ref), 1e-12)[0]
    bad = copy.deepcopy(ref)
    bad["units"][0]["edges_sha256_by_layer"]["hashtag"] = run_b1_r5.edges_sha256(changed, ["a", "b", "c"])
    passed, detail = run_b1_r5.crosscheck_compare(ref, bad, 1e-12)
    assert not passed and detail[0]["fields_diff"] == ["edges_sha256_by_layer"]
    near = copy.deepcopy(ref)
    near["units"][0]["f1_star"] += 1e-13
    assert run_b1_r5.crosscheck_compare(ref, near, 1e-12)[0]
    near["units"][0]["G"] += 1e-9
    assert run_b1_r5.crosscheck_compare(ref, near, 1e-12)[1][0]["fields_diff"] == ["G"]


# --- merge ---
FAKE_COMMIT = "c" * 40


def fake_shard(runs, tmp_path, label="fake", **change):
    import shutil
    _, source, cfgs = runs
    shard = tmp_path / f"shard_{label}"
    shutil.copytree(source, shard)
    for part in ("P6", "VC"):
        run = json.loads((shard / part / "run.json").read_text(encoding="utf-8"))
        run.update(commit=FAKE_COMMIT, code_dirty=False)
        (shard / part / "run.json").write_text(json.dumps(run), encoding="utf-8")
    info = dict(label=label, commit=FAKE_COMMIT, tags=["b1-r5-v1"], run_tag=run_b1_r5.RUN_TAG, code_dirty=False, config_hash=run_b1_r5.digest(cfgs), smoke=False, host=dict(hostname="h", python="3"), invocations=[])
    info.update(change)
    (shard / "shard.json").write_text(json.dumps(info), encoding="utf-8")
    (shard / f"crosscheck_{info['label']}.json").write_text(json.dumps(dict(passed=True, commit=FAKE_COMMIT, smoke=False)), encoding="utf-8")
    return shard, cfgs


def long_ids():
    return {i for i in build_campaign()[0]["accountid"].astype(str) if len(i) >= 6}


def test_merge_gop_dung_va_tu_choi_trung_khoa(runs, tmp_path):
    shard, cfgs = fake_shard(runs, tmp_path)
    dest = tmp_path / "dest"
    state = dict(commit=FAKE_COMMIT)
    info = run_b1_r5.merge_shard(shard, dest, cfgs, state, long_ids())
    assert set(info["files"]) == {"P6/results_Russia_5.csv", "VC/results_Russia_5.csv", "r5_null_g.csv"}
    for name in info["files"]:
        assert pd.read_csv(dest / name).shape[0] == pd.read_csv(shard / name).shape[0]
    assert (dest / "shards" / "fake" / "shard.json").is_file() and (dest / "shards" / "fake" / "crosscheck_fake.json").is_file()
    assert (shard / "P6" / "run.log").is_file() and not list(dest.rglob("run.log"))
    assert run_b1_r5.check_complete(cfgs, dest)["missing"] is not None
    with pytest.raises(SystemExit, match="đã gộp shard"):
        run_b1_r5.merge_shard(shard, dest, cfgs, state, long_ids())
    other, _ = fake_shard(runs, tmp_path, label="other")
    with pytest.raises(SystemExit, match="trùng khóa"):
        run_b1_r5.merge_shard(other, dest, cfgs, state, long_ids())


@pytest.mark.parametrize("change, message", [(dict(run_tag="b1-r5-v1"), "khác commit/tag"), (dict(run_tag=None), "khác commit/tag"), (dict(commit="d" * 40), "khác commit/tag"), (dict(config_hash="x"), "khác config_hash"), (dict(smoke=True), "chạy khói")])
def test_merge_tu_choi_khac_tag_hash_hoac_khoi(runs, tmp_path, change, message):
    shard, cfgs = fake_shard(runs, tmp_path, **change)
    with pytest.raises(SystemExit, match=message):
        run_b1_r5.merge_shard(shard, tmp_path / "dest", cfgs, dict(commit=FAKE_COMMIT), long_ids())


def test_merge_tu_choi_thieu_crosscheck_hoac_crosscheck_lech(runs, tmp_path):
    shard, cfgs = fake_shard(runs, tmp_path)
    (shard / "crosscheck_fake.json").unlink()
    with pytest.raises(SystemExit, match="thiếu crosscheck_fake.json"):
        run_b1_r5.merge_shard(shard, tmp_path / "dest", cfgs, dict(commit=FAKE_COMMIT), long_ids())
    (shard / "crosscheck_fake.json").write_text(json.dumps(dict(passed=False, commit=FAKE_COMMIT)), encoding="utf-8")
    with pytest.raises(SystemExit, match="crosscheck chưa đạt"):
        run_b1_r5.merge_shard(shard, tmp_path / "dest", cfgs, dict(commit=FAKE_COMMIT), long_ids())


def test_merge_tu_choi_khi_co_accountid(runs, tmp_path):
    shard, cfgs = fake_shard(runs, tmp_path)
    leaked = sorted(long_ids())[0]
    (shard / "VC" / "run.log").write_text(f"x {leaked}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="định danh"):
        run_b1_r5.merge_shard(shard, tmp_path / "dest", cfgs, dict(commit=FAKE_COMMIT), long_ids())


def test_check_complete_bao_thieu_don_vi(runs):
    _, root, cfgs = runs
    result = run_b1_r5.check_complete(cfgs, root)
    assert not result["complete"] and any(item.startswith("GOC ") for item in result["missing"])


def kahan_by_edge(pairs, beta):
    """Tổng Kahan viết tay theo thứ tự dòng trong mỗi cạnh (thuật toán groupby().sum() của pandas cho bảng cặp)."""
    out = []
    weights = pairs.w0(0, len(pairs)) * np.exp(-float(beta) * pairs.dd(0, len(pairs)))
    for e in range(pairs.n_edges):
        total, compensation = 0.0, 0.0
        for value in weights[pairs.starts[e]:pairs.starts[e + 1]]:
            y = value - compensation
            t = total + y
            compensation = (t - total) - y
            total = t
        out.append(total)
    return np.array(out)


@pytest.mark.parametrize("limit", [1, 7, 10**9])
def test_edge_weights_trung_kahan_viet_tay_ke_ca_canh_rat_lon(limit):
    from src.graph.time_aware import EdgePairs
    rng = np.random.default_rng(11)
    counts = np.array([3, 250_000, 1, 40, 120_000])
    total = int(counts.sum())
    pairs = EdgePairs(["a", "b", "c", "d"], [0, 0, 1, 1, 2], [1, 2, 2, 3, 3], counts, rng.integers(0, 5000, total).astype(np.int32), rng.integers(2, 40, total).astype(np.int32), 10.0)
    for beta in (0.0, 0.37, 12.5):
        assert np.array_equal(pairs.edge_weights(beta, limit=limit), kahan_by_edge(pairs, beta))


def test_edge_pairs_khoi_va_b1_goc():
    from src.graph.time_aware import EdgePairs
    pairs = EdgePairs(["a", "b", "c"], [0, 0, 1], [1, 2, 2], [2, 3, 1], np.array([0, 5, 0, 0, 7, 0], dtype=np.int32), np.full(6, 3, dtype=np.int32), 9.0)
    assert [block for block in pairs.blocks(limit=3)] == [(0, 1), (1, 2), (2, 3)] and list(pairs.blocks(limit=5)) == [(0, 2), (2, 3)]
    assert pairs.zero_only().tolist() == [False, False, True]
    nonzero = pairs.nonzero()
    assert (nonzero.edge_u.tolist(), nonzero.edge_v.tolist(), nonzero.counts.tolist(), nonzero.delta.tolist()) == ([0, 0], [1, 2], [1, 1], [5, 7])


@pytest.mark.parametrize("trial", range(8))
def test_dem_canh_trung_edge_pairs(trial):
    from src.graph.time_aware import prepare_action_pairs_edges
    rng = np.random.default_rng(100 + trial)
    n = int(rng.integers(5, 300))
    events = pd.DataFrame(dict(user_id=[f"u{i}" for i in rng.integers(0, 25, n)], content_id=rng.choice(["a", "b", "c"], n), timestamp=rng.integers(0, 20, n), action_type=rng.choice(["retweet", "hashtag"], n))).sort_values("timestamp", kind="stable")
    counted = run_b1_r5.count_edges(events, ("retweet", "hashtag", "url"), flush=7)
    assert counted == {layer: prepare_action_pairs_edges(events, layer).n_edges if events["action_type"].eq(layer).any() else 0 for layer in ("retweet", "hashtag", "url")}



# --- Kaggle theo Review-2026-12-07 §6.2 ---
KEY = bytes(range(32))


def test_bi_danh_hmac_tat_dinh_co_khoa_va_giu_thu_tu():
    values = ["b", "a", "ab", "10", "9", "a"]
    first, again = run_b1_r5.pseudonym_map(values, KEY, "account"), run_b1_r5.pseudonym_map(values, KEY, "account")
    other = run_b1_r5.pseudonym_map(values, bytes(32), "account")
    assert first == again and all(first[v] != other[v] for v in first)
    assert all(run_b1_r5.PSEUDONYM.match(alias) for alias in first.values())
    assert sorted(first, key=first.get) == sorted(set(values))
    assert run_b1_r5.pseudonym_map(["x"], KEY, "account")["x"] != run_b1_r5.pseudonym_map(["x"], KEY, "content")["x"]
    assert not set(first.values()) & set(values)


def synthetic_extract():
    stream, *_, checkpoints, _ = build_campaign()
    marks = run_p6_vc.io_marks(checkpoints, [0.25, 1.0])
    chosen = [marks.loc[(marks["episode"] == 2) & np.isclose(marks["q"], 1.0)].iloc[0].to_dict(), marks.loc[(marks["episode"] == 3) & np.isclose(marks["q"], 0.25)].iloc[0].to_dict()]
    cfgs = run_b1_r5.load_cfgs()
    data, nodes, payload, checks = run_b1_r5.extract_frames(stream, chosen, cfgs, KEY, 3)
    return stream, chosen, cfgs, data, nodes, payload, checks


def test_tep_trich_chi_cot_cho_phep_dong_den_tau_max_khong_id_goc_khong_nhan():
    stream, chosen, cfgs, data, nodes, payload, checks = synthetic_extract()
    assert list(data.columns) == ["user", "t_min", "action_type", "content"] and list(nodes.columns) == ["user", "in_2", "in_3"]
    assert data["t_min"].max() <= max(pd.Timestamp(m["tau"]) for m in chosen)
    originals = set(stream["accountid"].astype(str)) | {"p", "q", "r", "s", "t", "u", "h"}
    assert not originals & (set(data["user"]) | set(data["content"]) | set(nodes["user"]))
    assert all(checks[e]["subset_of_last"] and checks[e]["events_match_build_events"] for e in (2, 3))
    assert payload["labels_included"] is False and "is_control" not in json.dumps(payload)
    assert nodes["in_2"].sum() <= nodes["in_3"].sum() and not (nodes["in_2"] & ~nodes["in_3"]).any()


def test_worker_tren_tep_trich_trung_duong_truc_tiep_va_anh_xa_nguoc(tmp_path):
    from src.eval.seckin_protocol import build_events, prepare_variant
    from src.eval.t7_checkpoints import build_b1_graphs, checkpoint_pairs, leiden_multiplex, observe
    stream, chosen, cfgs, data, nodes, payload, _ = synthetic_extract()
    data.to_parquet(tmp_path / "events.parquet", index=False)
    nodes.to_parquet(tmp_path / "nodes.parquet", index=False)
    payload.update(crosscheck_episode=2, run_episodes=[3])
    payload["params"]["seeds"] = [42, 43]
    (tmp_path / "marks.json").write_text(json.dumps(payload), encoding="utf-8")
    report = run_b1_r5.load_kaggle_worker().worker(tmp_path, tmp_path / "out", "run")
    assert report["kahan_selfcheck"]["passed"] and {(r["episode"], r["seed"]) for r in report["results"]} == {(2, 42), (3, 42), (3, 43)}
    t7 = cfgs["t7"]
    for mark in chosen:
        history, current = observe(stream, mark["tau"], mark["episode"])
        posts, layers = prepare_variant(history, current, "main", 3, 42)
        node_list = sorted(history["accountid"].unique())
        graphs, info = build_b1_graphs(checkpoint_pairs(build_events(posts, layers), layers, mark["tau"]), node_list, True, mark["tau"], tuple(t7["beta_bounds"]), t7["community_seeds"][0], t7["edge_tolerance"], t7["brent_xatol"])
        inverse = run_b1_r5.account_inverse(stream, max(m["tau"] for m in chosen), KEY)
        for unit in [r for r in report["results"] if r["episode"] == mark["episode"]]:
            assert unit["beta_by_layer"] == {layer: repr(float(info[layer]["beta"])) for layer in layers}
            direct = leiden_multiplex(graphs, node_list, unit["seed"], [info[layer]["edges_author"] for layer in layers])
            assert run_b1_r5.mapped_partition(tmp_path / "out" / f"partition_{mark['episode']}_{unit['seed']}.parquet", inverse) == direct
        if mark["episode"] == 2:
            for layer, graph in zip(layers, graphs):
                assert np.array_equal(np.load(tmp_path / "out" / f"weights_2_{layer}.npy"), np.array([w for *_, w in graph.edges(data="weight")]))


def test_script_kaggle_dung_khi_co_mang(monkeypatch):
    worker = run_b1_r5.load_kaggle_worker()

    class Connection:
        def close(self):
            pass
    monkeypatch.setattr(worker.socket, "create_connection", lambda *a, **k: Connection())
    with pytest.raises(RuntimeError, match="có mạng"):
        worker.assert_offline()

    def refuse(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr(worker.socket, "create_connection", refuse)
    assert worker.assert_offline()


def test_manifest_khong_chua_khoa_hay_bi_danh_va_xoa_can_anh(monkeypatch, tmp_path):
    cfgs = copy.deepcopy(run_b1_r5.load_cfgs())
    cfgs["d1"]["b1_r5"]["kaggle"].update(manifest=str(tmp_path / "kaggle_manifest.json"), key_path=str(tmp_path / "key.bin"))
    (tmp_path / "key.bin").write_bytes(KEY)
    alias = run_b1_r5.pseudonym_map(["x"], KEY, "account")["x"]
    with pytest.raises(AssertionError, match="bí danh"):
        run_b1_r5.save_manifest(cfgs, dict(file=alias))
    with pytest.raises(AssertionError, match="khóa"):
        run_b1_r5.save_manifest(cfgs, dict(secret=KEY.hex()))
    run_b1_r5.save_manifest(cfgs, dict(key_sha256=run_b1_r5.key_sha256(KEY)))
    monkeypatch.setattr(run_b1_r5, "load_cfgs", lambda: cfgs)
    with pytest.raises(SystemExit, match="screenshot"):
        run_b1_r5.cmd_kaggle_manifest(types.SimpleNamespace(kaggle=None, uploaded_at=None, deleted_at="2026-12-15T10:00:00Z", screenshot=str(tmp_path / "missing.png")))
    (tmp_path / "shot.png").write_bytes(b"png")
    run_b1_r5.cmd_kaggle_manifest(types.SimpleNamespace(kaggle=None, uploaded_at="2026-12-14T09:00:00Z", deleted_at="2026-12-15T10:00:00Z", screenshot=str(tmp_path / "shot.png")))
    saved = json.loads((tmp_path / "kaggle_manifest.json").read_text(encoding="utf-8"))
    assert saved["deleted_at"] and saved["deletion_screenshot"]["sha256"] and KEY.hex() not in json.dumps(saved)


def test_manifest_nh24_chi_them_ba_khoa(monkeypatch, tmp_path):
    cfgs = copy.deepcopy(run_b1_r5.load_cfgs())
    spec = cfgs["d1"]["b1_r5"]
    target = tmp_path / "kaggle_manifest.json"
    old = json.loads((ROOT / spec["kaggle"]["manifest"]).read_text(encoding="utf-8"))
    committed = old["local_run_skipped"]
    for key in ("kaggle_visibility", "local_run_skipped", "pseudonym_note"):
        old.pop(key, None)  # đúng cả trước và sau khi manifest thật có khóa mới
    target.write_text(json.dumps(old, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    spec["kaggle"].update(manifest=str(target), key_path=str(tmp_path / "key.bin"))
    (tmp_path / "key.bin").write_bytes(KEY)
    shard = tmp_path / spec["output_root"] / "shards/local/shard.json"  # shard Windows chỉ còn ở tag reports-win-v1: dùng shard giả
    shard.parent.mkdir(parents=True)
    shard.write_text(json.dumps(dict(invocations=[dict(available_ram_mb_before=mb, started_utc="2026-12-10T07:35:56+00:00") for mb in (7561, 8531)])), encoding="utf-8")
    monkeypatch.setattr(run_b1_r5, "ROOT", tmp_path)
    monkeypatch.setattr(run_b1_r5, "load_cfgs", lambda: cfgs)
    argv = ["kaggle-manifest", "--dataset-visibility", "Private", "--notebook-visibility", "Public", "--visibility-confirmed-at", "2026-12-19"]
    for bad in (argv[:3], argv[:5]):  # thiếu tham số: từ chối, không ghi
        with pytest.raises(SystemExit, match="cần đủ"):
            run_b1_r5.cmd_kaggle_manifest(run_b1_r5.parse_args(bad))
    for bad in ([*argv[:2], "private", *argv[3:]], [*argv[:-1], "19/12/2026"]):
        with pytest.raises(SystemExit):
            run_b1_r5.parse_args(bad)
    assert json.loads(target.read_text(encoding="utf-8")) == old
    run_b1_r5.cmd_kaggle_manifest(run_b1_r5.parse_args(["kaggle-manifest", "--local-skip-reason"]))
    assert "pseudonym_note" not in json.loads(target.read_text(encoding="utf-8"))  # mỗi cờ một khóa
    run_b1_r5.cmd_kaggle_manifest(run_b1_r5.parse_args([*argv, "--local-skip-reason", "--pseudonym-note"]))
    new = json.loads(target.read_text(encoding="utf-8"))
    assert set(new) - set(old) == {"kaggle_visibility", "local_run_skipped", "pseudonym_note"} and {key: new[key] for key in old} == old
    assert (new["kaggle_visibility"]["dataset"], new["kaggle_visibility"]["notebook"]) == ("Private", "Public") and old["deleted_at"][:10] in new["kaggle_visibility"]["status"]
    skipped = new["local_run_skipped"]
    available = [run["available_ram_mb_before"] for run in json.loads((tmp_path / skipped["available_ram_mb_local_runs"]["source"]).read_text(encoding="utf-8"))["invocations"]]
    assert skipped["episodes"] == spec["kaggle"]["episodes"] and skipped["estimates_mb"] == spec["memory_model"]["estimates_mb"] and skipped["limit_share"] == spec["limits"]["memory_share_of_available"]
    assert skipped["available_ram_mb"] is None and (skipped["available_ram_mb_local_runs"]["min"], skipped["available_ram_mb_local_runs"]["max"]) == (min(available), max(available))
    assert skipped["limit_mb_at_max"] == round(skipped["limit_share"] * max(available)) and skipped["exceeds_limit"] == {name: value > skipped["limit_mb_at_max"] for name, value in skipped["estimates_mb"].items()}
    assert all(skipped["available_ram_mb_local_runs"][key] == committed["available_ram_mb_local_runs"][key] for key in ("min", "max"))
    assert all(skipped[key] == committed[key] for key in ("limit_mb_at_max", "exceeds_limit"))
    check_json_file(target, {"ab" * 21})


def test_script_kaggle_kiem_ma_ca_khi_kaggle_tu_giai_nen(tmp_path):
    import hashlib
    import tarfile
    worker = run_b1_r5.load_kaggle_worker()
    source = tmp_path / "src_tree"
    (source / "src" / "a").mkdir(parents=True)
    (source / "src" / "a" / "x.py").write_text("x = 1\n", encoding="utf-8")
    (source / "configs").mkdir()
    (source / "configs" / "t7.json").write_text("{}\n", encoding="utf-8")
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    archive = dataset / run_b1_r5.CODE_ARCHIVE
    with tarfile.open(archive, "w") as handle:
        handle.add(source / "src", arcname="src")
        handle.add(source / "configs", arcname="configs")
    files = run_b1_r5.archive_members(archive)
    assert set(files) == {"src/a/x.py", "configs/t7.json"}
    upload = dict(code_archive=run_b1_r5.CODE_ARCHIVE, code_files=files, files=[dict(name=run_b1_r5.CODE_ARCHIVE, sha256=hashlib.sha256(archive.read_bytes()).hexdigest())])
    assert worker.prepare_code(dataset, upload, tmp_path / "code1") == "archive" and (tmp_path / "code1" / "src" / "a" / "x.py").is_file()
    archive.unlink()
    import shutil
    shutil.copytree(source, dataset / "code")
    assert worker.prepare_code(dataset, upload, tmp_path / "code2").startswith("kaggle_extracted")
    (dataset / "code" / "src" / "a" / "x.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="code_files"):
        worker.prepare_code(dataset, upload, tmp_path / "code3")
    (dataset / "code" / "src" / "a" / "x.py").write_text("x = 1\n", encoding="utf-8")
    (dataset / "code" / "extra.py").write_text("", encoding="utf-8")
    with pytest.raises(RuntimeError, match="code_files"):
        worker.prepare_code(dataset, upload, tmp_path / "code4")


BLOCKER = r'''
import importlib.abc, importlib.metadata as md, json, sys
allowed = set(json.loads(sys.argv[2]))
dist = md.packages_distributions()
class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        top = name.split(".")[0]
        if top in sys.stdlib_module_names or top == "src" or top.startswith("_"):
            return None
        owners = {d.lower() for d in dist.get(top, [])}
        if owners and not owners & allowed:
            raise ImportError(f"BLOCKED {name} {sorted(owners)}")
sys.meta_path.insert(0, Blocker())
sys.path.insert(0, sys.argv[3])
import importlib.util
spec = importlib.util.spec_from_file_location("w", sys.argv[3] + "/scripts/kaggle/b1_r5_kaggle.py")
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
report = w.worker(sys.argv[1], sys.argv[1] + "/out", "run")
print("UNITS", len(report["results"]), report["kahan_selfcheck"]["passed"])
'''


def test_worker_kaggle_chi_can_goi_trong_danh_sach(tmp_path):
    """Worker chạy trọn (kiểm chéo + đợt chạy) trong tiến trình chặn mọi gói ngoài b1_r5.kaggle.packages: danh sách wheel đủ cho Kaggle."""
    stream, chosen, cfgs, data, nodes, payload, _ = synthetic_extract()
    data.to_parquet(tmp_path / "events.parquet", index=False)
    nodes.to_parquet(tmp_path / "nodes.parquet", index=False)
    payload.update(crosscheck_episode=2, run_episodes=[3])
    (tmp_path / "marks.json").write_text(json.dumps(payload), encoding="utf-8")
    packages = [p.lower() for p in cfgs["d1"]["b1_r5"]["kaggle"]["packages"]]
    import sys
    done = subprocess.run([sys.executable, "-c", BLOCKER, str(tmp_path), json.dumps(packages), str(ROOT)], capture_output=True, text=True, env={**__import__("os").environ, "PYTHONHASHSEED": "0"})
    assert done.returncode == 0 and "UNITS 4 True" in done.stdout, done.stderr[-2000:]
