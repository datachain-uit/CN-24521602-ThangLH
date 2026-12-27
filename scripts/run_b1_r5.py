"""B1-R5 (Review-2026-12-05 §6.1, §6.6; null G theo §6.3, QT17): B1-chuẩn GOC (job P6 main) và VC trên Russia_5, q = 25%, Leiden seed 42–44; so với TRIV_days_history, TRIV_LOCO-v4, TRIV_LOCO-v3 bằng đường so sánh của D1; null hoán vị nhãn cho G (mô tả).

Lệnh con:
  estimate  — chạy thật đợt lớn nhất và nhỏ nhất (1 seed, GOC và VC, có null) vào --output-root tạm; hiệu chỉnh hàm khớp runtime của T9c; không ghi reports/.
  run       — gọi scripts/run_p6_vc.py với configs/t9c_b1, --only P6 (GOC) hoặc VC, kèm callback null (ghi r5_null_g.csv trước dòng B1).
  summarize — so sánh q = 25% bằng loco_tables, b1_tables, compare_table của scripts/run_d1.py trên P5 đã commit; tổng hợp null; ghi D1/ và r5_summary.json.
  verify    — mọi kiểm tra sau lượt chạy chính thức.
Phân hoạch chỉ nằm trong bộ nhớ; CSV/JSON chỉ có số tổng hợp (không accountid, postid, hashtag, URL, mention).
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_d1, run_p6_vc  # noqa: E402
from scripts.analyze_p6_vc import read_results  # noqa: E402
from scripts.run_null_t13 import null_stats  # noqa: E402
from scripts.run_t7 import campaign_files, package_versions  # noqa: E402
from scripts.run_t9c import actions_until  # noqa: E402
from scripts.summarize_null_t13 import wilson  # noqa: E402
from src.eval.metrics import partition_metrics  # noqa: E402
from src.eval.protocol_v3 import WIN  # noqa: E402
from src.eval.p6_variants import _q_text, append_rows, io_marks, read_shard, vc_marks, vc_stream  # noqa: E402
from src.eval.t7_checkpoints import _int_text, format_tau, observe, random_partition  # noqa: E402
from src.eval.t9c import file_sha256, predict_hours  # noqa: E402
from src.eval.w1 import repo_path  # noqa: E402

CONFIG_DIR = "configs/t9c_b1"
PART = {"GOC": "P6", "VC": "VC"}
NULL_COLUMNS = ["protocol", "campaign", "episode", "checkpoint_type", "q", "tau", "method", "leiden_seed", "config_hash", "n_io", "n_ctrl", "n_eval", "f1_star", "floor", "g", "g_null_mean", "g_null_p95", "above_p95", "g_excess", "n_clusters_ge2", "n_io_clusters_ge2", "best_cluster_size", "n_perm", "perm_seed", "runtime_null_s"]
MARK_CHECK = ["tau", "tau_goc", "tau_vc", "eligible", "eligible_goc", "eligible_vc", "n_io", "n_ctrl", "io_actions_episode"]
FORBIDDEN_COLUMNS = {"accountid", "postid", "hashtags", "hashtag", "urls", "url", "account_mentions", "mention", "mentions", "reposted_postid", "text"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git(*args, binary=False):
    found = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=False)
    return found.stdout if binary else found.stdout.decode("utf-8").strip()


# --- Config ---
def load_cfgs():
    """paths, t7, p6, vc của configs/t9c_b1 (qua run_p6_vc.load_all), d1 (d1_config), null (configs/null.json)."""
    paths, t7, p6, vc = run_p6_vc.load_all(CONFIG_DIR)
    d1 = json.loads((ROOT / paths["d1_config"]).read_text(encoding="utf-8"))
    base_paths = json.loads((ROOT / "configs" / "paths.json").read_text(encoding="utf-8"))
    ncfg = json.loads((ROOT / base_paths["null_config"]).read_text(encoding="utf-8"))
    return dict(paths=paths, t7=t7, p6=p6, vc=vc, d1=d1, null=ncfg)


def check_config(cfgs):
    """Assert: K_c, K của Russia_5 trùng configs/t9c tại tag t9c-k; null_g trùng configs/null.json; phạm vi chỉ B1-chuẩn, q = 25%, seed 42–44; thư mục ra dưới output_root. Trả dict ghi vào run.json."""
    p6, vc, d1, t7, ncfg = cfgs["p6"], cfgs["vc"], cfgs["d1"], cfgs["t7"], cfgs["null"]
    spec = d1["b1_r5"]
    campaign, tag = spec["campaign"], spec["k_tag"]
    tagged = {name: json.loads(git("show", f"{tag}:{path}")) for name, path in spec["k_tag_files"].items()}
    k_c, cap_k = int(tagged["vc"]["k_c"][campaign]), int(tagged["p6"]["cap_k_p6"][campaign])
    if int(vc["k_c"][campaign]) != k_c or int(d1["k_c"][campaign]) != k_c:
        raise AssertionError(f"k_c[{campaign}] của {CONFIG_DIR} khác tag {tag} ({k_c}). DỪNG.")
    if int(p6["cap_k_p6"][campaign]) != cap_k:
        raise AssertionError(f"cap_k_p6[{campaign}] của {CONFIG_DIR} khác tag {tag} ({cap_k}). DỪNG.")
    ng = d1["null_g"]
    if (ng["n_perm"], ng["seed"], ng["quantile"]) != (ncfg["null_g"]["n_perm"], ncfg["null_g"]["seed"], ncfg["null_g"]["quantile"]) or ng["tolerance"] != ncfg["reproduction"]["tolerance"]:
        raise AssertionError("null_g của d1.json khác configs/null.json. DỪNG.")
    if (ng["b0_calibration"]["flag_lo_gt"], ng["b0_calibration"]["ci_level"]) != (ncfg["b0_calibration"]["flag_lo_gt"], ncfg["b0_calibration"]["ci_level"]):
        raise AssertionError("b0_calibration của d1.json khác configs/null.json. DỪNG.")
    if ng["methods"] != ncfg["report_extra"]["null_methods"] or ng["methods"] != ["B1_chuan", *(f"B0_K{k}" for k in t7["b0_clusters"])]:
        raise AssertionError("Phương pháp null khác null_methods của configs/null.json hoặc b0_clusters của configs/t7.json. DỪNG.")
    seeds = spec["leiden_seeds"]
    if not (seeds == p6["seeds"] == vc["seeds"] == ncfg["report_extra"]["leiden_seeds"]):
        raise AssertionError("Leiden seed khác 42–44. DỪNG.")
    if p6["campaigns"] != [campaign] or p6["variants"] != ["main"] or p6["reset_state_campaigns"] or p6["q_values"] != [spec["q"]]:
        raise AssertionError("p6.json của B1-R5 phải chỉ có Russia_5, biến thể main, q = 25%. DỪNG.")
    if vc["method_campaigns"] != [campaign] or vc["p5_campaigns"] != [campaign] or vc["b1_methods"] != ["B1_chuan"] or vc["q_values"] != [spec["q"]] or vc["day_values"] or vc.get("b1_only") is not True:
        raise AssertionError("vc.json của B1-R5 phải chỉ có B1_chuan của Russia_5, q = 25%, b1_only. DỪNG.")
    if p6["output_dir"] != f"{spec['output_root']}/P6" or vc["output_dir"] != f"{spec['output_root']}/VC" or cfgs["paths"]["d1_output_dir"] != f"{spec['output_root']}/D1":
        raise AssertionError("Thư mục ra phải nằm dưới output_root của b1_r5. DỪNG.")
    return dict(k_tag=tag, k_c=k_c, cap_k_p6=cap_k, k_c_matches_tag=True, cap_k_matches_tag=True, null_matches_configs_null=True)


def digest(cfgs):
    """config_hash như run_p6_vc.main (cùng khóa của dòng B1)."""
    return run_p6_vc.config_hash(cfgs["t7"], cfgs["p6"], cfgs["vc"], ROOT / cfgs["paths"]["t9_output_dir"] / run_p6_vc.P2_FILE)


def config_sha(cfgs):
    files = [*run_p6_vc.config_files(CONFIG_DIR).values(), ROOT / cfgs["paths"]["d1_config"], ROOT / "configs" / "null.json"]
    return {str(path.relative_to(ROOT)).replace("\\", "/"): file_sha256(path) for path in files}


def out_root(cfgs, output_root=None):
    """reports/T9c/B1 (chính thức) hoặc --output-root tạm (phải ngoài reports/)."""
    if not output_root:
        return ROOT / cfgs["d1"]["b1_r5"]["output_root"]
    root = Path(output_root).resolve()
    if root == ROOT or ROOT / "reports" in [root, *root.parents]:
        raise SystemExit("--output-root phải nằm ngoài reports/ của repo.")
    return root


def official_guard(cfgs):
    """Lượt chính thức: HEAD có tag bắt đầu bằng b1_r5.tag (vd. b1-r5-v1, b1-r5-v1b) và code sạch."""
    state = run_p6_vc.git_state()
    prefix = cfgs["d1"]["b1_r5"]["tag"]
    if state["code_dirty"] or not any(tag.startswith(prefix) for tag in state["tags"]):
        raise SystemExit(f"TỪ CHỐI: lượt chính thức cần HEAD có tag {prefix}* và code_dirty = False (hiện: tags {state['tags']}, code_dirty {state['code_dirty']}).")
    return state


# --- Null G ---
def null_key(row):
    return (str(row["protocol"]), str(row["campaign"]), _int_text(row["episode"]), _q_text(row["q"]), str(row["method"]), _int_text(row["leiden_seed"]), str(row["config_hash"]))


def read_null(path):
    """{khóa: f1_star} của r5_null_g.csv; dòng cuối cắt dở được cắt như read_shard; khóa trùng hoặc dòng hỏng ở giữa thì báo lỗi."""
    keys = read_shard(path, NULL_COLUMNS, null_key)
    if not keys:
        return {}
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {null_key(row): float(row["f1_star"]) for row in frame.to_dict("records")}


class NullRecorder:
    """partition_fn của run_p6_vc: với mỗi phân hoạch B1-chuẩn (và B0_K2/K3 cùng seed trên tập đánh giá), ghi ngay dòng null vào r5_null_g.csv trước khi dòng B1 được ghi.

    Resume: khóa đã có thì chỉ kiểm f1_star tính lại trùng giá trị đã ghi (dung sai), không ghi lại.
    """

    def __init__(self, path, cfgs, config_hash):
        self.path, self.config_hash = Path(path), config_hash
        self.cfg, self.k_values = cfgs["d1"]["null_g"], list(cfgs["t7"]["b0_clusters"])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done = read_null(self.path)
        self.cache = {}
        self.seconds = 0.0

    def population(self, label, source, mark):
        key = (label, int(mark["episode"]), format_tau(mark["tau"]))
        if key not in self.cache:
            self.cache = {}
            _, current = observe(source, mark["tau"], mark["episode"])
            population, truth = set(current["accountid"]), set(current.loc[~current["is_control"], "accountid"])
            if (len(truth), len(population) - len(truth)) != (int(mark["n_io"]), int(mark["n_ctrl"])):
                raise AssertionError(f"Tập đánh giá {key} khác n_io, n_ctrl của mốc.")
            self.cache[key] = (population, truth)
        return self.cache[key]

    def __call__(self, protocol, campaign, source, mark, method, seed, partition):
        clock = perf_counter()
        if protocol == "P6" and method != "main":
            raise AssertionError(f"Job P6 của B1-R5 chỉ có biến thể main (nhận {method}).")
        if protocol not in ("P6", "VC") or (protocol == "VC" and method != "B1_chuan"):
            raise AssertionError(f"Phân hoạch ngoài phạm vi B1-R5: {protocol} {method}.")
        label = "GOC" if protocol == "P6" else "VC"
        population, truth = self.population(label, source, mark)
        tol, rows = self.cfg["tolerance"], []
        units = [("B1_chuan", partition), *((f"B0_K{k}", random_partition(population, k, seed)) for k in self.k_values)]
        for name, part in units:
            base = dict(protocol=label, campaign=campaign, episode=mark["episode"], checkpoint_type=mark["checkpoint_type"], q=mark["q"], tau=mark["tau"], method=name, leiden_seed=int(seed), config_hash=self.config_hash)
            key = null_key(base)
            f1 = partition_metrics(part, population, truth)["f1_star"]
            if key in self.done:
                if not abs(self.done[key] - f1) <= tol:
                    raise AssertionError(f"Resume: f1_star của {key[:6]} khác dòng null đã ghi ({self.done[key]} ≠ {f1}). DỪNG.")
                continue
            started = perf_counter()
            stats = null_stats(part, population, truth, f1, self.cfg["n_perm"], self.cfg["seed"], self.cfg["quantile"], tol)
            rows.append(dict(base, n_io=len(truth), n_ctrl=len(population) - len(truth), n_eval=stats["n_eval"], f1_star=stats["f1_star"], floor=stats["floor"], g=stats["g_observed"], g_null_mean=stats["g_null_mean"], g_null_p95=stats["g_null_p95"], above_p95=stats["above_p95"], g_excess=stats["g_excess"], n_clusters_ge2=stats["n_clusters_ge2"], n_io_clusters_ge2=stats["n_io_clusters_ge2"], best_cluster_size=stats["best_cluster_size"], n_perm=self.cfg["n_perm"], perm_seed=self.cfg["seed"], runtime_null_s=perf_counter() - started))
        if rows:
            append_rows(self.path, rows, NULL_COLUMNS)
            self.done.update({null_key(row): float(row["f1_star"]) for row in rows})
        self.seconds += perf_counter() - clock


# --- run ---
def run_argv(cfgs, protocol, args, root):
    argv = ["--campaigns", cfgs["d1"]["b1_r5"]["campaign"], "--config-dir", CONFIG_DIR, "--only", PART[protocol]]
    if args.resume:
        argv.append("--resume")
    if args.output_root:
        argv += ["--output-root", str(root)]
    if getattr(args, "allow_dirty", False):
        argv.append("--allow-dirty")
    if getattr(args, "episodes", None):
        argv += ["--episodes", *map(str, args.episodes)]
    if getattr(args, "seeds", None):
        argv += ["--seeds", *map(str, args.seeds)]
    return argv


def annotate_run_json(path, cfgs, check, recorder, host=None):
    """Thêm khối b1_r5 (quyết định SV, deviations, sha256 config, kiểm K, tệp null, máy chạy) vào run.json của phần vừa chạy."""
    spec = cfgs["d1"]["b1_r5"]

    def change(payload):
        block = payload.get("b1_r5", {})
        block.update(sv_decisions=spec["sv_decisions"], deviations=spec["deviations"], config_sha256=config_sha(cfgs), k_check=check, null_file=recorder.path.name, null_config=cfgs["d1"]["null_g"], updated_utc=now())
        block["null_seconds_by_session"] = {**block.get("null_seconds_by_session", {}), payload["sessions"][-1]["session_id"]: round(recorder.seconds, 1)}
        if host is not None:
            block["host"] = host
        payload["b1_r5"] = block
    run_p6_vc.update_run(path, change)


# --- Máy chạy, shard, chọn đơn vị, bảo vệ bộ nhớ ---
GATED_PACKAGES = ["numpy", "pandas", "pyarrow", "scipy", "networkx", "igraph", "leidenalg", "psutil", "time-aware-collaboration"]


def host_label(args):
    """Nhãn máy (tên thư mục shard đã gộp, tên crosscheck_<nhãn>.json): --host-label, KLTN_HOST_LABEL hoặc tên máy."""
    label = getattr(args, "host_label", None) or __import__("os").environ.get("KLTN_HOST_LABEL") or platform.node()
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", label):
        raise SystemExit(f"Nhãn máy {label!r} chỉ được gồm chữ, số, _ . -")
    return label


def host_info(cfgs, label):
    """Thông tin máy ghi vào run.json/shard.json: tên, CPU, RAM, Python, phiên bản gói, thư mục dữ liệu đã dùng. hostname = nhãn máy; thư mục qua repo_path (NH40)."""
    import os
    from importlib import metadata
    import psutil
    memory, extra = psutil.virtual_memory(), os.environ.get("KLTN_EXTRA_INPUT_DIR")
    versions = {}
    for name in GATED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return dict(label=label, hostname=label, platform=platform.platform(), processor=platform.processor(), python=sys.version.split()[0], cpu_logical=os.cpu_count(), cpu_physical=psutil.cpu_count(logical=False), ram_total_mb=round(memory.total / 2**20), ram_available_mb=round(memory.available / 2**20), packages=versions, seckin_dir=repo_path(run_p6_vc.seckin_dir(cfgs["paths"])), extra_input_dir=repo_path(extra) if extra else None, pythonhashseed=os.environ.get("PYTHONHASHSEED"))


def shard_root(path):
    root = Path(path).resolve()
    if root == ROOT or ROOT / "reports" in [root, *root.parents]:
        raise SystemExit("--shard-dir phải nằm ngoài reports/ (kết quả vào reports/T9c/B1 chỉ qua merge).")
    return root


def q25_marks(cfgs):
    """{(giao thức, đợt): eligible} ở q = 25% theo mốc đã commit (reports/T9c/VC/results_Russia_5.csv), không đọc dữ liệu thô."""
    ref = pd.read_csv(ROOT / cfgs["d1"]["b1_r5"]["marks_reference"], dtype=str, keep_default_na=False)
    ref = ref.loc[ref["checkpoint_type"].eq("io_pct") & ref["q"].eq("0.25")]
    return {(protocol, int(episode)): part["eligible"].iloc[0] == "True" for (protocol, episode), part in ref.groupby(["protocol", "episode"])}


def parse_units(path):
    """Tệp plan/đơn vị: mỗi dòng '<GOC|VC> <đợt> <seed|-> [khóa=giá trị ...]', '#' là chú thích. Gộp seed theo (giao thức, đợt), giữ thứ tự xuất hiện."""
    items = {}
    for number, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        protocol, episode, seed, *extra = line.split()
        info = dict(part.split("=", 1) for part in extra)
        item = items.setdefault((protocol, int(episode)), dict(protocol=protocol, episode=int(episode), seeds=[], mem_mb=None, p50_h=None, p90_h=None))
        if seed != "-":
            if int(seed) in item["seeds"]:
                raise ValueError(f"{path}:{number}: đơn vị trùng {protocol} {episode} {seed}.")
            item["seeds"].append(int(seed))
        for key in ("mem_mb", "p50_h", "p90_h"):
            if key in info:
                item[key] = max(float(info[key]), item[key] or 0.0) if key == "mem_mb" else (item[key] or 0.0) + float(info[key])
    return list(items.values())


def selection(args, cfgs):
    """Đơn vị cần chạy: --units <tệp> hoặc --protocol [--episodes] [--seeds]; kiểm giao thức, đợt q = 25% và seed thuộc config."""
    marks, seeds = q25_marks(cfgs), cfgs["d1"]["b1_r5"]["leiden_seeds"]
    if args.units:
        items = parse_units(args.units)
    else:
        if not args.protocol:
            raise SystemExit("Cần --units hoặc --protocol.")
        episodes = args.episodes or sorted(episode for protocol, episode in marks if protocol == args.protocol and episode not in (getattr(args, "exclude_episodes", None) or []))
        items = [dict(protocol=args.protocol, episode=int(episode), seeds=list(args.seeds or seeds), mem_mb=None, p50_h=None, p90_h=None) for episode in episodes]
    for item in items:
        key = (item["protocol"], item["episode"])
        if item["protocol"] not in PART or key not in marks:
            raise SystemExit(f"Đơn vị ngoài phạm vi B1-R5 (q = 25%, Russia_5): {key}.")
        if not set(item["seeds"]) <= set(seeds):
            raise SystemExit(f"Seed {item['seeds']} của {key} không thuộc {seeds}.")
        item["eligible"] = marks[key]
        if item["eligible"] and not item["seeds"]:
            raise SystemExit(f"Đợt eligible {key} cần ít nhất một seed.")
    return items


def memory_model(cfgs):
    """Mô hình bộ nhớ đã chốt (d1.json b1_r5.memory_model): đỉnh ≈ base_mb + bytes_per_pair × số cặp + bytes_per_edge × số cạnh duy nhất."""
    model = cfgs["d1"]["b1_r5"].get("memory_model")
    if not model or model.get("bytes_per_pair") is None:
        raise SystemExit("Chưa chốt b1_r5.memory_model trong configs/t9c_b1/d1.json.")
    return model


def expected_memory_mb(cfgs, items):
    """Bộ nhớ đỉnh dự kiến mỗi (giao thức, đợt): lấy mem_mb của plan nếu có, ngược lại từ pair_counts (configs/t9c_b1) và memory_model."""
    model = memory_model(cfgs)
    counts = pair_counts(cfgs)
    out = {}
    for item in items:
        key = (item["protocol"], item["episode"])
        if item["mem_mb"] is not None:
            out[key] = float(item["mem_mb"])
        elif not item["eligible"]:
            out[key] = float(model["base_mb"])
        else:
            out[key] = float(model["base_mb"] + (model["bytes_per_pair"] * counts[key] + model.get("bytes_per_edge", 0) * edge_counts(cfgs)[key]) / 2**20)
    return out


def pair_counts(cfgs):
    """{(giao thức, đợt): số cặp} từ tệp đếm đã chốt (b1_r5.pair_counts, sinh bằng estimate --count-pairs)."""
    path = ROOT / cfgs["d1"]["b1_r5"]["pair_counts"]
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    return {(row["protocol"], int(row["episode"])): int(row["pairs"]) for row in rows if row["campaign"] == cfgs["d1"]["b1_r5"]["campaign"]}


def edge_counts(cfgs):
    """{(giao thức, đợt): số cạnh duy nhất} từ pair_counts.json."""
    rows = json.loads((ROOT / cfgs["d1"]["b1_r5"]["pair_counts"]).read_text(encoding="utf-8"))["rows"]
    return {(row["protocol"], int(row["episode"])): int(row["edges"]) for row in rows if row["campaign"] == cfgs["d1"]["b1_r5"]["campaign"]}


def update_shard_json(shard, cfgs, state, label, smoke, entry=None):
    """shard.json ở gốc shard: nhãn, máy, commit, tag, config_hash, smoke; danh sách lượt chạy. Từ chối khi khác commit, config_hash, nhãn hoặc chế độ."""
    path = shard / "shard.json"
    payload = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else dict(label=label, commit=state["commit"], tags=state["tags"], code_dirty=state["code_dirty"], config_hash=digest(cfgs), smoke=bool(smoke), created_utc=now(), host=host_info(cfgs, label), invocations=[])
    mismatch = [key for key, value in (("label", label), ("commit", state["commit"]), ("config_hash", digest(cfgs)), ("smoke", bool(smoke))) if payload[key] != value]
    if mismatch:
        raise SystemExit(f"TỪ CHỐI: {path} khác {mismatch} của lượt này; dùng shard mới.")
    payload["code_dirty"] = bool(payload["code_dirty"] or state["code_dirty"])
    if entry is not None:
        payload["invocations"].append(entry)
    shard.mkdir(parents=True, exist_ok=True)
    run_p6_vc.write_json_atomic(path, payload)
    return payload


def cmd_run(args):
    """Chạy các đơn vị đã chọn vào --shard-dir (ngoài reports/), mỗi (giao thức, đợt) một lượt run_p6_vc --resume; bảo vệ bộ nhớ trước mỗi lượt."""
    import psutil
    cfgs = load_cfgs()
    check = check_config(cfgs)
    shard = shard_root(args.shard_dir)
    state = run_p6_vc.git_state() if args.smoke else official_guard(cfgs)
    label = host_label(args)
    items = selection(args, cfgs)
    expected = expected_memory_mb(cfgs, items)
    fraction = cfgs["d1"]["b1_r5"]["limits"]["memory_share_of_available"]
    update_shard_json(shard, cfgs, state, label, args.smoke)
    host = host_info(cfgs, label)
    recorder = NullRecorder(shard / cfgs["d1"]["b1_r5"]["null_file"], cfgs, digest(cfgs))
    total = perf_counter()
    for item in items:
        key = (item["protocol"], item["episode"])
        available = psutil.virtual_memory().available / 2**20
        if expected[key] > fraction * available and not args.no_memory_guard:
            raise SystemExit(f"BẢO VỆ BỘ NHỚ: {key} dự kiến {expected[key]:.0f} MB > {fraction:.0%} RAM trống ({available:.0f} MB). Dừng trước khi ghép cặp.")
        argv = ["--campaigns", cfgs["d1"]["b1_r5"]["campaign"], "--config-dir", CONFIG_DIR, "--only", PART[item["protocol"]], "--output-root", str(shard), "--resume", "--episodes", str(item["episode"]), "--seeds", *map(str, item["seeds"] or cfgs["d1"]["b1_r5"]["leiden_seeds"])]
        if args.smoke:
            argv.append("--allow-dirty")
        started, clock, before = now(), perf_counter(), recorder.seconds
        status = "error"
        try:
            run_p6_vc.main(argv, partition_fn=recorder)
            status = "finished"
        finally:
            seconds = perf_counter() - clock
            update_shard_json(shard, cfgs, state, label, args.smoke, dict(protocol=item["protocol"], episode=item["episode"], seeds=item["seeds"], eligible=item["eligible"], started_utc=started, ended_utc=now(), seconds=round(seconds, 1), null_seconds=round(recorder.seconds - before, 1), expected_mem_mb=round(expected[key]), available_ram_mb_before=round(available), peak_memory_mb_process=run_p6_vc.peak_memory_mb(), expected_p50_h=item["p50_h"], expected_p90_h=item["p90_h"], status=status))
        annotate_run_json(shard / PART[item["protocol"]] / "run.json", cfgs, check, recorder, host)
        planned = "" if item["p50_h"] is None else f" (dự kiến p50 {item['p50_h']:.2f} h, p90 {item['p90_h']:.2f} h)"
        print(f"[B1-R5] {item['protocol']} đợt {item['episode']} seed {item['seeds'] or '-'}: thật {seconds / 3600:.2f} h{planned}; bộ nhớ dự kiến {expected[key]:.0f} MB, đỉnh tiến trình {run_p6_vc.peak_memory_mb()} MB.", flush=True)
    print(f"[B1-R5] xong {len(items)} lượt, {(perf_counter() - total) / 3600:.2f} h.", flush=True)


# --- crosscheck giữa các máy ---
CROSS_FIELDS_EXACT = ["n_rows_D_tau", "pairs_by_layer", "edges_by_layer", "edges_sha256_by_layer", "beta_by_layer", "n_clusters", "n_clusters_ge2"]
CROSS_FIELDS_TOL = ["f1_star", "G"]


def edges_sha256(graph, nodes):
    """sha256 của danh sách cạnh đã sắp theo mã nội bộ (vị trí của tài khoản trong nodes đã sắp): mảng int64 (i, j) rồi float64 trọng số. Không chứa ID."""
    index = {node: i for i, node in enumerate(nodes)}
    rows = sorted((min(index[u], index[v]), max(index[u], index[v]), float(w)) for u, v, w in graph.edges(data="weight"))
    pairs = np.array([(i, j) for i, j, _ in rows], dtype=np.int64).reshape(-1, 2)
    weights = np.array([w for *_, w in rows], dtype=np.float64)
    return __import__("hashlib").sha256(pairs.tobytes() + weights.tobytes()).hexdigest()


def crosscheck_unit(protocol, source, mark, cfgs, campaign, seed):
    """Một đơn vị B1-chuẩn đúng như b1_partitions (ghép cặp, β, đồ thị, Leiden), trả số tổng hợp + thời gian từng phần + bộ nhớ đỉnh."""
    from src.eval.protocol_v3 import f1_floor, normalized_gain
    from src.eval.t7_checkpoints import build_b1_graphs, checkpoint_pairs, leiden_multiplex
    t7 = cfgs["t7"]
    clock = perf_counter()
    events, layers, n_rows = mark_events(protocol, source, mark, cfgs, campaign)
    history, current = observe(source, mark["tau"], mark["episode"])
    nodes = sorted(history["accountid"].unique())
    population, truth = set(current["accountid"]), set(current.loc[~current["is_control"], "accountid"])
    del history
    events_s = perf_counter() - clock
    with PeakSampler() as sampler:
        clock = perf_counter()
        pairs = checkpoint_pairs(events, layers, mark["tau"])
        pairs_s = perf_counter() - clock
        counts = {layer: len(frame) for layer, frame in pairs.items()}
        clock = perf_counter()
        graphs, info = build_b1_graphs(pairs, nodes, True, mark["tau"], tuple(t7["beta_bounds"]), t7["community_seeds"][0], t7["edge_tolerance"], t7["brent_xatol"])
        graphs_s = perf_counter() - clock
        del pairs
        clock = perf_counter()
        partition = leiden_multiplex(graphs, nodes, seed, [info[layer]["edges_author"] for layer in layers])
        leiden_s = perf_counter() - clock
    metrics = partition_metrics(partition, population, truth)
    n_io = len(truth & population)
    out = dict(protocol=protocol, episode=int(mark["episode"]), seed=int(seed), n_rows_D_tau=int(n_rows), pairs_by_layer=counts, pairs=int(sum(counts.values())), edges_by_layer={layer: graph.number_of_edges() for layer, graph in zip(layers, graphs)}, edges_sha256_by_layer={layer: edges_sha256(graph, nodes) for layer, graph in zip(layers, graphs)}, beta_by_layer={layer: repr(float(info[layer]["beta"])) for layer in layers}, n_clusters=len(partition), n_clusters_ge2=int(metrics["n_clusters_ge2"]), f1_star=float(metrics["f1_star"]), G=float(normalized_gain(metrics["f1_star"], f1_floor(n_io, len(population) - n_io))))
    out["timing"] = dict(events_s=round(events_s, 2), pairs_s=round(pairs_s, 2), graphs_s=round(graphs_s, 2), leiden_s=round(leiden_s, 2), total_s=round(events_s + pairs_s + graphs_s + leiden_s, 2), rss_before_mb=round(sampler.before / 2**20), peak_mb=round(sampler.peak / 2**20), bytes_per_pair=round((sampler.peak - sampler.before) / max(out["pairs"], 1), 1))
    return out


def crosscheck_compute(cfgs, units):
    """Tính các đơn vị crosscheck trên máy hiện tại (một lần nạp dữ liệu); thời gian nạp ghi vào load_s."""
    spec = cfgs["d1"]["b1_r5"]
    campaign = spec["campaign"]
    clock = perf_counter()
    stream, daily, episodes, checkpoints, rules = run_p6_vc.load_campaign(campaign, cfgs["paths"], cfgs["t7"])
    goc = io_marks(checkpoints, [spec["q"]])
    capped = vc_stream(stream, daily, episodes, cfgs["vc"]["k_c"][campaign], rules, cfgs["t7"]["control_min"])
    sources = {"GOC": (stream, goc), "VC": (capped, vc_marks(capped, episodes, rules, [spec["q"]], goc, []))}
    load_s = perf_counter() - clock
    out = []
    for protocol, episode, seed in units:
        source, marks = sources[protocol]
        mark = marks.loc[marks["episode"].eq(episode)].iloc[0].to_dict()
        if not bool(mark["eligible"]):
            raise AssertionError(f"Đơn vị crosscheck {protocol} {episode} không eligible.")
        out.append(crosscheck_unit(protocol, source, mark, cfgs, campaign, seed))
        gc.collect()
    return dict(load_s=round(load_s, 1), units=out)


def crosscheck_compare(ref, got, tolerance):
    """So từng đơn vị: trường đếm/hash/β trùng tuyệt đối, F1*, G sai số ≤ tolerance. Trả (passed, chi tiết)."""
    detail, passed = [], True
    mine = {(u["protocol"], u["episode"], u["seed"]): u for u in got["units"]}
    for unit in ref["units"]:
        key = (unit["protocol"], unit["episode"], unit["seed"])
        other = mine.get(key)
        if other is None:
            detail.append(dict(unit=list(key), missing=True))
            passed = False
            continue
        diffs = [field for field in CROSS_FIELDS_EXACT if unit[field] != other[field]]
        diffs += [field for field in CROSS_FIELDS_TOL if not abs(unit[field] - other[field]) <= tolerance]
        passed = passed and not diffs
        detail.append(dict(unit=list(key), fields_diff=diffs, runtime_ratio=round(other["timing"]["total_s"] / max(unit["timing"]["total_s"], 1e-9), 3)))
    return passed, detail


def crosscheck_path():
    return ROOT / "tests" / "fixtures" / "b1r5_crosshost_ref.json"


def cmd_crosscheck(args):
    """--write-ref: tính tham chiếu trên local (trước tag) vào tests/fixtures/b1r5_crosshost_ref.json. Không có: tính lại trên máy này vào --shard-dir, so với tham chiếu, ghi crosscheck_<nhãn>.json; lệch thì thoát mã 1."""
    cfgs = load_cfgs()
    check_config(cfgs)
    spec = cfgs["d1"]["b1_r5"]
    units = [tuple(unit) for unit in spec["crosscheck"]["units"]]
    label = host_label(args)
    if args.write_ref:
        result = crosscheck_compute(cfgs, units)
        payload = dict(note="Tham chiếu crosscheck B1-R5: chỉ số tổng hợp (số cặp, sha256 danh sách cạnh theo mã nội bộ, β, số cụm, F1*, G, thời gian, bộ nhớ); không accountid.", created_utc=now(), commit_base=run_p6_vc.git_state()["commit"], host=host_info(cfgs, label), config_hash=digest(cfgs), **result)
        crosscheck_path().parent.mkdir(parents=True, exist_ok=True)
        crosscheck_path().write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"[B1-R5] ghi {crosscheck_path().relative_to(ROOT)} ({len(units)} đơn vị).", flush=True)
        return
    shard = shard_root(args.shard_dir)
    state = run_p6_vc.git_state() if args.smoke else official_guard(cfgs)
    ref = json.loads(crosscheck_path().read_text(encoding="utf-8"))
    got = crosscheck_compute(cfgs, units)
    passed, detail = crosscheck_compare(ref, got, spec["crosscheck"]["tolerance"])
    speed = sum(u["timing"]["total_s"] for u in got["units"]) / max(sum(u["timing"]["total_s"] for u in ref["units"]), 1e-9)
    payload = dict(label=label, passed=bool(passed), speed_factor_vs_ref=round(speed, 3), commit=state["commit"], tags=state["tags"], code_dirty=state["code_dirty"], smoke=bool(args.smoke), config_hash=digest(cfgs), ref_sha256=file_sha256(crosscheck_path()), host=host_info(cfgs, label), detail=detail, created_utc=now(), **got)
    shard.mkdir(parents=True, exist_ok=True)
    out = shard / f"crosscheck_{label}.json"
    run_p6_vc.write_json_atomic(out, payload)
    print(f"[B1-R5] crosscheck {label}: {'ĐẠT' if passed else 'LỆCH'}; hệ số thời gian so với local {speed:.2f}; {out}", flush=True)
    for item in detail:
        print(f"  {item}", flush=True)
    if not passed:
        raise SystemExit(1)


# --- merge ---
def merge_shard(source, dest, cfgs, state, ids, label=None):
    """Gộp một shard (đã chạy chính thức) vào dest (reports/T9c/B1): kiểm tag, commit, config_hash, crosscheck đạt, không trùng khóa, không accountid; rồi ghi.

    Ghi: dòng vào {P6,VC}/results_<c>.csv và r5_null_g.csv (thêm, không ghi đè), chép shard.json, crosscheck, run.json, run.log vào shards/<nhãn>/.
    """
    import shutil
    from src.eval.p6_variants import COLUMNS
    spec = cfgs["d1"]["b1_r5"]
    source = Path(source)
    shard = json.loads((source / "shard.json").read_text(encoding="utf-8"))
    label = label or shard["label"]
    problems = []
    if shard.get("smoke") or shard.get("code_dirty"):
        problems.append("shard chạy khói hoặc code_dirty")
    if shard["commit"] != state["commit"] or not any(tag.startswith(spec["tag"]) for tag in shard["tags"]):
        problems.append(f"khác commit/tag (shard {shard['commit'][:10]} {shard['tags']}, HEAD {str(state['commit'])[:10]})")
    if shard["config_hash"] != digest(cfgs):
        problems.append("khác config_hash")
    cross = source / f"crosscheck_{shard['label']}.json"
    if not cross.is_file():
        problems.append(f"thiếu {cross.name}")
    else:
        result = json.loads(cross.read_text(encoding="utf-8"))
        if not result.get("passed") or result.get("commit") != shard["commit"] or result.get("smoke"):
            problems.append("crosscheck chưa đạt hoặc khác commit")
    for part in PART.values():
        run_path = source / part / "run.json"
        if run_path.is_file():
            run = json.loads(run_path.read_text(encoding="utf-8"))
            if run["commit"] != shard["commit"] or run["code_dirty"] or run["config_hash"] != shard["config_hash"]:
                problems.append(f"{part}/run.json khác commit/config_hash hoặc code_dirty")
    hits, bad = scan_identifiers(source, ids)
    if hits or bad:
        problems.append(f"có định danh tài khoản ({sorted(hits)}, {bad})")
    if (dest / "shards" / label).exists():
        problems.append(f"đã gộp shard {label}")
    new = {}
    for name, columns, key_fn in [*((f"{part}/results_{spec['campaign']}.csv", COLUMNS, unit_key_row) for part in PART.values()), (spec["null_file"], NULL_COLUMNS, null_key)]:
        path = source / name
        if not path.is_file():
            continue
        rows = pd.read_csv(path, dtype=str, keep_default_na=False)
        if list(rows.columns) != list(columns):
            problems.append(f"{name} sai cột")
            continue
        keys = [key_fn(row) for row in rows.to_dict("records")]
        existing = read_shard(dest / name, columns, key_fn, repair=False) if (dest / name).is_file() else set()
        if len(set(keys)) != len(keys) or existing & set(keys):
            problems.append(f"{name} trùng khóa ({len(keys) - len(set(keys))} trong shard, {len(existing & set(keys))} với tập đã gộp)")
        if name != spec["null_file"] and (rows["config_hash"] != digest(cfgs)).any():
            problems.append(f"{name} có config_hash khác")
        new[name] = path
    if problems:
        raise SystemExit("TỪ CHỐI merge: " + "; ".join(problems) + ".")
    for name, path in new.items():
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = path.read_bytes().splitlines(keepends=True)
        with target.open("ab") as handle:
            handle.writelines(lines if not target.is_file() or target.stat().st_size == 0 else lines[1:])
            handle.flush()
            __import__("os").fsync(handle.fileno())
    keep = dest / "shards" / label
    keep.mkdir(parents=True)
    for name in ["shard.json", cross.name, *(f"{part}/{file}" for part in PART.values() for file in ("run.json", "run.log"))]:
        if (source / name).is_file():
            (keep / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / name, keep / name)
    return dict(label=label, files=sorted(new), n_rows={name: len(pd.read_csv(path)) for name, path in new.items()})


def unit_key_row(row):
    from src.eval.p6_variants import unit_key
    return unit_key(row)


def cmd_merge(args):
    cfgs = load_cfgs()
    check_config(cfgs)
    state = official_guard(cfgs)
    dest = ROOT / cfgs["d1"]["b1_r5"]["output_root"]
    ids, _ = account_ids(cfgs)
    info = merge_shard(Path(args.source), dest, cfgs, state, ids, args.label)
    print(f"[B1-R5] đã gộp {info}", flush=True)


# --- Tương đương của phương án 2 trên dữ liệu thật ---
def equivalence_path():
    return ROOT / "tests" / "fixtures" / "b1r5_equivalence.json"


def compare_paths(events, layers, tau, nodes, population, truth, t7, seed=42):
    """Một mốc, hai đường dựng B1-chuẩn từ cùng sự kiện: bảng cặp (phương án 2 đã duyệt: prepare_action_pairs, groupby) và EdgePairs (checkpoint_pairs, cộng theo khối).

    So: bảng cặp (cạnh, dãy dd/w0 trong cạnh), β mỗi lớp, trọng số cạnh (max |Δ|, trùng bit), phân hoạch Leiden seed, F1*. Trả dict cờ + độ lệch và f1 của đường EdgePairs.
    """
    from src.eval.t7_checkpoints import build_b1_graphs, checkpoint_pairs, leiden_multiplex
    from src.graph.time_aware import prepare_action_pairs
    args = (nodes, True, tau, tuple(t7["beta_bounds"]), t7["community_seeds"][0], t7["edge_tolerance"], t7["brent_xatol"])
    new = checkpoint_pairs(events, layers, tau)
    old = {layer: prepare_action_pairs(events, layer, keep_zero=True, with_time=True) for layer in layers}
    pairs_ok = all(new[layer].matches_frame(old[layer]) for layer in layers)
    total = int(sum(len(frame) for frame in old.values()))
    graphs_old, info_old = build_b1_graphs(old, *args)
    del old
    gc.collect()
    graphs_new, info_new = build_b1_graphs(new, *args)
    del new
    betas_ok = all(repr(info_old[layer]["beta"]) == repr(info_new[layer]["beta"]) for layer in layers)
    max_dw, bitwise, edges_ok = 0.0, True, True
    for a, b in zip(graphs_old, graphs_new, strict=True):
        ea, eb = list(a.edges(data="weight")), list(b.edges(data="weight"))
        edges_ok = edges_ok and [(u, v) for u, v, _ in ea] == [(u, v) for u, v, _ in eb] and list(a.nodes) == list(b.nodes)
        if edges_ok and ea:
            wa, wb = np.array([w for *_, w in ea]), np.array([w for *_, w in eb])
            max_dw = max(max_dw, float(np.abs(wa - wb).max()))
            bitwise = bitwise and bool(np.array_equal(wa, wb))
    weights = [info_new[layer]["edges_author"] for layer in layers]
    part_old = leiden_multiplex(graphs_old, nodes, seed, [info_old[layer]["edges_author"] for layer in layers])
    part_new = leiden_multiplex(graphs_new, nodes, seed, weights)
    f1_old, f1_new = partition_metrics(part_old, population, truth)["f1_star"], partition_metrics(part_new, population, truth)["f1_star"]
    return dict(pairs=total, pairs_equal=bool(pairs_ok), betas_equal=bool(betas_ok), edges_equal=bool(edges_ok), weights_max_abs_diff=max_dw, weights_bitwise=bool(bitwise and edges_ok), partition_equal=part_old == part_new, f1_equal_paths=bool(f1_old == f1_new)), float(f1_new)


def cmd_equivalence(args):
    """Điều kiện 8 (Review-2026-12-07 §6.2) trên dữ liệu thật, 37 mốc: so đường EdgePairs với đường bảng cặp đã duyệt (compare_paths, seed 42); Catalonia, Iran_5 (mọi mốc P6 main q = 25% eligible) còn so F1* với reports/P6/results_<c>.csv (1e-12); Russia_5 GOC/VC theo --russia-episodes. Ghi tests/fixtures/b1r5_equivalence.json (cờ và độ lệch, không giá trị F1*, không ID)."""
    from src.eval.seckin_protocol import build_events, prepare_variant
    rows, tolerance = [], 1e-12
    paths, t7, p6, vc = run_p6_vc.load_all()
    for campaign in args.campaigns:
        stream, _, _, checkpoints, _ = run_p6_vc.load_campaign(campaign, paths, t7)
        committed = read_results(ROOT / p6["output_dir"], f"results_{campaign}.csv")
        committed = committed.loc[committed["protocol"].eq("P6") & committed["variant"].eq("main") & np.isclose(committed["q"].astype(float), 0.25) & committed["seed"].eq(42)].set_index("episode")
        for mark in io_marks(checkpoints, [0.25]).to_dict("records"):
            if not bool(mark["eligible"]):
                continue
            history, current = observe(stream, mark["tau"], mark["episode"])
            posts, layers = prepare_variant(history, current, "main", int(p6["cap_k_p6"][campaign]), 42)
            nodes = sorted(history["accountid"].unique())
            population, truth = set(current["accountid"]), set(current.loc[~current["is_control"], "accountid"])
            result, f1 = compare_paths(build_events(posts, layers), tuple(layers), mark["tau"], nodes, population, truth, t7)
            del history, current, posts
            diff = abs(f1 - float(committed.loc[mark["episode"], "f1_star"]))
            rows.append(dict(campaign=campaign, protocol="GOC", episode=int(mark["episode"]), **result, f1_abs_diff_committed=diff, f1_equal_committed=bool(diff <= tolerance)))
            print(json.dumps(rows[-1]), flush=True)
            gc.collect()
        del stream
        gc.collect()
    cfgs = load_cfgs()
    if args.russia_episodes:
        spec = cfgs["d1"]["b1_r5"]
        stream, daily, episodes, checkpoints, rules = run_p6_vc.load_campaign(spec["campaign"], cfgs["paths"], cfgs["t7"])
        goc = io_marks(checkpoints, [spec["q"]])
        capped = vc_stream(stream, daily, episodes, cfgs["vc"]["k_c"][spec["campaign"]], rules, cfgs["t7"]["control_min"])
        sources = {"GOC": (stream, goc), "VC": (capped, vc_marks(capped, episodes, rules, [spec["q"]], goc, []))}
        for protocol, wanted in args.russia_episodes.items():
            source, marks = sources[protocol]
            for mark in marks.loc[marks["episode"].isin(wanted)].to_dict("records"):
                events, layers, _ = mark_events(protocol, source, mark, cfgs, spec["campaign"])
                history, current = observe(source, mark["tau"], mark["episode"])
                nodes = sorted(history["accountid"].unique())
                population, truth = set(current["accountid"]), set(current.loc[~current["is_control"], "accountid"])
                del history
                result, _ = compare_paths(events, layers, mark["tau"], nodes, population, truth, cfgs["t7"])
                rows.append(dict(campaign=spec["campaign"], protocol=protocol, episode=int(mark["episode"]), **result, f1_abs_diff_committed=None, f1_equal_committed=None))
                print(json.dumps(rows[-1]), flush=True)
                del events
                gc.collect()
    flags = ["pairs_equal", "betas_equal", "edges_equal", "partition_equal", "f1_equal_paths"]
    passed = all(all(r[f] for f in flags) for r in rows) and all(r["weights_max_abs_diff"] <= 1e-9 for r in rows) and all(r["f1_equal_committed"] in (True, None) for r in rows)
    payload = dict(note="Điều kiện 8 (Review-2026-12-07 §6.2): ở mỗi mốc, B1-chuẩn seed 42 dựng hai lần từ cùng sự kiện — bảng cặp (phương án 2 đã duyệt) và EdgePairs (cặp gom theo cạnh, int32, trọng số float64 cộng bù Kahan theo khối) — so bảng cặp, β, trọng số cạnh (max |Δ|, trùng bit), phân hoạch, F1*; Catalonia, Iran_5 so thêm F1* với reports/P6/results_<c>.csv. Chỉ cờ và độ lệch; không ID, không giá trị F1*.", created_utc=now(), commit_base=run_p6_vc.git_state()["commit"], tolerance_committed=tolerance, tolerance_weights=1e-9, passed=bool(passed), all_weights_bitwise=all(r["weights_bitwise"] for r in rows), rows=rows)
    equivalence_path().parent.mkdir(parents=True, exist_ok=True)
    equivalence_path().write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[B1-R5] equivalence: {'ĐẠT' if passed else 'LỆCH'} ({len(rows)} mốc; trọng số trùng bit: {payload['all_weights_bitwise']}) → {equivalence_path().relative_to(ROOT)}", flush=True)
    if not passed:
        raise SystemExit(1)


# --- Kaggle (Review-2026-12-07 §6.2): xem khối cuối tệp ---


# --- estimate ---
def mark_x(cfgs):
    """Số hành động D(tau) (như step_estimate của T9c) ở các mốc q = 25% eligible: GOC trên luồng gốc, VC trên luồng đã cap tại tau_vc."""
    paths, t7, vc, spec = cfgs["paths"], cfgs["t7"], cfgs["vc"], cfgs["d1"]["b1_r5"]
    campaign = spec["campaign"]
    stream, daily, episodes, checkpoints, rules = run_p6_vc.load_campaign(campaign, paths, t7)
    goc = io_marks(checkpoints, [spec["q"]])
    capped = vc_stream(stream, daily, episodes, vc["k_c"][campaign], rules, t7["control_min"])
    vcm = vc_marks(capped, episodes, rules, [spec["q"]], goc, [])
    out = {"GOC": goc.assign(x=actions_until(stream, goc["tau"])), "VC": vcm.assign(x=actions_until(capped, vcm["tau"]))}
    del stream, daily, capped
    gc.collect()
    return {protocol: frame.loc[frame["eligible"].astype(bool), ["episode", "x"]].astype(int).reset_index(drop=True) for protocol, frame in out.items()}


def fit_row(protocol):
    """Hàm khớp runtime của T9c (reports/T9c/runtime_estimate.csv): P6 main cho GOC, VC B1_chuan cho VC, dòng Russia_5 q = 0,25."""
    table = pd.read_csv(ROOT / "reports" / "T9c" / "runtime_estimate.csv")
    kind, unit = ("P6", "main") if protocol == "GOC" else ("VC", "B1_chuan")
    row = table.loc[table["campaign"].eq("Russia_5") & np.isclose(table["q"], 0.25) & table["kind"].eq(kind) & table["unit"].eq(unit)]
    if len(row) != 1:
        raise AssertionError(f"Thiếu hàm khớp {kind} {unit} trong runtime_estimate.csv.")
    return row.iloc[0][["a", "b", "resid_p10", "resid_p90", "hours", "hours_p10", "hours_p90"]].astype(float).to_dict()


def count_pairs(events, layers):
    """Số dòng find_next_action_pairs(keep_zero=True) sinh ra mỗi lớp, không dựng bảng cặp.

    Trong một (lớp, nội dung), hành động nguồn x của s ghép với t ≠ s khi x < max(t) nếu s < t, x ≤ max(t) nếu s > t (searchsorted side right/left của time_aware.py). Nên số cặp của x = #{t: max(t) > x} − [max(s) > x] + #{t < s: max(t) = x}; thứ tự ID như so sánh Python của ID gốc.
    """
    out = {}
    for layer in layers:
        part = events.loc[events["action_type"].eq(layer), ["content_id", "user_id", "timestamp"]]
        if part.empty:
            out[layer] = 0
            continue
        rank = {user: index for index, user in enumerate(sorted(pd.unique(part["user_id"])))}
        frame = pd.DataFrame(dict(g=pd.factorize(part["content_id"])[0].astype(np.int64), r=part["user_id"].map(rank).to_numpy(dtype=np.int64), x=part["timestamp"].to_numpy(dtype=np.int64)))
        frame["x"] -= frame["x"].min()
        span = int(frame["x"].max()) + 2
        if int(frame["g"].max() + 1) * span >= 2**62 or len(rank) >= 2**21:
            raise OverflowError("Khóa đếm cặp vượt int64.")
        users = frame.groupby(["g", "r"], sort=False)["x"].max().rename("m").reset_index()
        ukey = np.sort(users["g"].to_numpy() * span + users["m"].to_numpy())
        end = np.searchsorted(ukey, (frame["g"].to_numpy() + 1) * span, side="left")
        above = end - np.searchsorted(ukey, frame["g"].to_numpy() * span + frame["x"].to_numpy(), side="right")
        own = frame.merge(users, on=["g", "r"], how="left", validate="many_to_one")["m"].to_numpy()
        above -= (own > frame["x"].to_numpy()).astype(np.int64)
        tie_code, tie_index = pd.factorize(pd.MultiIndex.from_arrays([users["g"], users["m"]]))
        tkey = np.sort(tie_code.astype(np.int64) * 2**21 + users["r"].to_numpy())
        lookup = pd.Series(np.arange(len(tie_index)), index=tie_index)
        event_code = lookup.reindex(pd.MultiIndex.from_arrays([frame["g"], frame["x"]])).to_numpy()
        has = ~np.isnan(event_code)
        code = event_code[has].astype(np.int64)
        ties = np.searchsorted(tkey, code * 2**21 + frame["r"].to_numpy()[has], side="left") - np.searchsorted(tkey, code * 2**21, side="left")
        out[layer] = int(above.sum() + ties.sum())
    return out


def count_edges(events, layers, flush=20_000_000):
    """Số cạnh duy nhất mỗi lớp (= số cặp tài khoản khác nhau cùng có hành động với một nội dung: mọi cặp như vậy có ≥ 1 lần ghép, vì min(s) ≥ max(t) và min(t) > max(s) không thể cùng đúng). Gom khóa theo khối, không dựng đồ thị."""
    out = {}
    for layer in layers:
        part = events.loc[events["action_type"].eq(layer), ["content_id", "user_id"]].drop_duplicates()
        if part.empty:
            out[layer] = 0
            continue
        rank = {user: index for index, user in enumerate(sorted(pd.unique(part["user_id"])))}
        n = np.int64(len(rank))
        frame = pd.DataFrame(dict(g=pd.factorize(part["content_id"])[0], r=part["user_id"].map(rank).to_numpy(dtype=np.int64))).sort_values(["g", "r"], kind="stable")
        groups = np.split(frame["r"].to_numpy(), np.flatnonzero(np.diff(frame["g"].to_numpy())) + 1)
        seen, pending, size = np.empty(0, dtype=np.int64), [], 0
        for users in groups:
            if len(users) < 2:
                continue
            i, j = np.triu_indices(len(users), 1)
            pending.append(users[i] * n + users[j])
            size += len(i)
            if size >= flush:
                seen = np.unique(np.concatenate([seen, *pending]))
                pending, size = [], 0
        seen = np.unique(np.concatenate([seen, *pending])) if pending else seen
        out[layer] = int(len(seen))
    return out


def mark_events(protocol, source, mark, cfgs, campaign):
    """events và lớp đúng như đường B1 của từng giao thức: GOC = p6_rows (prepare_variant main), VC = method_rows (build_events trên history)."""
    from src.eval.seckin_protocol import MODEL_COLUMNS, build_events, prepare_variant
    history, current = observe(source, mark["tau"], mark["episode"])
    if protocol == "GOC":
        posts, layers = prepare_variant(history, current, "main", int(cfgs["p6"]["cap_k_p6"][campaign]), cfgs["p6"]["seeds"][0])
        return build_events(posts, layers), tuple(layers), len(history)
    layers = tuple(cfgs["t7"]["ds1_layers"])
    return build_events(history[MODEL_COLUMNS], layers), layers, len(history)


class PeakSampler:
    """Đo RSS đỉnh của tiến trình trong một khối (luồng lấy mẫu mỗi 10 ms)."""

    def __init__(self):
        import psutil
        import threading
        self.process, self.peak, self.stop = psutil.Process(), 0, threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def loop(self):
        while not self.stop.is_set():
            self.peak = max(self.peak, self.process.memory_info().rss)
            self.stop.wait(0.01)

    def __enter__(self):
        gc.collect()
        self.before = self.process.memory_info().rss
        self.peak = self.before
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def cmd_count_pairs(args):
    """estimate --count-pairs: số cặp theo (giao thức, đợt) q = 25% của Russia_5 (và mốc P6 của Catalonia làm mốc so sánh bộ nhớ); --verify-episodes dựng bảng cặp thật để kiểm số đếm và đo byte/cặp."""
    import psutil
    from src.eval.t7_checkpoints import checkpoint_pairs
    cfgs = load_cfgs()
    check_config(cfgs)
    spec = cfgs["d1"]["b1_r5"]
    rows = []
    jobs = [("Russia_5", CONFIG_DIR, [spec["q"]])] + ([("Catalonia", None, [0.25, 1.0])] if args.with_catalonia else [])
    for campaign, config_dir, q_values in jobs:
        paths, t7, p6, vc = run_p6_vc.load_all(config_dir)
        local = dict(cfgs, paths=paths, t7=t7, p6=p6, vc=vc)
        stream, daily, episodes, checkpoints, rules = run_p6_vc.load_campaign(campaign, paths, t7)
        goc = io_marks(checkpoints, q_values)
        sources = {"GOC": (stream, goc)}
        if campaign == "Russia_5":
            capped = vc_stream(stream, daily, episodes, vc["k_c"][campaign], rules, t7["control_min"])
            sources["VC"] = (capped, vc_marks(capped, episodes, rules, q_values, goc, []))
        for protocol, (source, marks) in sources.items():
            if args.protocol and protocol != args.protocol:
                continue
            for mark in marks.loc[marks["eligible"].astype(bool)].to_dict("records"):
                clock = perf_counter()
                events, layers, n_rows = mark_events(protocol, source, mark, local, campaign)
                counted = count_pairs(events, layers)
                edges = count_edges(events, layers)
                row = dict(campaign=campaign, protocol=protocol, episode=int(mark["episode"]), q=float(mark["q"]), n_rows_D_tau=n_rows, n_events=len(events), pairs=sum(counted.values()), pairs_by_layer=counted, edges=sum(edges.values()), edges_by_layer=edges, count_s=round(perf_counter() - clock, 1), available_ram_mb=round(psutil.virtual_memory().available / 2**20))
                if campaign == "Russia_5" and int(mark["episode"]) in (args.verify_episodes.get(protocol, []) if args.verify_episodes else []):
                    with PeakSampler() as sampler:
                        built = checkpoint_pairs(events, layers, mark["tau"])
                        real = {layer: len(frame) for layer, frame in built.items()}
                        row["real_edges_by_layer"] = {layer: frame.n_edges for layer, frame in built.items()}
                        if row["real_edges_by_layer"] != edges:
                            raise AssertionError(f"Số cạnh đếm khác EdgePairs ở {protocol} đợt {mark['episode']}.")
                        del built
                    row.update(real_pairs_by_layer=real, count_matches=real == counted, peak_delta_mb=round((sampler.peak - sampler.before) / 2**20, 1), bytes_per_pair=round((sampler.peak - sampler.before) / max(sum(real.values()), 1), 1), rss_before_mb=round(sampler.before / 2**20))
                    if real != counted:
                        raise AssertionError(f"Số đếm cặp khác bảng cặp thật ở {protocol} đợt {mark['episode']}: {counted} ≠ {real}.")
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
                del events
                gc.collect()
        del stream, daily
        sources.clear()
        gc.collect()
    path = Path(args.output_root) / "count_pairs.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(rows=rows, process_rss_mb=round(psutil.Process().memory_info().rss / 2**20)), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def cmd_estimate(args):
    import psutil
    if args.count_pairs:
        return cmd_count_pairs(args)
    cfgs = load_cfgs()
    check_config(cfgs)
    if not args.output_root:
        raise SystemExit("estimate cần --output-root tạm (ngoài repo).")
    root = out_root(cfgs, args.output_root)
    available_mb = psutil.virtual_memory().available / 2**20
    xs = mark_x(cfgs)
    n_seeds = len(cfgs["d1"]["b1_r5"]["leiden_seeds"])
    recorder = NullRecorder(root / cfgs["d1"]["b1_r5"]["null_file"], cfgs, digest(cfgs))
    report = dict(available_ram_mb_at_start=round(available_mb, 1), protocols={})
    for protocol in [args.protocol] if args.protocol else ("GOC", "VC"):
        marks = xs[protocol].sort_values(["x", "episode"]).reset_index(drop=True)
        picks = sorted({int(marks.iloc[0]["episode"]), int(marks.iloc[-1]["episode"])})
        sample = argparse.Namespace(resume=True, output_root=str(root), allow_dirty=True, episodes=picks, seeds=[cfgs["d1"]["b1_r5"]["leiden_seeds"][0]])
        before = recorder.seconds
        clock = perf_counter()
        run_p6_vc.main(run_argv(cfgs, protocol, sample, root), partition_fn=recorder)
        wall = perf_counter() - clock
        rows = read_results(root / PART[protocol], f"results_{cfgs['d1']['b1_r5']['campaign']}.csv")
        rows = rows.loc[rows["seed"].notna() & rows["episode"].isin(picks)].merge(marks, on="episode", how="left", validate="many_to_one")
        fit = fit_row(protocol)
        predicted = np.exp(fit["a"] + fit["b"] * np.log(rows["x"].astype(float)))
        # ASSUMPTION: hệ số hiệu chỉnh = trung bình nhân của runtime_s đo / runtime_s dự báo tại cùng x; đo với 1 seed nên ghép cặp + dựng đồ thị không chia cho 3 seed (thiên cao).
        ratios = rows["runtime_s"].astype(float).to_numpy() / predicted.to_numpy()
        cal = float(np.exp(np.mean(np.log(ratios))))
        hours = predict_hours(fit, marks["x"], n_seeds)
        null_per_unit = (recorder.seconds - before) / max(len(rows), 1)
        report["protocols"][protocol] = dict(episodes_measured=picks, x_measured=[int(v) for v in rows["x"]], runtime_s_measured=[round(float(v), 1) for v in rows["runtime_s"]], wall_s=round(wall, 1), ratio_measured_over_fit=[round(float(v), 3) for v in ratios], calibration=round(cal, 3), n_units=len(marks) * n_seeds, hours_fit=round(hours["hours"], 3), hours_p50=round(hours["hours"] * cal, 3), hours_p10=round(hours["hours_p10"] * cal, 3), hours_p90=round(hours["hours_p90"] * cal, 3), null_s_per_b1_unit=round(null_per_unit, 2), null_hours=round(null_per_unit * len(marks) * n_seeds / 3600, 3))
    peak = run_p6_vc.peak_memory_mb()
    limits = cfgs["d1"]["b1_r5"]["limits"]
    total = dict(hours_p50=round(sum(p["hours_p50"] + p["null_hours"] for p in report["protocols"].values()), 3), hours_p90=round(sum(p["hours_p90"] + p["null_hours"] for p in report["protocols"].values()), 3))
    report.update(peak_memory_mb=peak, peak_share_of_available=round(peak / available_mb, 3) if peak else None, total=total, limits=limits, over_memory_limit=bool(peak and peak / available_mb > limits["memory_share_of_available"]), over_hours_limit=bool(total["hours_p90"] > limits["hours_p90_total"]), suggested_processes=1)
    (root / "estimate.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


# --- summarize ---
def b1_files_for(cfgs, root, files, dirs):
    """Tệp B1 như run_d1.b1_input_files, rồi thay Russia_5 bằng thư mục riêng (b1_inputs.campaign_dirs) dưới root."""
    d1 = cfgs["d1"]
    b1_files = run_d1.b1_input_files(d1, dirs, d1["campaigns"], files)
    names = {"vc_output_dir": "vc_results", "p6_output_dir": "p6_results"}
    for campaign, cdirs in d1["b1_inputs"]["campaign_dirs"].items():
        for dir_key, rel in cdirs.items():
            path = root / Path(rel).relative_to(d1["b1_r5"]["output_root"]) / f"results_{campaign}.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Thiếu {path}.")
            b1_files[f"{names[dir_key]}:{campaign}"] = path
    return b1_files


def same_as_commit(path, ref):
    """Tệp trong cây làm việc trùng blob tại ref (git hash-object áp chuẩn hóa xuống dòng như khi commit)."""
    return bool(git("hash-object", "--", path)) and git("hash-object", "--", path) == git("rev-parse", f"{ref}:{path}")


def load_p5(cfgs):
    """P5 đã commit của D1 T9c: trùng từng byte bản ở commit p5_committed.commit; run.json ở commit đó có tag run_tag và code_dirty = False."""
    spec = cfgs["d1"]["p5_committed"]
    path = ROOT / spec["path"]
    if not same_as_commit(spec["path"], spec["commit"]):
        raise AssertionError(f"{spec['path']} khác bản tại commit {spec['commit']}. DỪNG.")
    run = json.loads(git("show", f"{spec['commit']}:{spec['run_json']}"))
    if spec["run_tag"] not in run["tags"] or run["code_dirty"]:
        raise AssertionError(f"{spec['run_json']} tại {spec['commit']} không có tag {spec['run_tag']} hoặc code_dirty. DỪNG.")
    p5 = pd.read_csv(path)
    p5["eligible"] = p5["eligible"].map({True: True, False: False, "True": True, "False": False}).astype(bool)
    p5["tau"] = p5["tau"].map(format_tau)
    return p5, dict(path=spec["path"], sha256=file_sha256(path), commit=spec["commit"], matches_commit=True, run_tag=spec["run_tag"], run_commit=run["commit"])


def frames_equal(left, right, tolerance):
    """Cùng cột, cùng số dòng; cột số so với dung sai (NaN = NaN), còn lại so chuỗi."""
    if list(left.columns) != list(right.columns) or len(left) != len(right):
        return False, "khác cột hoặc số dòng"
    for column in left.columns:
        a, b = left[column].reset_index(drop=True), right[column].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            x, y = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
            if not np.all((np.isnan(x) & np.isnan(y)) | (np.abs(x - y) <= tolerance)):
                return False, column
        elif not a.astype(str).equals(b.astype(str)):
            return False, column
    return True, None


def check_old_campaigns(compare_rows, d1, tolerance):
    """(a) dòng Catalonia, Iran_5, Thailand trùng reports/D1/d1_compare_q25.csv và reports/T9c/D1/d1_compare_q25.csv (mọi cột)."""
    new = compare_rows.loc[compare_rows["campaign"].ne(d1["b1_r5"]["campaign"])].reset_index(drop=True)
    roundtrip = pd.read_csv(io.StringIO(new.to_csv(index=False)))
    out = {}
    for reference in d1["b1_r5"]["d1_reference"]:
        ref = pd.read_csv(ROOT / reference)
        same, column = frames_equal(roundtrip, ref, tolerance)
        out[reference] = dict(n_rows=len(ref), passed=bool(same), first_diff=column)
        if not same:
            raise AssertionError(f"(a) So sánh 3 chiến dịch cũ khác {reference} (cột {column}). DỪNG.")
    return out


def check_loco(loco, d1):
    """(b) lựa chọn LOCO v3, v4 của Russia_5 (GOC, VC) trùng reports/T9c/loco_7_vs_8.csv (nguồn d1, score_8/direction_8)."""
    campaign = d1["b1_r5"]["campaign"]
    ref = pd.read_csv(ROOT / d1["b1_r5"]["loco_reference"])
    ref = ref.loc[ref["source"].str.startswith("d1") & ref["campaign"].eq(campaign)]
    out = {}
    for row in loco.loc[loco["campaign"].eq(campaign)].to_dict("records"):
        for version in ("v3", "v4"):
            match = ref.loc[ref["protocol"].eq(row["protocol"]) & ref["version"].eq(version)]
            if len(match) != 1:
                raise AssertionError(f"(b) Thiếu dòng {row['protocol']} {version} của {campaign} trong loco_7_vs_8.csv. DỪNG.")
            same = (row[f"{version}_score"], row[f"{version}_direction"]) == (match.iloc[0]["score_8"], match.iloc[0]["direction_8"])
            out[f"{row['protocol']}:{version}"] = dict(score=row[f"{version}_score"], direction=row[f"{version}_direction"], passed=bool(same))
            if not same:
                raise AssertionError(f"(b) LOCO {row['protocol']} {version} của {campaign} khác loco_7_vs_8.csv. DỪNG.")
    if len(out) != 4:
        raise AssertionError(f"(b) Cần 4 lựa chọn LOCO của {campaign}, có {len(out)}. DỪNG.")
    return out


def check_n(compare_rows, d1, smoke):
    """(c) Russia_5 có n ≥ min_episodes đợt ghép được (B1_chuan vs TRIV_days_history_high, trọng số đều) ở GOC và VC."""
    campaign, minimum = d1["b1_r5"]["campaign"], d1["comparison"]["min_episodes"]
    out = {}
    for protocol in d1["b1_r5"]["protocols"]:
        row = compare_rows.loc[compare_rows["campaign"].eq(campaign) & compare_rows["protocol"].eq(protocol) & compare_rows["ref"].eq("TRIV_days_history_high") & compare_rows["weighting"].eq("equal")]
        n = int(row.iloc[0]["n"]) if len(row) == 1 else 0
        out[protocol] = dict(n=n, min_episodes=minimum, passed=n >= minimum)
        if n < minimum and not smoke:
            raise AssertionError(f"(c) {campaign} {protocol}: n = {n} < {minimum}. DỪNG.")
    return out


def check_marks(cfgs, root):
    """(d) cột mốc của mọi dòng B1 (P6 main → GOC, VC) trùng reports/T9c/VC/results_Russia_5.csv tại io_pct q = 0,25."""
    d1 = cfgs["d1"]
    campaign = d1["b1_r5"]["campaign"]
    ref = pd.read_csv(ROOT / d1["b1_r5"]["marks_reference"], dtype=str, keep_default_na=False)
    ref = ref.loc[ref["checkpoint_type"].eq("io_pct") & ref["q"].eq("0.25")]
    out = {}
    for protocol, part in PART.items():
        mine = pd.read_csv(root / part / f"results_{campaign}.csv", dtype=str, keep_default_na=False)
        theirs = ref.loc[ref["protocol"].eq(protocol)].drop_duplicates(["episode", *MARK_CHECK])
        if theirs["episode"].duplicated().any():
            raise AssertionError(f"(d) Mốc tham chiếu {protocol} không duy nhất theo đợt. DỪNG.")
        merged = mine[["episode", *MARK_CHECK]].merge(theirs[["episode", *MARK_CHECK]], on="episode", how="left", suffixes=("", "_ref"), validate="many_to_one")
        bad = [column for column in MARK_CHECK if not merged[column].equals(merged[f"{column}_ref"])]
        out[protocol] = dict(n_rows=len(mine), n_episodes=int(mine["episode"].nunique()), passed=not bad, columns_diff=bad)
        if bad:
            raise AssertionError(f"(d) Cột mốc {bad} của B1 {protocol} khác {d1['b1_r5']['marks_reference']}. DỪNG.")
    return out


def check_null_vs_b1(cfgs, root):
    """(e) f1_star của dòng null B1_chuan trùng f1_star của dòng B1 cùng (giao thức, đợt, seed) (dung sai null_g.tolerance); mỗi dòng B1 eligible có đủ 3 dòng null."""
    d1 = cfgs["d1"]
    campaign, tol = d1["b1_r5"]["campaign"], d1["null_g"]["tolerance"]
    null = pd.read_csv(root / d1["b1_r5"]["null_file"])
    out = {}
    for protocol, part in PART.items():
        b1 = read_results(root / part, f"results_{campaign}.csv")
        b1 = b1.loc[b1["seed"].notna()].assign(seed=lambda f: f["seed"].astype(int))
        mine = null.loc[null["protocol"].eq(protocol)]
        merged = b1[["episode", "seed", "f1_star"]].merge(mine.loc[mine["method"].eq("B1_chuan"), ["episode", "leiden_seed", "f1_star"]], left_on=["episode", "seed"], right_on=["episode", "leiden_seed"], how="outer", suffixes=("_b1", "_null"), indicator=True, validate="one_to_one")
        diff = (merged["f1_star_b1"] - merged["f1_star_null"]).abs()
        counts = mine.groupby(["episode", "leiden_seed"])["method"].nunique()
        ok = bool(merged["_merge"].eq("both").all() and diff.le(tol).all() and counts.eq(len(d1["null_g"]["methods"])).all() and len(counts) == len(b1))
        out[protocol] = dict(n_b1=len(b1), n_null_rows=len(mine), max_abs_diff=float(diff.max()) if len(diff) else None, passed=ok)
        if not ok:
            raise AssertionError(f"(e) Null và B1 {protocol} không khớp (f1_star hoặc thiếu dòng). DỪNG.")
    return out


def check_b1_rows(cfgs, root):
    """Bổ sung 5: shard P6 chỉ có variant main, method B1_chuan; shard VC chỉ có protocol VC, method B1_chuan."""
    campaign = cfgs["d1"]["b1_r5"]["campaign"]
    out = {}
    for protocol, part in PART.items():
        rows = pd.read_csv(root / part / f"results_{campaign}.csv", dtype=str, keep_default_na=False)
        expected = dict(protocol={part}, variant={"main" if part == "P6" else "vc"}, method={"B1_chuan"})
        found = {column: set(rows[column]) for column in expected}
        out[protocol] = dict(n_rows=len(rows), values={k: sorted(v) for k, v in found.items()}, extra_rows=0, passed=found == expected)
        if found != expected:
            raise AssertionError(f"Shard {part} có dòng ngoài B1-chuẩn: {found}. DỪNG.")
    return out


def null_block(null, cfgs):
    """Tổng hợp null theo giao thức × phương pháp; B1: tỷ lệ đợt vượt p95 (≥ 2/3 seed); B0: hiệu chỉnh Wilson + cờ như configs/null.json."""
    c = cfgs["d1"]["null_g"]["b0_calibration"]
    out = {}
    for protocol, part in null.groupby("protocol"):
        block = {}
        for method, rows in part.groupby("method"):
            above = rows["above_p95"].astype(bool)
            item = dict(n_units=len(rows), n_episodes=int(rows["episode"].nunique()), share_units_above_p95=float(above.mean()), median_g=float(rows["g"].median()), median_g_null_mean=float(rows["g_null_mean"].median()), median_g_null_p95=float(rows["g_null_p95"].median()), median_g_excess=float(rows["g_excess"].median()), mean_floor=float(rows["floor"].mean()))
            if method == "B1_chuan":
                per_episode = rows.groupby("episode")["above_p95"].apply(lambda s: s.astype(bool).mean() >= 2 / 3)
                item.update(n_episodes_above_p95=int(per_episode.sum()), share_episodes_above_p95=float(per_episode.mean()))
            block[method] = item
        out[protocol] = block
    b0 = null.loc[null["method"].str.startswith("B0_")]
    k, n = int(b0["above_p95"].astype(bool).sum()), len(b0)
    lo, hi = wilson(k, n, c["ci_level"])
    out["b0_calibration"] = dict(n=n, n_above_p95=k, share_above_p95=k / n if n else None, ci=[lo, hi], ci_level=c["ci_level"], b0_calibration_flag=bool(lo is not None and lo > c["flag_lo_gt"]), flag_lo_gt=c["flag_lo_gt"], by_method={m: dict(n=len(p), share_above_p95=float(p["above_p95"].astype(bool).mean())) for m, p in b0.groupby("method")}, by_protocol={m: dict(n=len(p), share_above_p95=float(p["above_p95"].astype(bool).mean())) for m, p in b0.groupby("protocol")})
    return out


def g_excess_b1(null, protocol):
    """G vượt null của B1-chuẩn (QT19): g_excess trung bình 3 seed trong mỗi đợt, rồi trung bình và trung vị theo đợt."""
    rows = null.loc[null["protocol"].eq(protocol) & null["method"].eq("B1_chuan")]
    per_episode = rows.groupby("episode")["g_excess"].mean()
    return dict(mean=float(per_episode.mean()) if len(per_episode) else None, median=float(per_episode.median()) if len(per_episode) else None, n_episodes=int(len(per_episode)))


def compare_table_r5(summary):
    """Bảng so sánh B1-R5 (Russia_5, q = 25%) theo QT19: G vượt null đứng trước, rồi G thô, mức sàn, F1*; mỗi dòng một (giao thức, đối thủ, trọng số)."""
    rows = []
    for protocol, block in summary["protocols"].items():
        for ref, info in block["refs"].items():
            for weighting in ("equal", "io_actions_episode"):
                if weighting in info:
                    rows.append(dict(protocol=protocol, G_excess_B1=block["G_excess_b1"], G_excess_B1_median=block["G_excess_b1_median"], G_B1=block["G_b1"], floor=block["floor"], f1_B1=block["f1_b1_seed_mean"], ref=ref, ref_score=info["ref_score"], ref_direction=info["ref_direction"], f1_ref=info["f1_ref"], G_ref=info["G_ref"], weighting=weighting, n=info[weighting]["n"], mean_d=info[weighting]["mean_d"], lo=info[weighting]["lo"], hi=info[weighting]["hi"], verdict=info[weighting]["verdict"], usable_as_coordination_evidence=block["usable_as_coordination_evidence"]))
    return pd.DataFrame(rows)


def summary_json(compare_rows, null, cfgs):
    """r5_summary.json: chỉ số đọc từ d1_compare_q25.csv (Russia_5) và r5_null_g.csv; không câu diễn giải."""
    d1 = cfgs["d1"]
    campaign = d1["b1_r5"]["campaign"]
    out = dict(campaign=campaign, q=d1["b1_r5"]["q"], protocols={})
    for protocol in d1["b1_r5"]["protocols"]:
        part = compare_rows.loc[compare_rows["campaign"].eq(campaign) & compare_rows["protocol"].eq(protocol)]
        head = part.loc[part["weighting"].eq("equal")].iloc[0]
        refs = {}
        for ref, rows in part.groupby("ref", sort=False):
            first = rows.iloc[0]
            refs[ref] = dict(ref_score=first["ref_score"], ref_direction=first["ref_direction"], f1_ref=float(first["f1_R"]), floor_ref=float(first["floor_R"]), G_ref=float(first["G_R"]), **{row["weighting"]: dict(n=int(row["n"]), mean_d=float(row["mean_d"]), lo=float(row["lo"]), hi=float(row["hi"]), verdict=row["verdict"]) for row in rows.to_dict("records")})
        verdict = lambda ref: refs.get(ref, {}).get("equal", {}).get("verdict")
        win = WIN
        excess = g_excess_b1(null, protocol)
        out["protocols"][protocol] = dict(G_excess_b1=excess["mean"], G_excess_b1_median=excess["median"], G_excess_n_episodes=excess["n_episodes"], G_b1=float(head["G_M"]), floor=float(head["floor_M"]), n_episodes=int(part.loc[part["ref"].eq("TRIV_days_history_high") & part["weighting"].eq("equal"), "n"].iloc[0]), f1_b1_seed_mean=float(head["f1_M"]), refs=refs, b1_beats_days_history=verdict("TRIV_days_history_high") == win, b1_beats_loco_v4=verdict("TRIV_LOCO_v4") == win, usable_as_coordination_evidence=bool(verdict("TRIV_days_history_high") == win and verdict("TRIV_LOCO_v4") == win))
    out["null_g"] = null_block(null, cfgs)
    out["metric_order"] = "Review-2026-12-07 §6.1 (QT19): G vượt null (G − trung bình G của null hoán vị nhãn) là chỉ số chính khi so giữa giao thức/chiến dịch; G thô và mức sàn báo kèm. So sánh F1* với TRIV_days_history (R1), TRIV_LOCO-v4, v3 giữ như đã duyệt."
    out["sources"] = dict(G_excess="r5_null_g.csv (method = B1_chuan, g_excess; trung bình seed trong đợt rồi trung bình/trung vị theo đợt)", compare="D1/d1_compare_q25.csv (campaign = Russia_5; f1_M, floor_M, G_M, f1_R, floor_R, G_R, n, mean_d, lo, hi, verdict)", null="r5_null_g.csv (g, g_null_mean, g_null_p95, above_p95, g_excess, floor)", usable_as_coordination_evidence=d1["b1_r5"]["usable_as_coordination_evidence"], episode_rule=d1["null_g"]["episode_rule"])
    return out


def cmd_summarize(args):
    clock, started = perf_counter(), now()
    cfgs = load_cfgs()
    check = check_config(cfgs)
    root = out_root(cfgs, args.output_root)
    d1, paths = cfgs["d1"], cfgs["paths"]
    state = run_p6_vc.git_state() if args.output_root else official_guard(cfgs)
    out_dir = root / "D1"
    completeness = check_complete(cfgs, root)
    if not args.output_root:
        shards = check_shards(cfgs, root, state)
        if not completeness["complete"]:
            raise SystemExit(f"TỪ CHỐI: chưa đủ đơn vị B1-R5, không ra kết luận (thiếu {completeness['missing']}).")
        old = out_dir / d1["outputs"]["run"]
        if old.is_file() and json.loads(old.read_text(encoding="utf-8"))["commit"] != state["commit"]:
            raise SystemExit(f"TỪ CHỐI: đã có {old} từ commit khác.")
    dirs = {**run_d1.input_dirs(paths, cfgs["vc"], cfgs["p6"]), **{key: ROOT / value for key, value in d1["input_dirs"].items() if key != "note"}}
    files = run_d1.input_files(d1, dirs, d1["campaigns"])
    run_d1.check_k(d1, cfgs["vc"], files["p2_account_day_activity"], cfgs["t7"]["control_min"])
    b1_files = b1_files_for(cfgs, root, files, dirs)
    p5, p5_info = load_p5(cfgs)
    tolerance = d1["checks"]["tolerance"]
    loco, picks = run_d1.loco_tables(p5, d1, files)
    loco_same, loco_column = frames_equal(pd.read_csv(io.StringIO(loco.to_csv(index=False))), pd.read_csv(ROOT / "reports" / "T9c" / "D1" / "d1_loco_v4_choice.csv"), tolerance)
    if not loco_same:
        raise AssertionError(f"Bảng LOCO tính từ P5 đã commit khác reports/T9c/D1/d1_loco_v4_choice.csv (cột {loco_column}). DỪNG.")
    tables, cross = run_d1.b1_tables(d1, b1_files, "Lệch chỉ báo cáo, không dừng: T12 trung bình 5 seed (42–46), P6 main 3 seed (42–44).")
    compare_rows = run_d1.compare_table(p5, d1, picks, tables)
    checks = dict(completeness=completeness, shards=shards if not args.output_root else None, b1_rows_only_b1_chuan=check_b1_rows(cfgs, root), a_old_campaigns=check_old_campaigns(compare_rows, d1, tolerance), b_loco_russia5=check_loco(loco, d1), c_min_episodes=check_n(compare_rows, d1, args.output_root is not None), d_marks=check_marks(cfgs, root), e_null_vs_b1=check_null_vs_b1(cfgs, root), loco_table_matches_t9c=dict(passed=True))
    null = pd.read_csv(root / d1["b1_r5"]["null_file"])
    summary = summary_json(compare_rows, null, cfgs)
    outputs = {d1["outputs"]["compare"]: compare_rows, d1["outputs"]["loco"]: loco}
    r5_table = compare_table_r5(summary)
    for frame in [*outputs.values(), null]:
        if FORBIDDEN_COLUMNS & set(frame.columns):
            raise AssertionError("Output có cột định danh. DỪNG.")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in outputs.items():
        frame.to_csv(out_dir / name, index=False)
    r5_table.to_csv(root / d1["b1_r5"]["table_file"], index=False)
    (root / d1["b1_r5"]["summary_file"]).write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    inputs = {name: dict(path=str(path.relative_to(ROOT)).replace("\\", "/") if ROOT in path.parents else str(path), sha256=file_sha256(path)) for name, path in sorted({**files, **b1_files}.items()) if path.is_file()}
    payload = dict(task="B1-R5", review=d1["review"], started_utc=started, ended_utc=now(), runtime_s=round(perf_counter() - clock, 1), peak_memory_mb=run_p6_vc.peak_memory_mb(), commit=state["commit"], tags=state["tags"], code_dirty=state["code_dirty"], smoke=args.output_root is not None, packages=package_versions(), python=sys.version.split()[0], platform=platform.platform(), config_dir=CONFIG_DIR, config_sha256=config_sha(cfgs), config=d1, k_check=check, p5_committed=p5_info, inputs=inputs, checks=checks, t12_vs_p6_main=cross, sv_decisions=d1["b1_r5"]["sv_decisions"], deviations=d1["b1_r5"]["deviations"], outputs=sorted([*outputs, f"../{d1['b1_r5']['summary_file']}", f"../{d1['b1_r5']['table_file']}"]))
    run_p6_vc.write_json_atomic(out_dir / d1["outputs"]["run"], payload)
    print(f"[B1-R5] summarize xong: kiểm tra {', '.join(checks)} đều qua; ghi {payload['outputs']} ({perf_counter() - clock:.0f}s).", flush=True)


def check_shards(cfgs, root, state):
    """Mọi shard đã gộp (root/shards/<nhãn>): không khói, không code_dirty, cùng commit với HEAD và có tag b1-r5-v1*, cùng config_hash, crosscheck đạt; run.json mỗi phần có options only/b1_only/partition_fn và phiên cuối finished."""
    spec = cfgs["d1"]["b1_r5"]
    folders = sorted(path for path in (root / "shards").glob("*") if path.is_dir()) if (root / "shards").is_dir() else []
    if not folders:
        raise SystemExit("TỪ CHỐI: chưa có shard nào được gộp (reports/T9c/B1/shards/).")
    out = {}
    for folder in folders:
        shard = json.loads((folder / "shard.json").read_text(encoding="utf-8"))
        cross = folder / f"crosscheck_{shard['label']}.json"
        problems = []
        if shard["smoke"] or shard["code_dirty"] or shard["commit"] != state["commit"] or not any(t.startswith(spec["tag"]) for t in shard["tags"]) or shard["config_hash"] != digest(cfgs):
            problems.append("shard.json")
        if not cross.is_file() or not json.loads(cross.read_text(encoding="utf-8")).get("passed"):
            problems.append("crosscheck")
        for part in PART.values():
            path = folder / part / "run.json"
            if not path.is_file():
                continue
            run = json.loads(path.read_text(encoding="utf-8"))
            options_ok = all(s.get("options", {}).get("only") == part and s.get("options", {}).get("b1_only") is True and s.get("options", {}).get("partition_fn") for s in run["sessions"])
            if run["commit"] != shard["commit"] or run["code_dirty"] or not options_ok or run["sessions"][-1]["status"] != "finished" or "b1_r5" not in run:
                problems.append(f"{part}/run.json")
        if problems:
            raise SystemExit(f"TỪ CHỐI: shard {folder.name} không đạt: {problems}.")
        out[folder.name] = dict(commit=shard["commit"], tags=shard["tags"], host=shard["host"]["hostname"], python=shard["host"]["python"], units=len(shard["invocations"]))
    return out


def check_complete(cfgs, root):
    """Đủ mọi đơn vị: mỗi (giao thức, đợt) q = 25% có dòng; đợt eligible đủ 3 seed và đủ 3 dòng null (B1_chuan, B0_K2, B0_K3) mỗi seed."""
    spec = cfgs["d1"]["b1_r5"]
    marks, seeds = q25_marks(cfgs), set(spec["leiden_seeds"])
    missing = []
    null_path = root / spec["null_file"]
    null = pd.read_csv(null_path) if null_path.is_file() else pd.DataFrame(columns=NULL_COLUMNS)
    for protocol, part in PART.items():
        path = root / part / f"results_{spec['campaign']}.csv"
        rows = pd.read_csv(path) if path.is_file() else pd.DataFrame(columns=["episode", "seed"])
        for (p, episode), eligible in sorted(marks.items()):
            if p != protocol:
                continue
            found = rows.loc[rows["episode"].eq(episode)]
            have = set(found["seed"].dropna().astype(int)) if eligible else set()
            if eligible and have != seeds:
                missing += [f"{protocol} {episode} {s}" for s in sorted(seeds - have)]
            if not eligible and found.empty:
                missing.append(f"{protocol} {episode} -")
            if eligible:
                per_seed = null.loc[null["protocol"].eq(protocol) & null["episode"].eq(episode)].groupby("leiden_seed")["method"].nunique()
                missing += [f"null {protocol} {episode} {s}" for s in sorted(seeds) if per_seed.get(s, 0) != len(cfgs["d1"]["null_g"]["methods"])]
    return dict(complete=not missing, missing=missing)


# --- verify ---
def scan_identifiers(directory, ids):
    """Số token trong mọi tệp văn bản của thư mục trùng một accountid (không in giá trị); cột cấm theo header CSV."""
    hits, bad_columns = {}, {}
    for path in sorted(Path(directory).rglob("*")):
        if not path.is_file() or path.suffix not in (".csv", ".json", ".log", ".txt"):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        tokens = set(re.findall(r"[A-Za-z0-9_\-]+", text))
        count = len(tokens & ids)
        if count:
            hits[str(path.relative_to(directory))] = count
        if path.suffix == ".csv":
            header = set(text.splitlines()[0].split(",")) if text else set()
            if header & FORBIDDEN_COLUMNS:
                bad_columns[str(path.relative_to(directory))] = sorted(header & FORBIDDEN_COLUMNS)
    return hits, bad_columns


def account_ids(cfgs):
    """accountid của Russia_5 (chỉ để so khớp, không in); bỏ ID < 6 ký tự để tránh trùng số nhỏ (episode, seed)."""
    # ASSUMPTION: accountid ngắn hơn 6 ký tự không được quét vì dễ trùng số đếm; số ID bị bỏ được ghi ra.
    files = campaign_files(run_p6_vc.seckin_dir(cfgs["paths"]), cfgs["d1"]["b1_r5"]["campaign"])
    ids = set(pd.concat([pd.read_parquet(path, columns=["accountid"])["accountid"] for path in files]).astype(str))
    return {i for i in ids if len(i) >= 6}, sum(1 for i in ids if len(i) < 6)


def cmd_verify(args):
    cfgs = load_cfgs()
    d1, spec = cfgs["d1"], cfgs["d1"]["b1_r5"]
    root = out_root(cfgs, args.output_root)
    results = {}

    def record(name, ok, detail=None):
        results[name] = dict(passed=bool(ok), detail=detail)
        print(f"{'PASS' if ok else 'FAIL'}  {name}{'' if detail is None else '  ' + json.dumps(detail, ensure_ascii=False, default=str)}", flush=True)

    try:
        record("k_c, cap_k trùng tag t9c-k; null trùng configs/null.json", True, check_config(cfgs))
    except AssertionError as error:
        record("k_c, cap_k trùng tag t9c-k; null trùng configs/null.json", False, str(error))
    commits = set()
    state = run_p6_vc.git_state()
    try:
        shards = check_shards(cfgs, root, state)
        commits.update(item["commit"] for item in shards.values())
        record("Mọi shard: tag b1-r5-v1*, code_dirty = False, không chạy khói, config_hash, crosscheck đạt, options của run.json", True, shards)
    except SystemExit as error:
        record("Mọi shard: tag, code_dirty, crosscheck, options", False, str(error))
    completeness = check_complete(cfgs, root)
    record("Đủ đơn vị (đợt × giao thức × seed) và dòng null", completeness["complete"], completeness)
    for protocol, part in PART.items():
        rows = pd.read_csv(root / part / f"results_{spec['campaign']}.csv")
        n_seed = int(rows["seed"].notna().sum())
        record(f"{part}: số dòng B1 ({spec['expected']['b1_rows_per_protocol']}, trong đó {spec['expected']['n_eligible_q25'] * len(spec['leiden_seeds'])} có seed)", len(rows) == spec["expected"]["b1_rows_per_protocol"] and n_seed == spec["expected"]["n_eligible_q25"] * len(spec["leiden_seeds"]) and rows["episode"].nunique() == spec["expected"]["n_marks_q25"], dict(rows=len(rows), with_seed=n_seed, episodes=int(rows["episode"].nunique())))
    d1_run = json.loads((root / "D1" / d1["outputs"]["run"]).read_text(encoding="utf-8"))
    commits.add(d1_run["commit"])
    record("D1/run.json: tag, code_dirty = False, mọi kiểm tra (a)–(e) passed", any(t.startswith(spec["tag"]) for t in d1_run["tags"]) and not d1_run["code_dirty"] and not d1_run["smoke"], dict(tags=d1_run["tags"], code_dirty=d1_run["code_dirty"], checks=list(d1_run["checks"])))
    record("P6, VC, D1 cùng commit", len(commits) == 1, sorted(commits))
    null = pd.read_csv(root / spec["null_file"])
    record(f"r5_null_g.csv: {spec['expected']['null_rows']} dòng, n_perm = {d1['null_g']['n_perm']}", len(null) == spec["expected"]["null_rows"] and null["n_perm"].eq(d1["null_g"]["n_perm"]).all() and not null[["protocol", "episode", "method", "leiden_seed"]].duplicated().any(), dict(rows=len(null)))
    try:
        record("f1_star null ↔ B1 (dung sai 1e-12)", True, check_null_vs_b1(cfgs, root))
        record("(d) cột mốc B1 ↔ reports/T9c/VC/results_Russia_5.csv", True, check_marks(cfgs, root))
    except AssertionError as error:
        record("kiểm tra null/mốc", False, str(error))
    tracked = [line for line in git("diff", "--name-only", "HEAD").splitlines() if line and line not in ("notebooks/T4_EDA_Pote_German.ipynb", "notebooks/T8_EDA_Seckin.ipynb")]
    record("Tệp đã commit không đổi (git diff HEAD, trừ 2 notebook M có chủ đích)", not tracked, tracked)
    ids, skipped = account_ids(cfgs)
    hits, bad_columns = scan_identifiers(root, ids)
    record("Không có accountid / cột định danh trong reports/T9c/B1", not hits and not bad_columns, dict(files_with_hits=hits, forbidden_columns=bad_columns, n_ids_checked=len(ids), n_short_ids_skipped=skipped))
    failed = [name for name, item in results.items() if not item["passed"]]
    print(f"VERIFY: {len(results) - len(failed)}/{len(results)} passed.", flush=True)
    if failed:
        raise SystemExit(1)


# --- Kaggle theo Review-2026-12-07 §6.2 (chỉ GOC 16, 24; kiểm chéo GOC 13) ---
PSEUDONYM = re.compile(r"^\d+_[0-9a-f]{64}$")


def kaggle_cfg(cfgs):
    return cfgs["d1"]["b1_r5"]["kaggle"]


def hmac_key(cfgs, create=False):
    """Khóa HMAC 32 byte ở máy SV (ngoài repo, đường dẫn tương đối với repo trong config); không in, không ghi ra log/manifest (chỉ sha256)."""
    import secrets
    path = (ROOT / kaggle_cfg(cfgs)["key_path"]).resolve()
    if ROOT in [path, *path.parents]:
        raise SystemExit("Khóa HMAC phải nằm ngoài repo.")
    if not path.is_file():
        if not create:
            raise SystemExit(f"Chưa có khóa HMAC ({path}); chạy kaggle-extract để tạo.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(secrets.token_bytes(32))
    key = path.read_bytes()
    if len(key) != 32:
        raise SystemExit("Khóa HMAC phải đúng 32 byte.")
    return key


def key_sha256(key):
    return __import__("hashlib").sha256(key).hexdigest()


def pseudonym_map(values, key, kind):
    """Bí danh giữ thứ tự: <thứ hạng của giá trị gốc trong sorted(), đệm 0>_<HMAC-SHA256(khóa, kind:giá trị)>. Thứ tự so chuỗi bí danh = thứ tự so sánh của giá trị gốc; không lưu bảng ánh xạ (tính lại từ dữ liệu gốc + khóa)."""
    import hmac
    ordered = sorted(set(values))
    width = len(str(max(len(ordered) - 1, 0)))
    return {value: f"{rank:0{width}d}_{hmac.new(key, f'{kind}:{value}'.encode('utf-8'), 'sha256').hexdigest()}" for rank, value in enumerate(ordered)}


def extract_frames(stream, marks, cfgs, key, cap_k):
    """Tệp trích cho Kaggle từ luồng D′ (GOC, sau P1–P3) tại các mốc: sự kiện B1 của D(τ_max) với t_min đủ giây, bí danh giữ thứ tự cho tài khoản và nội dung, bảng nút với cờ in_<đợt>.

    Assert: D(τ) lồng nhau theo thứ tự mốc (D(τ16) ⊆ D(τ24)); sự kiện cắt từ tệp trích tại mỗi τ trùng build_events(D(τ)) (giá trị và thứ tự); không còn giá trị gốc; chỉ cột cho phép. Không có nhãn.
    """
    from src.eval.seckin_protocol import build_events, prepare_variant
    spec = kaggle_cfg(cfgs)
    marks = sorted(marks, key=lambda mark: pd.Timestamp(mark["tau"]))
    sizes = [int(stream["t_min"].searchsorted(mark["tau"], side="right")) for mark in marks]
    if sizes != sorted(sizes):
        raise AssertionError("D(τ) không lồng nhau theo thứ tự mốc.")
    last = marks[-1]
    history, current = observe(stream, last["tau"], last["episode"])
    posts, layers = prepare_variant(history, current, "main", cap_k, cfgs["p6"]["seeds"][0])
    events = build_events(posts, layers, keep_time=True)
    accounts = pseudonym_map(history["accountid"].tolist(), key, "account")
    contents = pseudonym_map(events["content_id"].tolist(), key, "content")
    checks = {}
    for mark, size in zip(marks, sizes):
        sub_history, sub_current = observe(stream, mark["tau"], mark["episode"])
        if len(sub_history) != size or not sub_history.index.equals(history.index[:size]):
            raise AssertionError(f"D(τ{mark['episode']}) ⊄ D(τ{last['episode']}).")
        sub_posts, sub_layers = prepare_variant(sub_history, sub_current, "main", cap_k, cfgs["p6"]["seeds"][0])
        direct = build_events(sub_posts, sub_layers)
        cut = events.loc[events["t_min"] <= mark["tau"], ["user_id", "timestamp", "content_id", "action_type"]].reset_index(drop=True)
        same = tuple(sub_layers) == tuple(layers) and len(cut) == len(direct) and all(cut[column].astype(str).tolist() == direct[column].astype(str).tolist() for column in ("user_id", "timestamp", "content_id", "action_type"))
        if not same:
            raise AssertionError(f"Sự kiện cắt từ tệp trích tại τ{mark['episode']} khác build_events(D(τ)).")
        checks[int(mark["episode"])] = dict(n_rows_D_tau=size, n_events=len(direct), subset_of_last=True, events_match_build_events=True)
    data = pd.DataFrame({"user": events["user_id"].map(accounts).to_numpy(dtype=object), "t_min": events["t_min"].to_numpy(), "action_type": events["action_type"].astype(str).to_numpy(dtype=object), "content": events["content_id"].map(contents).to_numpy(dtype=object)})
    data["t_min"] = pd.to_datetime(data["t_min"], utc=True)
    users = sorted(accounts)
    nodes = pd.DataFrame({"user": [accounts[user] for user in users], **{f"in_{int(mark['episode'])}": np.isin(np.array(users, dtype=object), np.array(observe(stream, mark["tau"], mark["episode"])[0]["accountid"].unique(), dtype=object)) for mark in marks}})
    if list(data.columns) != spec["event_columns"] or list(nodes.columns) != ["user", *(f"in_{int(m['episode'])}" for m in marks)]:
        raise AssertionError("Tệp trích có cột ngoài danh sách cho phép.")
    for frame, column in ((data, "user"), (data, "content"), (nodes, "user")):
        if not frame[column].map(lambda value: bool(PSEUDONYM.match(value))).all():
            raise AssertionError(f"Cột {column} còn giá trị không phải bí danh.")
    originals = set(map(str, accounts)) | set(map(str, contents))
    if originals & (set(data["user"]) | set(data["content"]) | set(nodes["user"])):
        raise AssertionError("Tệp trích còn giá trị ID gốc.")
    t7 = cfgs["t7"]
    payload = dict(marks=[dict(episode=int(m["episode"]), tau=pd.Timestamp(m["tau"]).isoformat(), layers=list(layers)) for m in marks], crosscheck_episode=spec["crosscheck_episode"], run_episodes=spec["episodes"], event_columns=list(data.columns), node_columns=list(nodes.columns), params=dict(beta_bounds=t7["beta_bounds"], beta_seed=t7["community_seeds"][0], edge_tolerance=t7["edge_tolerance"], brent_xatol=t7["brent_xatol"], seeds=cfgs["p6"]["seeds"], crosscheck_seed=spec["crosscheck_seed"]), labels_included=False)
    return data, nodes, payload, checks


def kaggle_marks(cfgs, checkpoints):
    """Mốc GOC q = 25% (eligible) của đợt kiểm chéo và các đợt chạy trên Kaggle."""
    spec = kaggle_cfg(cfgs)
    marks = io_marks(checkpoints, [cfgs["d1"]["b1_r5"]["q"]])
    wanted = [spec["crosscheck_episode"], *spec["episodes"]]
    chosen = marks.loc[marks["episode"].isin(wanted)].to_dict("records")
    if sorted(int(m["episode"]) for m in chosen) != sorted(wanted) or not all(bool(m["eligible"]) for m in chosen):
        raise AssertionError(f"Thiếu mốc eligible q = 25% cho các đợt {wanted}.")
    return chosen


def outside_repo(path):
    path = Path(path).resolve()
    if ROOT in [path, *path.parents]:
        raise SystemExit(f"{path} phải nằm ngoài repo.")
    return path


def cmd_kaggle_extract(args):
    """Trích + đặt bí danh cho Kaggle (trên máy SV): events.parquet, nodes.parquet, marks.json vào --out (ngoài repo)."""
    cfgs = load_cfgs()
    check_config(cfgs)
    out = outside_repo(args.out)
    spec = cfgs["d1"]["b1_r5"]
    stream, _, _, checkpoints, _ = run_p6_vc.load_campaign(spec["campaign"], cfgs["paths"], cfgs["t7"])
    key = hmac_key(cfgs, create=True)
    data, nodes, payload, checks = extract_frames(stream, kaggle_marks(cfgs, checkpoints), cfgs, key, int(cfgs["p6"]["cap_k_p6"][spec["campaign"]]))
    out.mkdir(parents=True, exist_ok=True)
    data.to_parquet(out / "events.parquet", index=False)
    nodes.to_parquet(out / "nodes.parquet", index=False)
    payload["extract_checks"] = checks
    payload["key_sha256"] = key_sha256(key)
    (out / "marks.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[B1-R5] kaggle-extract: {len(data)} sự kiện, {len(nodes)} tài khoản (bí danh), mốc {[m['episode'] for m in payload['marks']]} → {out}", flush=True)


def wheel_name_version(name):
    parts = Path(name).name.split("-")
    return parts[0].replace("_", "-").lower(), parts[1]


def load_manifest(cfgs):
    path = ROOT / kaggle_cfg(cfgs)["manifest"]
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def save_manifest(cfgs, manifest):
    """Ghi manifest; assert không có bí danh, không có khóa."""
    text = json.dumps(manifest, ensure_ascii=False, indent=1, default=str) + "\n"
    if re.search(r"\d+_[0-9a-f]{64}", text):
        raise AssertionError("Manifest chứa bí danh.")
    path = (ROOT / kaggle_cfg(cfgs)["key_path"]).resolve()
    if path.is_file() and path.read_bytes().hex() in text:
        raise AssertionError("Manifest chứa khóa.")
    target = ROOT / kaggle_cfg(cfgs)["manifest"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


CODE_ARCHIVE = "code.tar.b1r5"


def archive_members(archive):
    """sha256 của từng tệp trong archive mã (để kiểm cả khi Kaggle tự giải nén)."""
    import hashlib
    import tarfile
    with tarfile.open(archive) as handle:
        return {member.name: hashlib.sha256(handle.extractfile(member).read()).hexdigest() for member in handle.getmembers() if member.isfile()}


def cmd_kaggle_pack(args):
    """Thư mục tải lên Kaggle: tệp trích, mã ở tag (git archive: src, configs/t7.json, scripts/kaggle), wheel đúng phiên bản local, b1_r5_kaggle.py, upload_manifest.json; ghi phần tải lên vào kaggle_manifest.json."""
    import shutil
    from importlib import metadata
    cfgs = load_cfgs()
    check_config(cfgs)
    spec = kaggle_cfg(cfgs)
    state = run_p6_vc.git_state() if args.smoke else official_guard(cfgs)
    data, wheels, out = outside_repo(args.data), outside_repo(args.wheels), outside_repo(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} đã có tệp; dùng thư mục trống.")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("events.parquet", "nodes.parquet", "marks.json"):
        shutil.copy2(data / name, out / name)
    archive = out / CODE_ARCHIVE  # đuôi lạ để Kaggle không tự giải nén (Kaggle đã giải nén code.tar ở lần tải 2026-12-10)
    found = subprocess.run(["git", "archive", "--format=tar", "-o", str(archive), "HEAD", "src", "configs/t7.json", "scripts/kaggle"], cwd=ROOT, capture_output=True, text=True)
    if found.returncode:
        raise SystemExit(f"git archive lỗi: {found.stderr}")
    shutil.copy2(ROOT / "scripts" / "kaggle" / "b1_r5_kaggle.py", out / "b1_r5_kaggle.py")
    packages, wanted = {}, {p.lower() for p in spec["packages"]}
    for wheel in sorted(wheels.glob("*.whl")):
        name, version = wheel_name_version(wheel.name)
        if name in wanted:
            if metadata.version(name) != version:
                raise SystemExit(f"Wheel {wheel.name} khác phiên bản local {metadata.version(name)}.")
            shutil.copy2(wheel, out / wheel.name)
            packages[name] = version
    if wanted - set(packages):
        raise SystemExit(f"Thiếu wheel: {sorted(wanted - set(packages))}.")
    files = []
    for path in sorted(out.iterdir()):
        entry = dict(name=path.name, bytes=path.stat().st_size, sha256=file_sha256(path))
        if path.suffix == ".parquet":
            frame = pd.read_parquet(path)
            entry.update(rows=len(frame), columns=list(frame.columns))
        files.append(entry)
    upload = dict(files=files, code_archive=CODE_ARCHIVE, code_files=archive_members(archive), python_minor=list(sys.version_info[:2]), packages=packages, labels_included=False)
    (out / "upload_manifest.json").write_text(json.dumps(upload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    marks = json.loads((data / "marks.json").read_text(encoding="utf-8"))
    manifest = load_manifest(cfgs)
    manifest.update(created_utc=manifest.get("created_utc") or now(), review="Review-2026-12-07 §6.2", episodes=spec["episodes"], crosscheck_episode=spec["crosscheck_episode"], code=dict(commit=state["commit"], tags=state["tags"], code_dirty=state["code_dirty"], archive_name=CODE_ARCHIVE, archive_sha256=file_sha256(archive), archive_files=len(archive_members(archive)), archive_paths=["src", "configs/t7.json", "scripts/kaggle"]), key_sha256=marks["key_sha256"], pseudonym=spec["pseudonym"], uploaded_files=[f for f in files if not f["name"].endswith(".whl")], wheels=[dict(name=f["name"], sha256=f["sha256"]) for f in files if f["name"].endswith(".whl")], upload_manifest_sha256=file_sha256(out / "upload_manifest.json"), extract_checks=marks["extract_checks"], labels_uploaded=False, smoke=bool(args.smoke))
    save_manifest(cfgs, manifest)
    print(f"[B1-R5] kaggle-pack: {len(files)} tệp → {out}; manifest {spec['manifest']}", flush=True)


def load_kaggle_worker():
    import importlib.util
    spec = importlib.util.spec_from_file_location("b1_r5_kaggle", ROOT / "scripts" / "kaggle" / "b1_r5_kaggle.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cmd_kaggle_local(args):
    """Phần local của kiểm chéo: chạy đúng worker của Kaggle trên cùng tệp đã băm (đợt kiểm chéo, seed 42) bằng Python local."""
    import os
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit("Cần PYTHONHASHSEED=0 (như trên Kaggle).")
    report = load_kaggle_worker().worker(outside_repo(args.data), outside_repo(args.out), "crosscheck")
    print(f"[B1-R5] kaggle-local: Kahan {report['kahan_selfcheck']['passed']}, {len(report['results'])} đơn vị → {args.out}", flush=True)


def account_inverse(stream, tau_max, key):
    """bí danh → accountid gốc, tính lại từ dữ liệu gốc + khóa (không lưu) trên đúng tập dùng khi trích: tài khoản của D(τ_max) (thứ hạng phụ thuộc tập này)."""
    history, _ = observe(stream, tau_max)
    return {alias: original for original, alias in pseudonym_map(history["accountid"].tolist(), key, "account").items()}


def mapped_partition(path, inverse):
    """Phân hoạch theo bí danh (user, cluster) → list[set] ID gốc theo thứ tự cụm."""
    frame = pd.read_parquet(path)
    if not frame["user"].isin(list(inverse)).all():
        raise AssertionError(f"{Path(path).name}: có bí danh không ánh xạ được.")
    frame = frame.assign(original=frame["user"].map(inverse))
    return [set(part["original"]) for _, part in frame.groupby("cluster", sort=True)]


def original_unit(cfgs, stream, mark, seed, campaign):
    """Đợt kiểm chéo bằng ID gốc trên máy SV (đúng đường p6_rows main): β, trọng số cạnh theo lớp, phân hoạch."""
    from src.eval.t7_checkpoints import build_b1_graphs, checkpoint_pairs, leiden_multiplex
    t7 = cfgs["t7"]
    events, layers, _ = mark_events("GOC", stream, mark, cfgs, campaign)
    history, _ = observe(stream, mark["tau"], mark["episode"])
    nodes = sorted(history["accountid"].unique())
    graphs, info = build_b1_graphs(checkpoint_pairs(events, layers, mark["tau"]), nodes, True, mark["tau"], tuple(t7["beta_bounds"]), t7["community_seeds"][0], t7["edge_tolerance"], t7["brent_xatol"])
    partition = leiden_multiplex(graphs, nodes, seed, [info[layer]["edges_author"] for layer in layers])
    weights = {layer: np.array([w for *_, w in graph.edges(data="weight")], dtype=np.float64) for layer, graph in zip(layers, graphs)}
    return dict(beta_by_layer={layer: repr(float(info[layer]["beta"])) for layer in layers}, weights=weights, partition=partition)


def unit_scores(partition, population, truth, cfgs):
    """F1*, mức sàn, G, G vượt null (null_stats của NULL) của một phân hoạch."""
    ng = cfgs["d1"]["null_g"]
    f1 = partition_metrics(partition, population, truth)["f1_star"]
    stats = null_stats(partition, population, truth, f1, ng["n_perm"], ng["seed"], ng["quantile"], ng["tolerance"])
    return dict(f1_star=float(f1), floor=float(stats["floor"]), G=float(stats["g_observed"]), G_excess=float(stats["g_excess"]))


def compare_weights(left, right):
    """(cùng lớp và cùng số cạnh, max |Δ|, trùng bit) của hai dict lớp → mảng trọng số."""
    same = set(left) == set(right) and all(left[x].shape == right[x].shape for x in left)
    diff = max((float(np.abs(left[x] - right[x]).max()) for x in left if same and len(left[x])), default=0.0)
    return same, diff, bool(same and all(np.array_equal(left[x], right[x]) for x in left))


def cmd_kaggle_crosscheck(args):
    """Điều kiện 7 trên đợt kiểm chéo (GOC 13, seed 42): (a) Kaggle ↔ local cùng tệp băm: β, trọng số cạnh (mảng float, không ID), F1* (tính trên máy SV từ phân hoạch) |Δ| ≤ 1e-9; Kahan self-check trên Kaggle đạt. (b) bản băm giữ thứ tự ↔ ID gốc trên máy SV: β, cạnh, phân hoạch, F1*, G, G vượt null phải trùng."""
    cfgs = load_cfgs()
    check_config(cfgs)
    spec, campaign = kaggle_cfg(cfgs), cfgs["d1"]["b1_r5"]["campaign"]
    kaggle_dir, local_dir = outside_repo(args.kaggle), outside_repo(args.local)
    episode, seed, tolerance = spec["crosscheck_episode"], spec["crosscheck_seed"], spec["tolerance"]
    stream, _, _, checkpoints, _ = run_p6_vc.load_campaign(campaign, cfgs["paths"], cfgs["t7"])
    mark = next(m for m in kaggle_marks(cfgs, checkpoints) if int(m["episode"]) == episode)
    inverse = account_inverse(stream, max(m["tau"] for m in kaggle_marks(cfgs, checkpoints)), hmac_key(cfgs))
    history, current = observe(stream, mark["tau"], mark["episode"])
    population, truth = set(current["accountid"]), set(current.loc[~current["is_control"], "accountid"])
    runs = {}
    for name, folder in (("kaggle", kaggle_dir), ("local", local_dir)):
        report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        unit = next(r for r in report["results"] if r["episode"] == episode and r["seed"] == seed)
        runs[name] = dict(report=report, unit=unit, partition=mapped_partition(folder / f"partition_{episode}_{seed}.parquet", inverse), weights={layer: np.load(folder / f"weights_{episode}_{layer}.npy") for layer in unit["beta_by_layer"]})
    k, l = runs["kaggle"], runs["local"]
    beta_diff = max(abs(float(k["unit"]["beta_by_layer"][x]) - float(l["unit"]["beta_by_layer"][x])) for x in k["unit"]["beta_by_layer"])
    same_shape, weight_diff, weight_exact = compare_weights(k["weights"], l["weights"])
    score_k, score_l = unit_scores(k["partition"], population, truth, cfgs), unit_scores(l["partition"], population, truth, cfgs)
    part_a = dict(kahan_selfcheck_kaggle=bool(k["report"]["kahan_selfcheck"]["passed"]), beta_max_abs_diff=beta_diff, beta_exact=k["unit"]["beta_by_layer"] == l["unit"]["beta_by_layer"], weights_same_shape=same_shape, weights_max_abs_diff=weight_diff, weights_exact=weight_exact, f1_abs_diff=abs(score_k["f1_star"] - score_l["f1_star"]), partition_equal=k["partition"] == l["partition"], python_kaggle=k["report"]["python"], python_local=l["report"]["python"])
    part_a["passed"] = bool(part_a["kahan_selfcheck_kaggle"] and beta_diff <= tolerance and same_shape and weight_diff <= tolerance and part_a["f1_abs_diff"] <= tolerance)
    original = original_unit(cfgs, stream, mark, seed, campaign)
    score_o = unit_scores(original["partition"], population, truth, cfgs)
    same_shape_b, weight_diff_b, weight_exact_b = compare_weights(original["weights"], l["weights"])
    part_b = dict(beta_exact=original["beta_by_layer"] == l["unit"]["beta_by_layer"], beta_max_abs_diff=max(abs(float(original["beta_by_layer"][x]) - float(l["unit"]["beta_by_layer"][x])) for x in original["beta_by_layer"]), weights_same_shape=same_shape_b, weights_max_abs_diff=weight_diff_b, weights_exact=weight_exact_b, partition_equal=original["partition"] == l["partition"], n_clusters_original=len(original["partition"]), n_clusters_hashed=len(l["partition"]), **{f"{name}_abs_diff": abs(score_o[name] - score_l[name]) for name in ("f1_star", "G", "G_excess")})
    part_b["identical"] = bool(part_b["beta_exact"] and weight_exact_b and part_b["partition_equal"] and all(part_b[f"{n}_abs_diff"] == 0 for n in ("f1_star", "G", "G_excess")))
    result = dict(episode=episode, seed=seed, tolerance=tolerance, kaggle_vs_local=part_a, hashed_vs_original=part_b, created_utc=now(), note="Chỉ cờ và độ lệch; không ID, không giá trị F1*.")
    (kaggle_dir / "kaggle_crosscheck.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    manifest = load_manifest(cfgs)
    manifest["crosscheck"] = result
    save_manifest(cfgs, manifest)
    print(f"[B1-R5] kaggle-crosscheck: Kaggle↔local {'ĐẠT' if part_a['passed'] else 'LỆCH'} (β {beta_diff:.1e}, trọng số {weight_diff:.1e}, F1* {part_a['f1_abs_diff']:.1e}); băm↔gốc {'TRÙNG' if part_b['identical'] else 'KHÁC'}", flush=True)
    if not part_a["passed"]:
        raise SystemExit(1)


def cmd_kaggle_import(args):
    """Ánh xạ ngược phân hoạch Kaggle (GOC 16, 24, seed 42–44) trên máy SV; F1*, mức sàn, G và null (1.000 hoán vị, seed 0) bằng đúng hàm đang dùng; ghi shard nhãn kaggle (dòng P6 như p6_rows, dòng null, shard.json, crosscheck_kaggle.json)."""
    from src.eval.p6_variants import COLUMNS, make_row, unit_key
    cfgs = load_cfgs()
    check_config(cfgs)
    spec, campaign = kaggle_cfg(cfgs), cfgs["d1"]["b1_r5"]["campaign"]
    kaggle_dir = outside_repo(args.kaggle)
    shard = shard_root(args.shard_dir)
    state = run_p6_vc.git_state() if args.smoke else official_guard(cfgs)
    cross = json.loads((kaggle_dir / "kaggle_crosscheck.json").read_text(encoding="utf-8"))
    if not cross["kaggle_vs_local"]["passed"]:
        raise SystemExit("TỪ CHỐI: kiểm chéo Kaggle ↔ local chưa đạt.")
    if not cross["hashed_vs_original"]["identical"] and not args.allow_order_difference:
        raise SystemExit("TỪ CHỐI: bản băm khác bản ID gốc ở đợt kiểm chéo; chờ GVHD (--allow-order-difference khi đã có quyết định).")
    report = json.loads((kaggle_dir / "metrics.json").read_text(encoding="utf-8"))
    env = json.loads((kaggle_dir / "env.json").read_text(encoding="utf-8")) if (kaggle_dir / "env.json").is_file() else {}
    stream, _, _, checkpoints, _ = run_p6_vc.load_campaign(campaign, cfgs["paths"], cfgs["t7"])
    marks = {int(m["episode"]): m for m in kaggle_marks(cfgs, checkpoints)}
    key, digest_ = hmac_key(cfgs), digest(cfgs)
    inverse = account_inverse(stream, max(m["tau"] for m in marks.values()), key)
    units = [r for r in report["results"] if r["episode"] in spec["episodes"]]
    expected = {(e, s) for e in spec["episodes"] for s in cfgs["p6"]["seeds"]}
    if {(r["episode"], r["seed"]) for r in units} != expected:
        raise SystemExit(f"Kết quả Kaggle thiếu đơn vị: có {sorted((r['episode'], r['seed']) for r in units)}.")
    update_shard_json(shard, cfgs, state, "kaggle", args.smoke)
    recorder = NullRecorder(shard / cfgs["d1"]["b1_r5"]["null_file"], cfgs, digest_)
    path = shard / "P6" / f"results_{campaign}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = read_shard(path) if path.is_file() else set()
    n_seeds = len(cfgs["p6"]["seeds"])
    for unit in units:
        mark = marks[unit["episode"]]
        partition = mapped_partition(kaggle_dir / f"partition_{unit['episode']}_{unit['seed']}.parquet", inverse)
        history, current = observe(stream, mark["tau"], mark["episode"])
        nodes = set(history["accountid"].unique())
        if set().union(*partition) != nodes or sum(map(len, partition)) != len(nodes):
            raise AssertionError(f"Phân hoạch Kaggle đợt {unit['episode']} không phủ đúng nút của D(τ).")
        population, truth = set(current["accountid"]), set(current.loc[~current["is_control"], "accountid"])
        recorder("P6", campaign, stream, mark, "main", unit["seed"], partition)
        row = make_row("P6", campaign, "main", "B1_chuan", mark, unit["seed"], digest_, partition_metrics(partition, population, truth), (unit["pairs_s"] + unit["graphs_s"]) / n_seeds + unit["leiden_s"], {f"beta_{layer}": float(beta) for layer, beta in unit["beta_by_layer"].items()})
        if unit_key(row) not in done:
            append_rows(path, [row], COLUMNS)
            done.add(unit_key(row))
        update_shard_json(shard, cfgs, state, "kaggle", args.smoke, dict(protocol="GOC", episode=unit["episode"], seeds=[unit["seed"]], eligible=True, source="kaggle", kaggle_peak_rss_mb=unit["peak_rss_mb"], kaggle_seconds=round(unit["pairs_s"] + unit["graphs_s"] + unit["leiden_s"], 1), kaggle_python=report["python"], kaggle_env=env, status="finished", ended_utc=now()))
        print(f"[B1-R5] kaggle-import: GOC {unit['episode']} seed {unit['seed']} → {path.name}", flush=True)
    run_p6_vc.write_json_atomic(shard / "crosscheck_kaggle.json", dict(label="kaggle", passed=True, commit=state["commit"], smoke=bool(args.smoke), source="kaggle_crosscheck.json (Review-2026-12-07 §6.2 điều kiện 7)", kaggle_vs_local=cross["kaggle_vs_local"], hashed_vs_original=cross["hashed_vs_original"]))


PSEUDONYM_NOTE = "Tiền tố thứ hạng làm lộ thứ tự từ điển của hashtag và URL. Lần sau bỏ tiền tố cho ID nội dung hoặc xếp theo HMAC; nếu thứ tự làm đổi kết quả thì kiểm chéo như điều kiện 7."


def kaggle_visibility(args, manifest):
    """NH24 (Review-2026-12-12 §4): trạng thái dataset/notebook trên Kaggle do SV xác nhận; None nếu không truyền tham số nào."""
    values = [getattr(args, name, None) for name in ("dataset_visibility", "notebook_visibility", "visibility_confirmed_at")]
    if not any(values):
        return None
    if not all(values):
        raise SystemExit("TỪ CHỐI: cần đủ --dataset-visibility, --notebook-visibility, --visibility-confirmed-at.")
    dataset, notebook, confirmed = values
    deleted = manifest.get("deleted_at")
    if not deleted:
        raise SystemExit("TỪ CHỐI: manifest chưa có deleted_at.")
    return dict(dataset=dataset, notebook=notebook, source=f"SV xác nhận {confirmed}; không có ảnh chụp trạng thái", status=f"SV tự xác nhận; dataset và notebook đã xóa ngày {deleted[:10]} nên không kiểm lại được.")


def local_run_skipped(cfgs):
    """NH24 (Review-2026-12-12 §4): lý do không chạy cục bộ các đợt chạy trên Kaggle; số lấy từ d1.json và shard.json đã commit, không chạy lại."""
    spec = cfgs["d1"]["b1_r5"]
    episodes, share = spec["kaggle"]["episodes"], spec["limits"]["memory_share_of_available"]
    estimates = {f"GOC{episode}": spec["memory_model"]["estimates_mb"][f"GOC{episode}"] for episode in episodes}
    shard = f"{spec['output_root']}/shards/local/shard.json"
    runs = json.loads((ROOT / shard).read_text(encoding="utf-8"))["invocations"]
    available = [run["available_ram_mb_before"] for run in runs]
    days = ", ".join(sorted({run["started_utc"][:10] for run in runs}))
    limit = round(share * max(available))
    return dict(
        episodes=episodes, protocol="GOC", rule=f"Bảo vệ bộ nhớ: dừng trước khi ghép cặp nếu bộ nhớ dự kiến > {share:.0%} RAM trống.",
        estimates_mb=estimates, limit_share=share, available_ram_mb=None,
        available_ram_mb_local_runs=dict(min=min(available), max=max(available), measured=f"trước các lượt chạy cục bộ ngày {days}", source=shard),
        limit_mb_at_max=limit, exceeds_limit={name: value > limit for name, value in estimates.items()},
        sources=[f"{CONFIG_DIR}/d1.json: b1_r5.memory_model, b1_r5.limits, b1_r5.sv_decisions mục 6, b1_r5.deviations (Bảo vệ bộ nhớ; Điều kiện 8)", shard],
        note=f"GOC {', '.join(map(str, episodes))} chạy trên Kaggle theo 8 điều kiện; deviations của d1.json ghi \"~6,5 GB\" nhưng không có số đo gốc đi kèm.")


def cmd_kaggle_manifest(args):
    """Bổ sung manifest Kaggle: môi trường, thời gian, RSS đỉnh từ kết quả tải về (--kaggle), thời điểm tải lên, thời điểm xóa (chỉ khi có ảnh xác nhận), trạng thái Private/Public, lý do không chạy cục bộ, ghi chú bí danh (NH24)."""
    cfgs = load_cfgs()
    manifest = load_manifest(cfgs)
    if args.kaggle:
        folder = outside_repo(args.kaggle)
        report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        env = json.loads((folder / "env.json").read_text(encoding="utf-8"))
        manifest.setdefault("kaggle_runs", {})[env["mode"]] = dict(env=env, units=[{k: r[k] for k in ("episode", "seed", "n_nodes", "n_events", "pairs_by_layer", "edges_by_layer", "beta_by_layer", "n_clusters", "pairs_s", "graphs_s", "leiden_s", "peak_rss_mb")} for r in report["results"]], kahan_selfcheck=report["kahan_selfcheck"])
    if args.uploaded_at:
        manifest["uploaded_at"] = args.uploaded_at
    if args.deleted_at:
        if not args.screenshot or not Path(args.screenshot).is_file():
            raise SystemExit("TỪ CHỐI: deleted_at cần --screenshot trỏ tới ảnh xác nhận đã xóa (tệp có thật).")
        shot = Path(args.screenshot).resolve()
        manifest.update(deleted_at=args.deleted_at, deletion_screenshot=dict(path=str(shot.relative_to(ROOT)).replace("\\", "/") if ROOT in shot.parents else str(shot), sha256=file_sha256(shot)))
    visibility = kaggle_visibility(args, manifest)
    if visibility:
        manifest["kaggle_visibility"] = visibility
    if getattr(args, "local_skip_reason", None):
        manifest["local_run_skipped"] = local_run_skipped(cfgs)
    if getattr(args, "pseudonym_note", None):
        manifest["pseudonym_note"] = PSEUDONYM_NOTE
    save_manifest(cfgs, manifest)
    print(f"[B1-R5] kaggle-manifest: {kaggle_cfg(cfgs)['manifest']} (uploaded_at={manifest.get('uploaded_at')}, deleted_at={manifest.get('deleted_at')})", flush=True)


def cmd_kaggle_cleanup_check(args):
    """In việc SV phải làm để xóa (điều kiện 5) và trạng thái manifest."""
    cfgs = load_cfgs()
    manifest = load_manifest(cfgs)
    steps = ["Kaggle → Datasets → dataset B1-R5 → Settings → Delete (xóa mọi phiên bản).", "Kaggle → Code → notebook B1-R5 → Versions: xóa mọi phiên bản, gồm cả output; rồi Delete notebook.", "Chụp màn hình xác nhận dataset và notebook không còn (Your Work); lưu ảnh.", "Xóa thư mục tải lên và thư mục kết quả Kaggle trên máy (sau kaggle-import); giữ khóa HMAC.", "Chạy: run_b1_r5 kaggle-manifest --deleted-at <ISO> --screenshot <ảnh>."]
    for number, step in enumerate(steps, 1):
        print(f"{number}. {step}", flush=True)
    print(f"Trạng thái: uploaded_at={manifest.get('uploaded_at')}, deleted_at={manifest.get('deleted_at')}, ảnh={manifest.get('deletion_screenshot', {}).get('path')}", flush=True)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    estimate = sub.add_parser("estimate", help="Ước tính runtime và bộ nhớ (chạy thật đợt lớn nhất/nhỏ nhất, 1 seed) vào --output-root tạm.")
    estimate.add_argument("--output-root", required=True)
    estimate.add_argument("--protocol", choices=["GOC", "VC"], default=None, help="Chỉ ước tính một giao thức (mặc định cả hai).")
    estimate.add_argument("--count-pairs", action="store_true", help="Chỉ đếm số cặp theo (giao thức, đợt) q = 25%%, không dựng bảng cặp, không chạy Leiden.")
    estimate.add_argument("--verify-episodes", type=json.loads, default=None, help='Với --count-pairs: dựng bảng cặp thật ở các đợt này để kiểm số đếm và đo byte/cặp, vd. \'{"GOC": [12], "VC": [12]}\'.')
    estimate.add_argument("--with-catalonia", action="store_true", help="Với --count-pairs: đếm thêm mốc P6 (q = 25%%, 100%%) của Catalonia làm mốc bộ nhớ.")
    run = sub.add_parser("run", help="Chạy đơn vị B1 (GOC = job P6 main, VC = job VC) kèm null vào --shard-dir; luôn --resume.")
    run.add_argument("--shard-dir", required=True, help="Thư mục shard ngoài reports/ (gộp vào reports/T9c/B1 bằng merge).")
    run.add_argument("--units", default=None, help="Tệp plan/đơn vị: '<GOC|VC> <đợt> <seed|-> [mem_mb=… p50_h=… p90_h=…]' mỗi dòng.")
    run.add_argument("--protocol", choices=["GOC", "VC"], default=None)
    run.add_argument("--episodes", nargs="+", type=int, default=None)
    run.add_argument("--seeds", nargs="+", type=int, default=None)
    run.add_argument("--exclude-episodes", nargs="+", type=int, default=None, help="Bỏ các đợt này (vd. 16 24 chạy trên Kaggle).")
    run.add_argument("--host-label", default=None)
    run.add_argument("--resume", action="store_true", help="Giữ cho tương thích lệnh; run luôn chạy tiếp theo khóa.")
    run.add_argument("--smoke", action="store_true", help="Chạy khói: cho phép code_dirty, shard bị merge từ chối.")
    run.add_argument("--no-memory-guard", action="store_true", help="Bỏ bảo vệ bộ nhớ (chỉ khi SV đồng ý).")
    cross = sub.add_parser("crosscheck", help="Tính lại các đơn vị tham chiếu trên máy này và so với tests/fixtures/b1r5_crosshost_ref.json.")
    cross.add_argument("--shard-dir", default=None)
    cross.add_argument("--host-label", default=None)
    cross.add_argument("--smoke", action="store_true")
    cross.add_argument("--write-ref", action="store_true", help="Chỉ local, trước tag: ghi tệp tham chiếu.")
    merge = sub.add_parser("merge", help="Gộp một shard đã chạy chính thức vào reports/T9c/B1.")
    merge.add_argument("--from", dest="source", required=True)
    merge.add_argument("--label", default=None)
    k = sub.add_parser("kaggle-extract", help="Trích + bí danh giữ thứ tự cho Kaggle (GOC 13, 16, 24).")
    k.add_argument("--out", required=True)
    k = sub.add_parser("kaggle-pack", help="Thư mục tải lên Kaggle (tệp trích, mã ở tag, wheel, manifest).")
    k.add_argument("--data", required=True)
    k.add_argument("--wheels", required=True)
    k.add_argument("--out", required=True)
    k.add_argument("--smoke", action="store_true")
    k = sub.add_parser("kaggle-local", help="Worker Kaggle chạy local trên cùng tệp băm (phần local của kiểm chéo).")
    k.add_argument("--data", required=True)
    k.add_argument("--out", required=True)
    k = sub.add_parser("kaggle-crosscheck", help="Điều kiện 7: Kaggle ↔ local (tệp băm) và băm ↔ ID gốc trên GOC 13.")
    k.add_argument("--kaggle", required=True)
    k.add_argument("--local", required=True)
    k = sub.add_parser("kaggle-import", help="Ánh xạ ngược phân hoạch Kaggle, tính F1*, G, null; ghi shard kaggle.")
    k.add_argument("--kaggle", required=True)
    k.add_argument("--shard-dir", required=True)
    k.add_argument("--smoke", action="store_true")
    k.add_argument("--allow-order-difference", action="store_true", help="Chỉ khi GVHD đã quyết cho bản băm khác bản ID gốc.")
    k = sub.add_parser("kaggle-manifest", help="Bổ sung manifest Kaggle (môi trường, thời gian, tải lên, xóa + ảnh).")
    k.add_argument("--kaggle", default=None)
    k.add_argument("--uploaded-at", default=None)
    k.add_argument("--deleted-at", default=None)
    k.add_argument("--screenshot", default=None)
    k.add_argument("--dataset-visibility", choices=["Private", "Public"], default=None, help="Trạng thái dataset khi còn trên Kaggle (SV xác nhận).")
    k.add_argument("--notebook-visibility", choices=["Private", "Public"], default=None, help="Trạng thái notebook khi còn trên Kaggle (SV xác nhận).")
    k.add_argument("--visibility-confirmed-at", type=lambda text: datetime.strptime(text, "%Y-%m-%d").date().isoformat(), default=None, help="Ngày SV xác nhận (YYYY-MM-DD).")
    k.add_argument("--local-skip-reason", action="store_true", help="Ghi lý do không chạy cục bộ các đợt chạy trên Kaggle.")
    k.add_argument("--pseudonym-note", action="store_true", help="Ghi chú về tiền tố thứ hạng của bí danh.")
    sub.add_parser("kaggle-cleanup-check", help="Việc phải làm để xóa trên Kaggle và trạng thái manifest.")
    equivalence = sub.add_parser("equivalence", help="Phương án 2 trên dữ liệu thật: bảng cặp cũ = mới, F1* Catalonia/Iran_5 trùng kết quả đã commit.")
    equivalence.add_argument("--campaigns", nargs="*", default=["Catalonia", "Iran_5"])
    equivalence.add_argument("--russia-episodes", type=json.loads, default={"GOC": [12, 13], "VC": [12, 13]})
    summarize = sub.add_parser("summarize", help="So sánh q = 25%% (đường D1) và tổng hợp null.")
    summarize.add_argument("--output-root", default=None, help="Chạy khói: đọc/ghi thư mục tạm; kiểm tra (c) chỉ ghi nhận.")
    verify = sub.add_parser("verify", help="Mọi kiểm tra sau lượt chạy chính thức.")
    verify.add_argument("--output-root", default=None)
    args = parser.parse_args(argv)
    if args.command == "crosscheck" and not args.write_ref and not args.shard_dir:
        raise SystemExit("crosscheck cần --shard-dir (hoặc --write-ref).")
    return args


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        console.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    {"estimate": cmd_estimate, "run": cmd_run, "crosscheck": cmd_crosscheck, "merge": cmd_merge, "equivalence": cmd_equivalence, "kaggle-extract": cmd_kaggle_extract, "kaggle-pack": cmd_kaggle_pack, "kaggle-local": cmd_kaggle_local, "kaggle-crosscheck": cmd_kaggle_crosscheck, "kaggle-import": cmd_kaggle_import, "kaggle-manifest": cmd_kaggle_manifest, "kaggle-cleanup-check": cmd_kaggle_cleanup_check, "summarize": cmd_summarize, "verify": cmd_verify}[args.command](args)


if __name__ == "__main__":
    main()
