"""NH22 (Review-2026-12-05 §4, §6.6): đếm cặp Δt = 0 theo lớp và chế độ trên các luồng của T13, đối chiếu với việc B1-gốc và B1-chuẩn trùng chỉ số.

Tái tạo thế giới, luồng và mốc bằng đúng hàm của run_t13; ghép cặp bằng checkpoint_pairs như B1 (keep_zero = True). Không chạy lại β, Leiden, B1, B0, TRIV hay null.
Dừng ngay nếu mốc tái tạo không khớp 100% t13_results.csv (n_io, n_ctrl, tau, eligible, loại mốc, tau_rel_t0).
"Trùng" chỉ là trùng chỉ số, vì t13_results.csv không lưu phân hoạch. Đầu ra chỉ có số tổng hợp, không có accountid hay content_id.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.run_t13 import PATHS, START, events_p1, events_seconds, load_config as load_t13, make_marks, mark_key, seconds_stream, world_background, world_jobs, world_t0  # noqa: E402
from scripts.run_t7 import git_info, package_versions  # noqa: E402
from scripts.summarize_null_t13 import to_json  # noqa: E402
from scripts.summarize_t13 import mark_id  # noqa: E402
from src.eval.protocol_v3 import f1_floor, normalized_gain  # noqa: E402
from src.eval.t7_checkpoints import checkpoint_pairs, format_tau, observe  # noqa: E402
from src.eval.w1 import config_matches_tag, run_args  # noqa: E402

COMBO = ["mode", "p1_methods"]
MARK_KEY = ["scenario", "mode", "p1_methods", "data_seed", "checkpoint_type", "q", "tau"]
MARK_INFO = ["tau_rel_t0", "eligible", "pre_t0"]
LABELS = ["io_io", "io_ctrl", "ctrl_ctrl"]
LABEL_COLUMNS = [f"n_zero_pairs_{label}" for label in LABELS]
COUNT_COLUMNS = ["n_pairs", "n_zero_pairs", "n_edges", "n_edges_zero_only", "n_edges_any_zero", *LABEL_COLUMNS]
PAIR_COLUMNS = [*MARK_KEY, *MARK_INFO, "layer", "n_io", "n_ctrl", "n_pairs", "n_zero_pairs", "share_zero_pairs", "n_edges", "n_edges_zero_only", "n_edges_any_zero", *LABEL_COLUMNS, "n_zero_pairs_tol"]
IDENTITY_FLAGS = ["f1_identical", "b1_identical", "metrics_beta_identical"]
IDENTITY_COLUMNS = [*MARK_KEY, *MARK_INFO, "has_zero_pairs", "has_zero_only_edges", *IDENTITY_FLAGS, "f1_goc", "f1_chuan", "g_goc", "g_chuan"]
OUTPUTS = dict(pairs="nh22_pairs_by_mark.csv", identity="nh22_identity.csv", summary="nh22_summary.csv", result="nh22.json", run="run.json")
ID_PATTERN = re.compile(r"accountid|content_id|user_id|\ba\d{5}\b|\b(?:hashtag|retweet|mention|url)_\d+")
DEVIATIONS = [
    "Thêm khóa nh22_config cạnh nh22_output_dir trong configs/paths.json (SV đồng ý 2026-12-12).",
    "Giữ 237 mốc pre_t0 không eligible vì T13 đã chạy B1 ở đó (như NULL); bảng chính chỉ dùng mốc eligible, mốc này báo riêng (SV 2026-12-12).",
    "Dung sai kiểm Δt = 0 ở p1 = off là 1e-3 phút thay cho 1e-9 (1e-9 nhỏ hơn bước số thực 3,7e-9 phút nên không kiểm được gì) (SV 2026-12-12).",
    "b1_identical dùng 10 chỉ số, kèm f1_identical và metrics_beta_identical (SV 2026-12-12).",
    "layer = all trong nh22_summary.csv là tổng 4 lớp của một mốc; cạnh (u, v) ở hai lớp đếm hai lần.",
]


def load_nh22_config():
    return json.loads((ROOT / PATHS["nh22_config"]).read_text(encoding="utf-8"))


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_hashes(folder):
    """SHA-256 của mọi tệp trong thư mục, để kiểm reports/T13 không đổi."""
    folder = Path(folder)
    return {path.relative_to(folder).as_posix(): sha256_file(path) for path in sorted(folder.rglob("*")) if path.is_file()}


# --- Đếm ---
def count_layer(pairs, is_control, tolerance=None):
    """Số đếm của một lớp từ EdgePairs; is_control: {ID: bool} chỉ để phân loại hai đầu cạnh. tolerance (phút): đếm thêm |Δt| < tolerance, phải bằng số cặp Δt == 0."""
    delta = np.asarray(pairs.delta)
    zero = delta == 0
    edge = np.repeat(np.arange(pairs.n_edges), pairs.counts)
    zeros = np.bincount(edge[zero], minlength=pairs.n_edges)
    control = np.array([bool(is_control[user]) for user in pairs.ids], dtype=np.int64)
    kind = control[pairs.edge_u] + control[pairs.edge_v] if pairs.n_edges else np.zeros(0, dtype=np.int64)
    n_tol = None if tolerance is None else int((np.abs(delta) < tolerance).sum())
    if n_tol is not None and n_tol != int(zero.sum()):
        raise AssertionError(f"Số cặp |Δt| < {tolerance} ({n_tol}) khác số cặp Δt == 0 ({int(zero.sum())}).")
    out = dict(n_pairs=len(pairs), n_zero_pairs=int(zero.sum()), share_zero_pairs=float(zero.mean()) if len(pairs) else np.nan)
    out.update(n_edges=pairs.n_edges, n_edges_zero_only=int((zeros == pairs.counts).sum()), n_edges_any_zero=int((zeros > 0).sum()))
    out.update({column: int(zeros[kind == index].sum()) for index, column in enumerate(LABEL_COLUMNS)})
    return dict(out, n_zero_pairs_tol=pd.NA if n_tol is None else n_tol)


# --- Tái tạo mốc của T13 ---
def load_t13_rows(path, t13, leiden_seed):
    """Các dòng B1 của t13_results.csv (shape và mean chính) ở Leiden seed đã chốt, cộng các dòng seed NaN của mốc không chạy mô hình."""
    frame = pd.read_csv(path, float_precision="round_trip", low_memory=False)
    keep = frame["method"].isin(["B1_goc", "B1_chuan"]) & (frame["seed"].eq(leiden_seed) | frame["seed"].isna())
    keep &= frame["gamma_shape"].eq(float(t13["world"]["gamma_shape"])) & frame["world_mean"].eq(float(t13["world"]["mean_actions_per_day"]))
    return frame.loc[keep].reset_index(drop=True)


def check_marks(marks, rows, where):
    """Mốc tái tạo phải khớp 100% các dòng T13 của từng phương pháp B1; trả số mốc đã so."""
    mine = {mark_key(mark): mark for mark in marks.to_dict("records")}
    for method in ("B1_goc", "B1_chuan"):
        theirs = {mark_key(row): row for row in rows.loc[rows["method"].eq(method)].to_dict("records")}
        if set(theirs) != set(mine) or len(mine) != len(marks):
            raise RuntimeError(f"{where}/{method}: tập mốc khác T13 (chỉ T13: {sorted(set(theirs) - set(mine))}; chỉ NH22: {sorted(set(mine) - set(theirs))}).")
        for key, mark in mine.items():
            row = theirs[key]
            same = all(mark[name] == row[name] for name in ("n_io", "n_ctrl", "eligible", "checkpoint_type"))
            same &= bool(np.isclose(mark["tau_rel_t0"], row["tau_rel_t0"], rtol=0, atol=1e-9, equal_nan=True))
            if not same:
                raise RuntimeError(f"{where}/{method}: mốc {key} không khớp T13.")
    return len(marks)


def count_seed(data_seed, t13, t13_rows, tolerance, scenarios=None, combos=None):
    """Một data seed: (dòng đếm theo mốc × lớp, số mốc đã so với T13). scenarios, combos: tập con cho test."""
    wcfg = dict(t13["world"])
    shape, layers = float(wcfg["gamma_shape"]), t13["layers"]
    background = world_background(data_seed, shape, wcfg)
    rows, n_checked = [], 0
    for sim in t13["scenarios"] if scenarios is None else scenarios:
        world, world_meta, modes = world_jobs(data_seed, sim, shape, wcfg, t13, background)
        coord_times = START + pd.to_timedelta(world.loc[world["is_coord_action"], "t"].to_numpy(np.int64), unit="s")
        for mode, p1 in t13["runs"]["b1"] if combos is None else combos:
            p1_on = p1 == "on"
            stream = modes[mode][2]["stream"] if p1_on else seconds_stream(modes[mode][2]["stream"])
            marks = make_marks(stream, coord_times, world_t0(world_meta), t13["marks"], p1_on)
            marks = marks.loc[marks["checkpoint_type"].ne("full_7d")]
            theirs = t13_rows.loc[t13_rows["scenario"].eq(f"sim{sim}") & t13_rows["mode"].eq(mode) & t13_rows["p1_methods"].eq(p1) & t13_rows["data_seed"].eq(data_seed)]
            n_checked += check_marks(marks, theirs, f"sim{sim}/{mode}/p1{p1}/{data_seed}")
            is_control = stream.groupby("accountid")["is_control"].first().to_dict()
            events_fn = events_p1(layers) if p1_on else events_seconds
            for mark in marks.loc[marks["eligible"] | marks["pre_t0"]].to_dict("records"):
                history, _ = observe(stream, mark["tau"], mark["episode"])
                info = dict(scenario=f"sim{sim}", mode=mode, p1_methods=p1, data_seed=int(data_seed), checkpoint_type=mark["checkpoint_type"], q=mark["q"], tau=format_tau(mark["tau"]), tau_rel_t0=mark["tau_rel_t0"], eligible=bool(mark["eligible"]), pre_t0=bool(mark["pre_t0"]), n_io=mark["n_io"], n_ctrl=mark["n_ctrl"])
                for layer, pairs in checkpoint_pairs(events_fn(history), layers, mark["tau"]).items():
                    rows.append(dict(info, layer=layer, **count_layer(pairs, is_control, None if p1_on else tolerance)))
    return rows, n_checked


# --- Đối chiếu B1-gốc với B1-chuẩn ---
def identity_table(pairs, t13_rows, ncfg):
    """Một dòng mỗi mốc B1 đã chạy; trả (bảng, beta_bitwise: β trùng từng bit, cùng thứ tự dòng)."""
    icfg = ncfg["identity"]
    metrics, betas = icfg["b1_identical"], icfg["metrics_beta_identical_extra"]
    grouped = pairs.groupby(MARK_KEY, dropna=False, sort=False)
    marks = grouped[[*MARK_INFO, "n_io", "n_ctrl"]].first().join(grouped[["n_zero_pairs", "n_edges_zero_only"]].sum()).reset_index()
    ran = t13_rows.loc[t13_rows["seed"].eq(ncfg["scope"]["leiden_seed"])]
    merged = marks
    for side in ("goc", "chuan"):
        values = ran.loc[ran["method"].eq(f"B1_{side}"), [*MARK_KEY, *metrics, *betas]].rename(columns={column: f"{column}_{side}" for column in (*metrics, *betas)})
        merged = merged.merge(values, on=MARK_KEY, how="left", validate="one_to_one", indicator=f"in_{side}")
    if not (merged["in_goc"].eq("both") & merged["in_chuan"].eq("both")).all():
        raise RuntimeError("Có mốc không tìm thấy dòng B1 trong t13_results.csv.")
    a, b = (merged[[f"{column}_{side}" for column in (*metrics, *betas)]].to_numpy(dtype=float) for side in ("goc", "chuan"))
    both_nan = np.isnan(a) & np.isnan(b)
    same = both_nan | (np.abs(a - b) <= icfg["tolerance"])
    floor = f1_floor(merged["n_io"], merged["n_ctrl"])
    merged = merged.assign(has_zero_pairs=merged["n_zero_pairs"].gt(0), has_zero_only_edges=merged["n_edges_zero_only"].gt(0), f1_identical=same[:, [metrics.index(name) for name in icfg["f1_identical"]]].all(axis=1), b1_identical=same[:, : len(metrics)].all(axis=1), metrics_beta_identical=same.all(axis=1))
    merged = merged.assign(f1_goc=merged["f1_star_goc"], f1_chuan=merged["f1_star_chuan"], g_goc=normalized_gain(merged["f1_star_goc"], floor), g_chuan=normalized_gain(merged["f1_star_chuan"], floor))
    return merged[IDENTITY_COLUMNS], (both_nan | (a == b))[:, len(metrics):].all(axis=1)


def check_counts(identity, ncfg):
    """Đủ 5.998 mốc eligible + 237 mốc pre_t0 không eligible."""
    found = dict(eligible=int(identity["eligible"].sum()), pre_t0_not_eligible=int((~identity["eligible"] & identity["pre_t0"]).sum()), total=len(identity))
    if found != ncfg["scope"]["expected_marks"]:
        raise RuntimeError(f"Số mốc {found} khác {ncfg['scope']['expected_marks']}.")
    return found


# --- Bảng gộp ---
def with_all_layer(pairs):
    """Thêm layer = all: tổng các lớp của từng mốc."""
    keys = [*MARK_KEY, *MARK_INFO]
    total = pairs.groupby(keys, dropna=False, sort=False)[COUNT_COLUMNS].sum().reset_index().assign(layer="all")
    total["share_zero_pairs"] = total["n_zero_pairs"] / total["n_pairs"].where(total["n_pairs"].gt(0))
    return pd.concat([pairs[[*keys, "layer", *COUNT_COLUMNS, "share_zero_pairs"]], total], ignore_index=True)


def aggregate(frame, keys):
    rows = []
    for key, part in frame.groupby(keys, sort=False):
        row = dict(zip(keys, key), n_marks=len(part))
        for column in COUNT_COLUMNS:
            row[f"{column}_sum"], row[f"{column}_median"] = int(part[column].sum()), float(part[column].median())
        row["share_zero_pairs"] = row["n_zero_pairs_sum"] / row["n_pairs_sum"] if row["n_pairs_sum"] else np.nan
        row["share_zero_pairs_median"] = float(part["share_zero_pairs"].median())
        row["share_marks_with_zero"] = float(part["n_zero_pairs"].gt(0).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def summary_table(pairs):
    """Các bảng gộp, phân biệt bằng cột table; chỉ bảng pre_t0_not_eligible dùng mốc không eligible."""
    frame = with_all_layer(pairs)
    frame["mark"] = frame.apply(mark_id, axis=1)
    main = frame.loc[frame["eligible"]]
    by_combo = [*COMBO, "layer"]
    q25 = main.loc[main["mark"].eq("q0.25") & main["scenario"].ne("sim0")]
    tables = {"scenario_mode": (main, ["scenario", *by_combo]), "mode": (main, by_combo), "mode_day7": (main.loc[main["mark"].eq("day7")], by_combo), "mode_q25": (q25, by_combo), "pre_t0_not_eligible": (frame.loc[~frame["eligible"]], by_combo)}
    parts = [aggregate(part, keys).assign(table=name) for name, (part, keys) in tables.items() if len(part)]
    out = pd.concat(parts, ignore_index=True)
    out["scenario"] = out["scenario"].fillna("all")
    lead = ["table", "scenario", *by_combo, "n_marks"]
    return out[[*lead, *[column for column in out.columns if column not in lead]]]


# --- nh22.json ---
def mark_text(row):
    return "|".join([row["scenario"], row["mode"], row["p1_methods"], str(row["data_seed"]), mark_id(row), row["tau"]])


def cross_table(identity, flag):
    zero, same = identity["has_zero_pairs"], identity[flag]
    return dict(no_zero_identical=int((~zero & same).sum()), no_zero_not_identical=int((~zero & ~same).sum()), zero_identical=int((zero & same).sum()), zero_not_identical=int((zero & ~same).sum()))


def hypothesis_check(identity, flag):
    """Bảng chéo has_zero_pairs × flag trên mốc eligible (toàn bộ, theo (mode, p1)) và trên mốc pre_t0 không eligible; liệt kê hai ô khác giả thuyết."""
    main, rest = identity.loc[identity["eligible"]], identity.loc[~identity["eligible"]]
    cells = {"no_zero_not_identical": ~identity["has_zero_pairs"] & ~identity[flag], "zero_identical": identity["has_zero_pairs"] & identity[flag]}
    listed = {name: [mark_text(row) for row in identity.loc[mask].to_dict("records")] for name, mask in cells.items()}
    return dict(eligible=cross_table(main, flag), by_mode_p1={f"{mode}|{p1}": cross_table(part, flag) for (mode, p1), part in main.groupby(COMBO, sort=False)}, pre_t0_not_eligible=cross_table(rest, flag), marks_format="scenario|mode|p1_methods|data_seed|mark|tau (gồm cả mốc pre_t0 không eligible)", marks=listed)


def mark_details(identity, pairs):
    """Chi tiết từng mốc: cờ trùng, số cặp Δt = 0 theo lớp và theo nhãn."""
    by_mark = dict(list(pairs.assign(q=pairs["q"].fillna(-1.0)).groupby(MARK_KEY, sort=False))) if len(identity) else {}
    out = []
    for row in identity.to_dict("records"):
        key = tuple(-1.0 if name == "q" and pd.isna(row["q"]) else row[name] for name in MARK_KEY)
        counts = {item["layer"]: {column: item[column] for column in ("n_pairs", "n_zero_pairs", "n_edges_zero_only", *LABEL_COLUMNS)} for item in by_mark[key].to_dict("records")}
        by_label = {label: sum(item[f"n_zero_pairs_{label}"] for item in counts.values()) for label in LABELS}
        out.append(dict(mark=mark_text(row), eligible=row["eligible"], has_zero_pairs=row["has_zero_pairs"], **{flag: row[flag] for flag in IDENTITY_FLAGS}, f1_goc=row["f1_goc"], f1_chuan=row["f1_chuan"], n_zero_pairs_by_label=by_label, by_layer=counts))
    return out


def example_block(pairs, identity, ncfg):
    """Ô ví dụ của báo cáo T13 (30 data seed): số cặp Δt = 0 theo lớp, trung vị G, số seed trùng."""
    spec = ncfg["example_t13"]

    def pick(frame):
        return frame.loc[frame["scenario"].eq(spec["scenario"]) & frame["mode"].eq(spec["mode"]) & frame["p1_methods"].eq(spec["p1_methods"]) & frame["q"].eq(spec["q"]) & frame["eligible"]]

    seeds, counts = pick(identity), pick(with_all_layer(pairs))
    if not len(seeds):
        return None
    table = aggregate(counts, ["layer"]).set_index("layer").to_dict("index")
    return dict(spec, n_seeds=len(seeds), g_median_b1_goc=float(seeds["g_goc"].median()), g_median_b1_chuan=float(seeds["g_chuan"].median()), n_seeds_has_zero_pairs=int(seeds["has_zero_pairs"].sum()), **{f"n_seeds_{flag}": int(seeds[flag].sum()) for flag in IDENTITY_FLAGS}, by_layer=table)


def build_result(pairs, identity, beta_bitwise, ncfg, reproduction):
    anomalies = identity.loc[~identity["has_zero_pairs"] & ~(identity["metrics_beta_identical"] & beta_bitwise)]
    focus = identity.loc[identity["mode"].eq(ncfg["focus_combo"]["mode"]) & identity["p1_methods"].eq(ncfg["focus_combo"]["p1_methods"])]
    clean_off = dict(ncfg["focus_combo"], n_marks_eligible=int(focus["eligible"].sum()), n_marks_has_zero_pairs_eligible=int((focus["eligible"] & focus["has_zero_pairs"]).sum()))
    for flag in ("f1_identical", "metrics_beta_identical"):
        different = focus.loc[~focus[flag]]
        clean_off[f"not_{flag}"] = dict(n_eligible=int(different["eligible"].sum()), n_pre_t0_not_eligible=int((~different["eligible"]).sum()), marks=mark_details(different, pairs))
    checks = {flag: hypothesis_check(identity, flag) for flag in ("b1_identical", "metrics_beta_identical")}
    return dict(experiment="NH22", review=ncfg["review"], reading_note=ncfg["reading_note"], identity_note=ncfg["identity"]["note"], sum_note=ncfg["sum_note"], reproduction=reproduction, n_anomalies=len(anomalies), anomaly_rule=ncfg["anomaly_rule"], anomalies=mark_details(anomalies, pairs), hypothesis_check=checks, clean_off=clean_off, example_t13=example_block(pairs, identity, ncfg))


# --- Ghi tệp ---
def assert_no_ids(text, name):
    """Đầu ra không có cột hay giá trị dạng accountid (aNNNNN) hoặc content_id của DS2-v2."""
    found = ID_PATTERN.search(text)
    if found:
        raise AssertionError(f"{name}: có giá trị dạng ID '{found.group()}'.")


def pairs_frame(rows):
    return pd.DataFrame(rows)[PAIR_COLUMNS].astype({"n_zero_pairs_tol": "Int64"})


def write_outputs(out_dir, pairs, identity, summary, result):
    texts = {name: frame.to_csv(index=False, lineterminator="\n") for name, frame in (("pairs", pairs), ("identity", identity), ("summary", summary))}
    texts["result"] = json.dumps(to_json(result), ensure_ascii=False, indent=1)
    for name, text in texts.items():
        assert_no_ids(text, OUTPUTS[name])
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (Path(out_dir) / OUTPUTS[name]).write_text(text, encoding="utf-8", newline="\n")


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-data-seeds", type=int, default=None, help="Chỉ chạy n data seed đầu (thử khói); không kiểm tổng số mốc.")
    parser.add_argument("--jobs", type=int, default=4, help="Số tiến trình, chia theo data seed; không ảnh hưởng kết quả.")
    parser.add_argument("--output-dir", default=None, help="Thư mục kết quả (chạy thử); mặc định nh22_output_dir.")
    return parser.parse_args(argv)


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        console.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    ncfg, t13 = load_nh22_config(), load_t13()
    source = ncfg["source_t13"]
    out_dir = Path(args.output_dir) if args.output_dir else ROOT / PATHS["nh22_output_dir"]
    if (out_dir / OUTPUTS["run"]).exists():
        raise SystemExit(f"{out_dir} đã có kết quả; không ghi đè.")
    if not config_matches_tag(PATHS["t13_config"], source["tag"]):
        raise SystemExit(f"configs/t13.json khác bản ở tag {source['tag']}.")
    started_utc, clock = datetime.now(timezone.utc).isoformat(timespec="seconds"), perf_counter()
    git = git_info()
    tags = subprocess.run(["git", "tag", "--points-at", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.split()
    if git["code_dirty"]:
        print("CẢNH BÁO: code_dirty = True.", flush=True)
    t13_dir = ROOT / PATHS["t13_output_dir"]
    before = tree_hashes(t13_dir)
    t13_rows = load_t13_rows(t13_dir / source["results"], t13, ncfg["scope"]["leiden_seed"])
    seeds = t13["data_seeds"][: args.n_data_seeds] if args.n_data_seeds else t13["data_seeds"]
    work = partial(count_seed, t13=t13, t13_rows=t13_rows, tolerance=ncfg["zero_tolerance"]["check_p1_off_minutes"])
    rows, n_checked = [], 0
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for data_seed, (found, checked) in zip(seeds, pool.map(work, seeds)):
            rows.extend(found)
            n_checked += checked
            print(f"seed={data_seed}: {checked} mốc khớp T13, {len(found)} dòng | {perf_counter() - clock:.0f}s", flush=True)
    pairs = pairs_frame(rows)
    identity, beta_bitwise = identity_table(pairs, t13_rows, ncfg)
    n_marks = check_counts(identity, ncfg) if len(seeds) == len(t13["data_seeds"]) else dict(total=len(identity))
    reproduction = dict(source=source["results"], fields=["q", "tau", "n_io", "n_ctrl", "eligible", "checkpoint_type", "tau_rel_t0"], n_marks_compared=n_checked, n_marks_matched=n_checked, reproduced=True, n_marks_run_by_b1=n_marks, note="So mọi mốc khác full_7d, gồm cả mốc không chạy B1; lệch một mốc thì script dừng và không ghi tệp.")
    result = build_result(pairs, identity, beta_bitwise, ncfg, reproduction)
    write_outputs(out_dir, pairs, identity, summary_table(pairs), result)
    if tree_hashes(t13_dir) != before:
        raise RuntimeError("reports/T13 đã đổi trong khi chạy.")
    run = dict(task="NH22", review=ncfg["review"], started_utc=started_utc, runtime_s=round(perf_counter() - clock, 1), **git, git_tags=tags, python_version=sys.version, packages=package_versions(), args=run_args(args), config_nh22=ncfg, config_t13_tag=source["tag"], config_t13_matches_tag=True, sha256={PATHS["t13_config"]: sha256_file(ROOT / PATHS["t13_config"]), source["results"]: before[source["results"]]}, t13_dir_unchanged=True, n_anomalies=result["n_anomalies"], deviations=DEVIATIONS, outputs=OUTPUTS)
    (out_dir / OUTPUTS["run"]).write_text(json.dumps(to_json(run), ensure_ascii=False, indent=2, default=str), encoding="utf-8", newline="\n")
    print(f"Xong: {len(pairs)} dòng cặp, {len(identity)} mốc, {result['n_anomalies']} anomalies; {out_dir}", flush=True)


if __name__ == "__main__":
    main()
