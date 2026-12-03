"""T9c (Review-2026-11-28 §6.1, §6.4, §6.6, §6.7 câu 4): Russia_5 (15 phần) qua pipeline T9, giữ nguyên control_min và tiêu chí tập chính.

Các bước con, chạy theo thứ tự (T9 chạy bằng notebook với KLTN_CONFIG_DIR=configs/t9c; P5/VC bằng run_p6_vc --no-b1; D1 bằng run_d1):
  manifest   Bước 0: đủ 15 phần, manifest sha256, đối chiếu part_1 với pilot T11b.
  t9-check   Bước 3: dòng của 7 chiến dịch cũ trùng reports/T9_EDA_Seckin (CSV đã commit), p4b, presence_table, russia5_criteria, set của Russia_5.
  k          Bước 4: K_c = ceil(P90), K = ceil(median) của IO (covered_c1); --verify: check_k của run_p6_vc và run_d1 trên configs/t9c.
  vc-check   Bước 5: dòng P5/TRIV của 7 chiến dịch cũ trùng reports/VC (trừ config_hash, runtime_s); P5 D1 trùng reports/D1.
  loco       Bước 5: loco_7_vs_8.csv, compare_7_vs_8_q25.csv.
  summary    Bước 5: russia5_summary.json (chỉ số đọc từ tệp).
  estimate   Bước 6: ước tính giờ CPU của B1/P6 trên Russia_5 từ runtime_s đã có.
Mọi bước ghi vào reports/T9c/run.json (steps, deviations). Chạy thật cần cây sạch và HEAD có tag t9c-*; --output-root (ngoài reports/) cho chạy thử.
"""
from __future__ import annotations

import argparse
import json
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
from scripts.analyze_p6_vc import p5_frame, read_results  # noqa: E402
from scripts.run_t7 import campaign_files  # noqa: E402
from src.eval.p6_variants import KEY_COLUMNS, io_marks, vc_marks, vc_stream  # noqa: E402
from src.eval.seckin_protocol import INPUT_COLUMNS, harmonize_time  # noqa: E402
from src.eval.t9c import CODE_SCOPE  # noqa: E402
from src.eval.t9c import (  # noqa: E402
    DEFAULT_CAMPAIGNS, check_loco_reference, check_parts, check_presence, compare_old_rows, config_with_k, dump_config, file_sha256, forbidden_columns, k_values, loco_7_vs_8,
    manifest, p4b_check, auc_q25_table, eligible_flags, paired_compare, predict_hours, preexisting_entries, presence_rows, runtime_fit, t9_settings, verify_k,
)

STEPS = ("manifest", "t9-check", "k", "vc-check", "loco", "summary", "estimate")
STOP = 2  # mã thoát khi một kiểm tra trùng khớp lệch (DỪNG, báo SV)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("--config-dir", default="configs/t9c", help="Bộ config T9c (mặc định configs/t9c).")
    parser.add_argument("--output-root", default=None, help="Chạy thử: ghi kết quả của bước này vào thư mục ngoài reports/ (cho phép code_dirty).")
    parser.add_argument("--write", action="store_true", help="Bước k: ghi K_c, K của chiến dịch mới vào configs/t9c (vc, d1, p6 nếu tập chính); không ghi tay.")
    parser.add_argument("--verify", action="store_true", help="Bước k: đối chiếu K_c, K của mọi chiến dịch (cũ và mới) trong configs/t9c với p2 và config cũ, chạy check_k của run_p6_vc và run_d1.")
    parser.add_argument("--deviation", action="append", default=[], help="Ghi một sai lệch so với prompt vào deviations của run.json.")
    parser.add_argument("--note", action="append", default=[], help="Ghi một ghi chú vào notes của run.json.")
    args = parser.parse_args(argv)
    if (args.write or args.verify) and args.step != "k":
        raise SystemExit("--write/--verify chỉ dùng với bước k.")
    if args.write and (args.verify or args.output_root):
        raise SystemExit("--write không dùng kèm --verify hay --output-root: ghi, commit + tag t9c-k, rồi chạy k --verify từ tag.")
    return args


class Context:
    """Config, thư mục và trạng thái git của một lần chạy bước con."""

    def __init__(self, args):
        self.args = args
        self.settings = t9_settings(ROOT, args.config_dir)
        self.paths = self.settings["paths"]
        self.default_paths = json.loads((ROOT / "configs" / "paths.json").read_text(encoding="utf-8"))
        _, self.t7, self.p6, self.vc = run_p6_vc.load_all(args.config_dir)
        _, self.d1, _, _, _, self.t12 = run_d1.load_cfgs(args.config_dir)
        _, _, self.p6_old, self.vc_old = run_p6_vc.load_all()
        self.control_min = self.t7["control_min"]
        self.campaigns = list(self.settings["campaigns"])
        self.old = [c for c in self.campaigns if c in DEFAULT_CAMPAIGNS]
        self.new = [c for c in self.campaigns if c not in DEFAULT_CAMPAIGNS]
        self.state = run_p6_vc.git_state()
        git = lambda *extra: subprocess.run(["git", "status", "--porcelain", *extra], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True).stdout
        self.scope_dirty = git("--", *CODE_SCOPE).splitlines()
        self.preexisting = preexisting_entries(git())
        if args.output_root:
            root = Path(args.output_root).resolve()
            if root == ROOT or ROOT / "reports" in [root, *root.parents]:
                raise SystemExit("--output-root phải nằm ngoài reports/ của repo.")
            self.out = root
        else:
            if self.state["code_dirty"] or self.scope_dirty or not any(tag.startswith("t9c-") for tag in self.state["tags"]):
                raise SystemExit(f"TỪ CHỐI: cần {' '.join(CODE_SCOPE)} sạch và HEAD có tag t9c-* (thay đổi: {self.scope_dirty}, tags={self.state['tags']}).")
            self.out = ROOT / self.paths["t9c_output_dir"]
            run = self.out / "run.json"
            stored = json.loads(run.read_text(encoding="utf-8")).get("preexisting_untracked_or_modified") if run.is_file() else None
            if stored is not None and stored != self.preexisting:
                raise SystemExit(f"TỪ CHỐI: các mục có sẵn ngoài phạm vi code đã đổi so với run.json (thêm {sorted(set(self.preexisting) - set(stored))}, mất {sorted(set(stored) - set(self.preexisting))}).")
        self.out.mkdir(parents=True, exist_ok=True)
        self.t9_dir = ROOT / self.paths["t9_output_dir"]
        self.vc_dir = ROOT / self.vc["output_dir"]
        self.d1_dir = ROOT / self.paths["d1_output_dir"]
        self.old_t9_dir = ROOT / self.default_paths["t9_output_dir"]
        self.old_vc_dir = ROOT / self.vc_old["output_dir"]
        self.old_p6_dir = ROOT / self.p6_old["output_dir"]
        self.old_d1_dir = ROOT / self.default_paths["d1_output_dir"]

    def write_csv(self, name, frame):
        bad = forbidden_columns(frame) + (["accountid"] if "accountid" in frame.columns else [])
        if bad:
            raise AssertionError(f"{name}: cột không được phép {bad} (CC BY-NC-ND).")
        frame.to_csv(self.out / name, index=False)
        return name

    def config_sha256(self):
        files = [*run_p6_vc.config_files(self.args.config_dir).values(), ROOT / self.paths["d1_config"], ROOT / self.paths["t9_config"]]
        return {str(path.relative_to(ROOT)).replace("\\", "/"): file_sha256(path) for path in files}

    def record(self, step, started, clock, result, outputs=(), deviations=()):
        """Ghi bước vào <out>/run.json: git, tag, code_dirty, thời gian, sha256 config, kết quả; gộp deviations (không trùng)."""
        path = self.out / "run.json"
        payload = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else dict(task="T9c", review="Review-2026-11-28 §6.1, §6.4, §6.6, §6.7 câu 4", license="CC BY-NC-ND (chỉ số tổng hợp)", steps={}, deviations=[])
        payload.setdefault("preexisting_untracked_or_modified", self.preexisting)
        payload.setdefault("preexisting_note", "git status --porcelain ngoài " + ", ".join(CODE_SCOPE) + " và reports/T9c/ lúc bước đầu tiên; mọi bước sau phải trùng (Context từ chối nếu khác).")
        payload["steps"][step] = dict(commit=self.state["commit"], tags=self.state["tags"], code_dirty=self.state["code_dirty"], scope_dirty=self.scope_dirty, preexisting_unchanged=payload["preexisting_untracked_or_modified"] == self.preexisting, started_utc=started, ended_utc=now(), runtime_s=round(perf_counter() - clock, 1), config_dir=self.args.config_dir, config_sha256=self.config_sha256(), outputs=list(outputs), result=result)
        for item in [*deviations, *self.args.deviation]:
            if item not in payload["deviations"]:
                payload["deviations"].append(item)
        for item in self.args.note:
            if item not in payload.setdefault("notes", []):
                payload["notes"].append(item)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def load_frame(ctx, campaign):
    files = campaign_files(ROOT / ctx.paths["seckin_dir"], campaign)
    if campaign in ctx.settings["expected_parts"]:
        check_parts(files, campaign, ctx.settings["expected_parts"][campaign])
    return harmonize_time(pd.concat([pd.read_parquet(path, columns=INPUT_COLUMNS) for path in files], ignore_index=True))


# --- Bước 0 ---
def step_manifest(ctx):
    source = ROOT / ctx.paths["seckin_dir"]
    result, payloads = {}, {}
    for campaign, n_parts in ctx.settings["expected_parts"].items():
        files = campaign_files(source, campaign)
        check_parts(files, campaign, n_parts)
        pilot = json.loads((ROOT / ctx.paths["t11_output_dir"] / f"pilot_{campaign}_part_1.json").read_text(encoding="utf-8"))
        payloads[campaign] = manifest(files, campaign, {c: campaign_files(source, c) for c in ctx.old}, pilot)
        result[campaign] = dict(totals=payloads[campaign]["totals"], pilot_part_1=payloads[campaign]["pilot_part_1"])
    name = Path(ctx.paths["t9c_manifest"]).name
    body = payloads if len(payloads) > 1 else next(iter(payloads.values()))
    (ctx.out / name).write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result, [name], [], all(item["pilot_part_1"]["match"] for item in result.values())


# --- Bước 3 ---
def committed_csvs(directory):
    listed = subprocess.run(["git", "ls-files", "--", str(Path(directory).relative_to(ROOT)).replace("\\", "/")], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    return sorted(Path(item).name for item in listed if item.endswith(".csv"))


def step_t9_check(ctx):
    run = json.loads((ctx.t9_dir / "run.json").read_text(encoding="utf-8"))
    files = {}
    for name in committed_csvs(ctx.old_t9_dir):
        if name != "p4b_p5_summary.csv":
            files[name] = compare_old_rows(ctx.t9_dir / name, ctx.old_t9_dir / name, ctx.old)
    p4b = p4b_check(ctx.t9_dir, ctx.old_t9_dir, ctx.old, run["bootstrap_seed"], run["bootstrap_reps"])
    info = compare_old_rows(ctx.t9_dir / "p3_episodes.csv", ctx.old_t9_dir / "p3_episodes.csv", ctx.old) if (ctx.old_t9_dir / "p3_episodes.csv").is_file() else "không có tệp cũ"
    ok = all(item["identical"] for item in files.values()) and p4b["redo_7_byte_identical"] and p4b["estimate_n_episodes_identical"]
    deviations = [f"p4b_p5_summary.csv 8 chiến dịch: CI bootstrap của {p4b['campaigns_ci95_changed']} khác bản 7 chiến dịch vì aggregate_episodes dùng một RNG chung theo thứ tự chữ cái (Russia_5 chen giữa); max |Δ| ci95_low = {p4b['max_abs_diff_ci95']['ci95_low']}, ci95_high = {p4b['max_abs_diff_ci95']['ci95_high']}. Số chính thức của 7 chiến dịch cũ lấy từ reports/T9_EDA_Seckin/."] if p4b["campaigns_ci95_changed"] else []
    result = dict(t9_run=dict(git_head=run.get("git_head"), git_tags=run.get("git_tags"), code_dirty=run.get("code_dirty"), run_p6=run.get("run_p6"), p6_status=run.get("p6_status"), runtime_seconds=run.get("runtime_seconds")), old_rows=files, p4b=p4b, p3_episodes_info_only=info)
    if not ok or run.get("run_p6") is not False:
        return dict(result, stop="dòng của chiến dịch cũ lệch hoặc P6 không tắt"), [], deviations, False
    rows = []
    for campaign in ctx.campaigns:
        rows.extend(presence_rows(load_frame(ctx, campaign), campaign, ctx.control_min))
    table = pd.DataFrame(rows)
    problems = check_presence(table, pd.read_csv(ctx.t9_dir / "p2_account_day_activity.csv"))
    result["presence_problems"] = problems
    if problems:
        return dict(result, stop="presence_table lệch p2 hoặc Review 05 §3.2"), [], deviations, False
    selection = pd.read_csv(ctx.t9_dir / "p3_campaign_selection.csv")
    counts = pd.read_csv(ctx.t9_dir / "p4_checkpoint_counts.csv")
    criteria = selection.loc[selection["campaign"].isin(ctx.new)].merge(counts, on="campaign", how="left", validate="many_to_one")
    sets = {row["campaign"]: row["set"] for row in criteria.loc[criteria["control_min"].eq(ctx.control_min)].to_dict("records")}
    outputs = [ctx.write_csv("presence_table.csv", table), ctx.write_csv("russia5_criteria.csv", criteria)]
    run["t9c_set"] = sets
    (ctx.t9_dir / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dict(result, set=sets), outputs, deviations, True


# --- Bước 4 ---
def step_k(ctx):
    p2_path = ctx.t9_dir / "p2_account_day_activity.csv"
    p2 = pd.read_csv(p2_path)
    values = {campaign: k_values(p2, campaign, ctx.control_min) for campaign in ctx.campaigns}
    problems = [f"k_c[{c}] = {values[c]['k_c']} ≠ configs/vc.json {ctx.vc_old['k_c'][c]}" for c in ctx.old if c in ctx.vc_old["k_c"] and values[c]["k_c"] != int(ctx.vc_old["k_c"][c])]
    problems += [f"cap_k[{c}] = {values[c]['cap_k']} ≠ configs/p6.json {ctx.p6_old['cap_k_p6'][c]}" for c in ctx.old if c in ctx.p6_old["cap_k_p6"] and values[c]["cap_k"] != int(ctx.p6_old["cap_k_p6"][c])]
    result = dict(values=values, old_match_problems=problems)
    selection = pd.read_csv(ctx.t9_dir / "p3_campaign_selection.csv")
    sets = selection.loc[selection["control_min"].eq(ctx.control_min)].set_index("campaign")["set"].to_dict()
    result["set"] = {c: sets[c] for c in ctx.new}
    if ctx.args.write:
        if problems:
            return dict(result, stop="K của chiến dịch cũ lệch config cũ; không ghi"), [], [], False
        vc, d1, p6 = config_with_k(ctx.vc, ctx.d1, ctx.p6, {c: values[c] for c in ctx.new}, sets)
        files = run_p6_vc.config_files(ctx.args.config_dir)
        for path, cfg in ((files["vc"], vc), (ROOT / ctx.paths["d1_config"], d1), (files["p6"], p6)):
            dump_config(path, cfg)
        result["written"] = dict(vc_k_c={c: vc["k_c"][c] for c in ctx.new}, d1_k_c={c: d1["k_c"][c] for c in ctx.new}, p6_cap_k={c: p6["cap_k_p6"].get(c) for c in ctx.new})
    if ctx.args.verify:
        checks = verify_k(ctx.vc, ctx.d1, ctx.p6, values, sets, ctx.vc_old, ctx.p6_old)
        for name, call in (("run_p6_vc.check_k", lambda: run_p6_vc.check_k(ctx.p6, ctx.vc, p2_path, ctx.control_min)), ("run_d1.check_k", lambda: run_d1.check_k(ctx.d1, ctx.vc, p2_path, ctx.control_min))):
            try:
                call()
            except ValueError as error:
                checks.append(f"{name}: {error}")
        problems += checks
        result["verify"] = dict(passed=not checks, problems=checks, campaigns_checked=ctx.campaigns, vc_k_c=ctx.vc["k_c"], d1_k_c=ctx.d1["k_c"], p6_cap_k_p6=ctx.p6["cap_k_p6"])
    return result, [], [], not problems


# --- Bước 5 ---
def step_vc_check(ctx):
    key = [column for column in KEY_COLUMNS if column != "config_hash"]
    vc = {campaign: compare_old_rows(ctx.vc_dir / f"results_{campaign}.csv", ctx.old_vc_dir / f"results_{campaign}.csv", [campaign], key=key, drop=("config_hash", "runtime_s"), old_filter=lambda frame: ~frame["method"].str.startswith("B1")) for campaign in ctx.old}
    d1 = compare_old_rows(ctx.d1_dir / "d1_p5_presence.csv", ctx.old_d1_dir / "d1_p5_presence.csv", ctx.old)
    run_vc = json.loads((ctx.vc_dir / "run.json").read_text(encoding="utf-8"))
    run_d1_json = json.loads((ctx.d1_dir / "run.json").read_text(encoding="utf-8"))
    result = dict(vc_rows=vc, d1_p5_rows=d1, vc_run=dict(commit=run_vc.get("commit"), tags=run_vc.get("tags"), code_dirty=run_vc.get("code_dirty"), no_b1=run_vc.get("no_b1"), campaigns={c: info.get("complete") for c, info in run_vc.get("campaigns", {}).items()}), d1_run=dict(commit=run_d1_json.get("commit"), tags=run_d1_json.get("tags"), code_dirty=run_d1_json.get("code_dirty"), runtime_s=run_d1_json.get("runtime_s")))
    return result, [], [], all(item["identical"] for item in vc.values()) and d1["identical"]


def d1_pool(ctx):
    p5 = pd.read_csv(ctx.d1_dir / "d1_p5_presence.csv", float_precision="round_trip")
    p5["eligible"] = p5["eligible"].astype(bool)
    return p5.loc[p5["eligible"] & p5["method"].isin(ctx.d1["scores"]) & p5["direction"].isin(ctx.d1["directions"])]


def loco_all(ctx):
    """Bảng LOCO 7/8 cho nguồn vc_loco_choice (F1_star, v3) và D1 (f1_mean20, v3, v4); trả (bảng, danh sách lệch so với tệp tham chiếu)."""
    tables, problems = [], []
    results = read_results(ctx.vc_dir, "results_*.csv")
    ref_vc = pd.read_csv(ctx.old_vc_dir / "vc_loco_choice.csv")
    ref_d1 = pd.read_csv(ctx.old_d1_dir / "d1_loco_v4_choice.csv")
    pool_d1 = d1_pool(ctx)
    for protocol in ("GOC", "VC"):
        table = loco_7_vs_8(p5_frame(results, protocol), ctx.old, ctx.new, "F1_star")
        problems += [f"vc_loco_choice {protocol}: {item}" for item in check_loco_reference(table, ref_vc.loc[ref_vc["protocol"].eq(protocol)], ("score", "direction", "mean_F1_star_other"))]
        tables.append(table.assign(source="vc_loco_choice (F1_star, đối chiếu)", protocol=protocol, version="v3"))
        for version, scores in (("v3", ctx.d1["scores_v3"]), ("v4", ctx.d1["scores"])):
            part = pool_d1.loc[pool_d1["protocol"].eq(protocol) & pool_d1["method"].isin(scores)]
            table = loco_7_vs_8(part, ctx.old, ctx.new, "f1_mean20")
            problems += [f"d1 {protocol} {version}: {item}" for item in check_loco_reference(table, ref_d1.loc[ref_d1["protocol"].eq(protocol)], (f"{version}_score", f"{version}_direction", f"{version}_mean_f1_other"))]
            tables.append(table.assign(source="d1 (f1_mean20, chính cho H2)", protocol=protocol, version=version))
    columns = ["source", "protocol", "version", "campaign", "score_7", "direction_7", "mean_F1_other_7", "score_8", "direction_8", "mean_F1_other_8", "changed"]
    return pd.concat(tables, ignore_index=True)[columns], problems


def old_compare(ctx, source, protocol, version, campaign, weighting):
    """Kết quả cũ (n, mean_d, lo, hi, verdict): d1_compare_q25.csv (ref TRIV_LOCO_<version>) hoặc vc_compare_q25.csv (B1_chuan vs TRIV_LOCO)."""
    if source.startswith("d1"):
        frame = pd.read_csv(ctx.old_d1_dir / "d1_compare_q25.csv")
        row = frame.loc[frame["protocol"].eq(protocol) & frame["campaign"].eq(campaign) & frame["ref"].eq(f"TRIV_LOCO_{version}") & frame["weighting"].eq(weighting)]
        return None if row.empty else dict(n=row["n"].iloc[0], mean_d=row["mean_d"].iloc[0], lo=row["lo"].iloc[0], hi=row["hi"].iloc[0], verdict=row["verdict"].iloc[0], m_source=row["m_source"].iloc[0])
    frame = pd.read_csv(ctx.old_vc_dir / "vc_compare_q25.csv")
    row = frame.loc[frame["protocol"].eq(protocol) & frame["campaign"].eq(campaign) & frame["weighting"].eq(weighting) & frame["comparison"].str.contains("TRIV_LOCO", regex=False)]
    return None if row.empty else dict(n=row["n"].iloc[0], mean_d=row["mean_d"].iloc[0], lo=row["ci95_low"].iloc[0], hi=row["ci95_high"].iloc[0], verdict=row["verdict"].iloc[0], m_source="P6 main (GOC) / VC")


def new_compare(ctx, source, protocol, version, campaign, score, direction, b1, results):
    """Kết quả mới khi lựa chọn LOCO đổi: nguồn d1 đọc d1_compare_q25.csv của reports/T9c/D1 (run_d1 tính với lựa chọn 8 chiến dịch); nguồn vc_loco_choice: compare(B1-chuẩn theo b1_sources của D1, TRIV_<điểm>_<chiều> của shard T9c) ở q = 25%."""
    cmp = ctx.d1["comparison"]
    if source.startswith("d1"):
        frame = pd.read_csv(ctx.d1_dir / "d1_compare_q25.csv")
        rows = frame.loc[frame["protocol"].eq(protocol) & frame["campaign"].eq(campaign) & frame["ref"].eq(f"TRIV_LOCO_{version}")]
        if not rows["ref_score"].eq(score).all() or not rows["ref_direction"].eq(direction).all():
            raise AssertionError(f"d1_compare_q25.csv mới dùng TRIV khác lựa chọn 8 chiến dịch ({protocol} {campaign} {version}). DỪNG.")
        return {row["weighting"]: dict(n=row["n"], mean=row["mean_d"], lo=row["lo"], hi=row["hi"], verdict=row["verdict"], m_source=row["m_source"]) for row in rows.to_dict("records")}
    m_table, m_source = b1[(protocol, campaign)]
    triv = results.loc[results["protocol"].eq(protocol) & results["campaign"].eq(campaign) & results["method"].eq(f"TRIV_{score}_{direction}") & results["checkpoint_type"].eq("io_pct") & np.isclose(results["q"].astype(float), cmp["q_main"]) & results["eligible"].eq(True)]
    r_table = triv.rename(columns={"f1_star": "f1"})[["episode", "tau", "n_io", "n_ctrl", "io_actions_episode", "f1"]]
    found = paired_compare(m_table, r_table, cmp["method"], "TRIV_LOCO", cmp)
    return {weighting: dict(**value, m_source=m_source) for weighting, value in found.items()}


def step_loco(ctx):
    table, problems = loco_all(ctx)
    if problems:
        return dict(problems=problems), [], [], False
    methods = ctx.d1["method_campaigns"]
    changed = table.loc[table["campaign"].isin(methods) & table["changed"].eq(True)]
    b1 = results = None
    if changed["source"].str.startswith("vc_loco").any():
        paths, d1, vc, p6, _, _ = run_d1.load_cfgs(ctx.args.config_dir)
        dirs = run_d1.input_dirs(paths, vc, p6)
        files = run_d1.input_files(d1, dirs, d1["campaigns"])
        tables, _ = run_d1.b1_tables(d1, run_d1.b1_input_files(d1, dirs, d1["campaigns"], files), "")
        b1 = {key: (value[0], value[1]) for key, value in tables.items()}
        results = read_results(ctx.vc_dir, "results_*.csv")
    rows = []
    for row in table.loc[table["campaign"].isin(methods)].to_dict("records"):
        fresh = new_compare(ctx, row["source"], row["protocol"], row["version"], row["campaign"], row["score_8"], row["direction_8"], b1, results) if row["changed"] else {}
        for weighting in ctx.d1["comparison"]["weightings"]:
            old = old_compare(ctx, row["source"], row["protocol"], row["version"], row["campaign"], weighting) or {}
            new = fresh.get(weighting, {})
            rows.append(dict(source=row["source"], protocol=row["protocol"], version=row["version"], campaign=row["campaign"], q=ctx.d1["comparison"]["q_main"], weighting=weighting, status="đổi" if row["changed"] else "không đổi", loco_7=f"{row['score_7']}_{row['direction_7']}", loco_8=f"{row['score_8']}_{row['direction_8']}", old_m_source=old.get("m_source"), old_n=old.get("n"), old_mean_d=old.get("mean_d"), old_lo=old.get("lo"), old_hi=old.get("hi"), old_verdict=old.get("verdict"), new_m_source=new.get("m_source"), new_n=new.get("n"), new_mean_d=new.get("mean"), new_lo=new.get("lo"), new_hi=new.get("hi"), new_verdict=new.get("verdict")))
    outputs = [ctx.write_csv("loco_7_vs_8.csv", table), ctx.write_csv("compare_7_vs_8_q25.csv", pd.DataFrame(rows))]
    return dict(n_changed=int(table["changed"].eq(True).sum()), changed=changed[["source", "protocol", "version", "campaign"]].to_dict("records")), outputs, [], True


def step_summary(ctx):
    selection = pd.read_csv(ctx.t9_dir / "p3_campaign_selection.csv")
    presence = pd.read_csv(ctx.out / "presence_table.csv")
    loco = pd.read_csv(ctx.out / "loco_7_vs_8.csv")
    auc = pd.read_csv(ctx.d1_dir / "d1_p5_summary.csv")
    results = read_results(ctx.vc_dir, "results_*.csv")
    q_main = ctx.vc["comparison"]["q_main"]
    body = {}
    for campaign in ctx.new:
        sel = selection.loc[selection["campaign"].eq(campaign) & selection["control_min"].eq(ctx.control_min)].iloc[0]
        p5 = results.loc[results["campaign"].eq(campaign) & results["method"].str.startswith("P5_") & results["checkpoint_type"].eq("io_pct") & np.isclose(results["q"].astype(float), q_main)]
        eligible = {protocol: int(p5.loc[p5["protocol"].eq(protocol) & p5["eligible"].eq(True), "episode"].nunique()) for protocol in ("GOC", "VC")}
        pres = presence.loc[presence["campaign"].eq(campaign) & presence["scope"].eq("all_observed")].iloc[0]
        body[campaign] = dict(
            n_episodes=int(sel["n_episodes"]), n_qualified=int(sel["n_qualified"]), io_share_qualified=float(sel["io_share_qualified"]), set=sel["set"],
            n_eligible_marks_q25=eligible, n_eligible_q25_ge5=eligible_flags(eligible, ctx.d1["comparison"]["min_episodes"]), k_c=ctx.vc["k_c"].get(campaign), cap_k=ctx.p6["cap_k_p6"].get(campaign),
            days_per_account_io=float(pres["days_per_account_io"]), days_per_account_ctrl=float(pres["days_per_account_ctrl"]),
            auc_q25=auc_q25_table(auc, campaign, ctx.d1["scores"], ctx.d1["directions"], q_main),
            loco={f"{row['protocol']}_{row['version']}_{'d1' if row['source'].startswith('d1') else 'vc_loco_choice'}": f"{row['score_8']}_{row['direction_8']}" for row in loco.loc[loco["campaign"].eq(campaign)].to_dict("records")},
            sources=dict(set="T9/p3_campaign_selection.csv", marks="VC/results_<c>.csv (P5, io_pct, q = 0,25, eligible)", k="configs/t9c/vc.json k_c, p6.json cap_k_p6", days="presence_table.csv (all_observed)", auc="D1/d1_p5_summary.csv (io_pct, q = 0,25, 5 điểm × 2 chiều)", n_eligible_q25_ge5="n_eligible_marks_q25 ≥ min_episodes (configs/t9c/d1.json comparison)", loco="loco_7_vs_8.csv (score_8, direction_8)"),
        )
    name = "russia5_summary.json"
    (ctx.out / name).write_text(json.dumps(body if len(body) > 1 else next(iter(body.values())), ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return dict(campaigns=ctx.new), [name], [], True


# --- Bước 6 ---
def actions_until(stream, taus):
    """Số hành động của D(tau) (luồng đến tau, như observed_at) cho từng tau."""
    return stream["t_min"].searchsorted(pd.to_datetime(pd.Series(taus), utc=True), side="right")


def mark_actions(ctx, campaign, k_c):
    """Số hành động D(tau) theo (episode, q) ở mốc io_pct: GOC (q của p6) trên luồng gốc; VC (q của vc) trên luồng đã cap tại tau_vc; kèm eligible."""
    stream, daily, episodes, checkpoints, rules = run_p6_vc.load_campaign(campaign, ctx.paths, ctx.t7)
    # ASSUMPTION: x của mọi biến thể P6 (main, without_hashtag, shuffle_account_day, cap_account_day) là số hành động D(tau) của luồng gốc, kể cả khi biến thể đổi dữ liệu (bỏ hashtag, cap, xáo trộn); mỗi biến thể có hàm khớp riêng.
    goc = io_marks(checkpoints, ctx.p6["q_values"])
    goc = goc.assign(x=actions_until(stream, goc["tau"]), q=goc["q"].astype(float).round(4))[["episode", "q", "eligible", "x"]]
    capped = vc_stream(stream, daily, episodes, k_c, rules, ctx.control_min)
    vcm = vc_marks(capped, episodes, rules, ctx.vc["q_values"], io_marks(checkpoints, ctx.vc["q_values"], ctx.vc["day_values"]), ctx.vc["day_values"])
    # ASSUMPTION: x của VC là số hành động D(tau_vc) của luồng đã cap (vc_stream) tại tau_vc, đúng dữ liệu B1 nhận dưới VC.
    vcm = vcm.loc[vcm["checkpoint_type"].eq("io_pct")]
    vcm = vcm.assign(x=actions_until(capped, vcm["tau"]), q=vcm["q"].astype(float).round(4))[["episode", "q", "eligible", "x"]]
    return goc, vcm


def step_estimate(ctx):
    points = []
    for campaign in ctx.p6_old["campaigns"]:
        goc, vcm = mark_actions(ctx, campaign, int(ctx.vc_old["k_c"][campaign]))
        p6 = read_results(ctx.old_p6_dir, f"results_{campaign}.csv")
        p6 = p6.loc[p6["protocol"].eq("P6") & p6["method"].eq("B1_chuan") & p6["eligible"].eq(True) & p6["seed"].notna()]
        p6 = p6.assign(q=p6["q"].astype(float).round(4)).merge(goc[["episode", "q", "x"]], on=["episode", "q"], how="left", validate="many_to_one")
        vc = read_results(ctx.old_vc_dir, f"results_{campaign}.csv")
        vc = vc.loc[vc["protocol"].eq("VC") & vc["method"].isin(ctx.vc_old["b1_methods"]) & vc["eligible"].eq(True) & vc["seed"].notna()]
        vc = vc.assign(q=vc["q"].astype(float).round(4)).merge(vcm[["episode", "q", "x"]], on=["episode", "q"], how="left", validate="many_to_one")
        if p6["x"].isna().any() or vc["x"].isna().any():
            raise AssertionError(f"Thiếu số hành động D(tau) cho một số đơn vị B1 của {campaign}.")
        points += [dict(kind="P6", unit=row["variant"], campaign=campaign, x=row["x"], runtime_s=row["runtime_s"]) for row in p6.to_dict("records")]
        points += [dict(kind="VC", unit=row["method"], campaign=campaign, x=row["x"], runtime_s=row["runtime_s"]) for row in vc.to_dict("records")]
    points = pd.DataFrame(points)
    points = points.loc[points["runtime_s"].astype(float).gt(0)]
    fits = {key: runtime_fit(part["x"], part["runtime_s"].astype(float)) | dict(x_fit_min=int(part["x"].min()), x_fit_max=int(part["x"].max()), campaigns=",".join(sorted(part["campaign"].unique()))) for key, part in points.groupby(["kind", "unit"])}
    rows = []
    for campaign in ctx.new:
        goc, vcm = mark_actions(ctx, campaign, int(ctx.vc["k_c"][campaign]))
        # ASSUMPTION: không tính biến thể reset_state vì chiến dịch mới không có trong reset_state_campaigns của configs/t9c/p6.json (chỉ Catalonia).
        variants = [v for v in ctx.p6["variants"]]
        plan = [("P6", unit, goc, len(ctx.p6["seeds"])) for unit in variants] + [("VC", unit, vcm, len(ctx.vc["seeds"])) for unit in ctx.vc["b1_methods"]]
        for q, role in ((0.25, "dự kiến (q = 25%)"), (1.0, "chỉ tham khảo (q = 100%)")):
            for kind, unit, marks, n_seeds in plan:
                part = marks.loc[np.isclose(marks["q"], q) & marks["eligible"].astype(bool)]
                fit = fits[(kind, unit)]
                hours = predict_hours(fit, part["x"], n_seeds) if len(part) else dict(hours=0.0, hours_p10=0.0, hours_p90=0.0)
                rows.append(dict(campaign=campaign, q=q, role=role, kind=kind, unit=unit, n_marks=len(part), n_units=len(part) * n_seeds, x_min=int(part["x"].min()) if len(part) else None, x_max=int(part["x"].max()) if len(part) else None, **{k: fit[k] for k in ("a", "b", "r2", "n_points", "resid_p10", "resid_p90", "x_fit_min", "x_fit_max", "campaigns")}, **hours))
    table = pd.DataFrame(rows)
    totals = table.groupby(["campaign", "q", "role"], as_index=False)[["n_units", "hours", "hours_p10", "hours_p90"]].sum().assign(kind="TỔNG", unit="")
    table = pd.concat([table, totals], ignore_index=True)
    memory = {}
    for task, directory in (("P6", ctx.old_p6_dir), ("VC", ctx.old_vc_dir)):
        run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        memory[task] = {",".join(item["campaigns"]): item.get("peak_memory_mb") for item in run.get("sessions", [])}
    return dict(fits={f"{k[0]}:{k[1]}": v for k, v in fits.items()}, totals=totals.to_dict("records"), old_peak_memory_mb=memory), [ctx.write_csv("runtime_estimate.csv", table)], [], True


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        console.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    clock, started = perf_counter(), now()
    ctx = Context(args)
    print(f"commit {ctx.state['commit']} tags {ctx.state['tags']} code_dirty={ctx.state['code_dirty']} bước {args.step} → {ctx.out}", flush=True)
    step = {"manifest": step_manifest, "t9-check": step_t9_check, "k": step_k, "vc-check": step_vc_check, "loco": step_loco, "summary": step_summary, "estimate": step_estimate}[args.step]
    result, outputs, deviations, ok = step(ctx)
    name = f"{args.step}-write" if args.write else f"{args.step}-verify" if args.verify else args.step
    ctx.record(name, started, clock, dict(result, ok=ok), outputs, deviations)
    pd.set_option("display.width", 250)
    print(json.dumps(dict(result, ok=ok), ensure_ascii=False, indent=1, default=str))
    print(f"Bước {args.step}: {'đạt' if ok else 'DỪNG (lệch, xem run.json)'}; ra {outputs}; {perf_counter() - clock:.0f}s.")
    if not ok:
        raise SystemExit(STOP)


if __name__ == "__main__":
    main()
