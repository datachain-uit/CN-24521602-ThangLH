"""T9c (Review-2026-11-28 §6.1, §6.4, §6.6): Russia_5 (15 phần) qua pipeline T9, giữ nguyên tiêu chí.

Hàm thuần hoặc chỉ đọc tệp: cấu hình notebook T9 theo KLTN_CONFIG_DIR, kiểm đủ phần, manifest, bảng số ngày hiện diện, đối chiếu dòng cũ, K_c/K, LOCO 7 so với 8 chiến dịch, so sánh lại ở q = 25% và ước tính thời gian B1. Không ghi accountid hay nội dung bài vào kết quả.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.p6_variants import ceil_k
from src.eval.protocol_v3 import compare, loco_choice
from src.eval.seckin_protocol import CHECKPOINT_KEYS, INPUT_COLUMNS, EpisodeRules, aggregate_episodes, daily_coverage, harmonize_time

DEFAULT_CAMPAIGNS = ("Catalonia", "Ghana_Nigeria", "Iran_5", "Spain", "Thailand", "Armenia", "Bangladesh")
T9C_ROOT = "reports/T9c"  # notebook T9 chỉ được ghi vào thư mục mặc định hoặc dưới thư mục này (xóa CSV/PNG/run.json trước khi chạy)
LICENSE = "CC BY-NC-ND"
SOURCE = "Seckin et al. (2025), bộ dữ liệu IO và control theo chiến dịch (Parquet trong seckin_dir)"
FORBIDDEN_TOKENS = ("account", "post", "hashtag", "url", "mention")
REVIEW05_PRESENCE = {  # Review 05 §3.2: TK IO, TK–ngày IO, TK control, TK–ngày control (scope all_observed)
    "Catalonia": (76, 3698, 2607, 2896), "Ghana_Nigeria": (60, 5319, 1166, 1173), "Iran_5": (104, 1362, 1247, 1255), "Spain": (216, 2178, 1681, 1708),
    "Thailand": (455, 2535, 2549, 2604), "Armenia": (31, 2022, 1767, 1902), "Bangladesh": (11, 3380, 929, 993),
}
PRESENCE_COLUMNS = ["campaign", "scope", "accounts_io", "account_days_io", "days_per_account_io", "accounts_ctrl", "account_days_ctrl", "days_per_account_ctrl", "ctrl_one_day_share_lower_bound", "ctrl_one_day_share_exact", "io_days_median", "io_one_day_share_exact"]


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- Cấu hình ---
def t9_settings(root, config_dir=None):
    """Cấu hình notebook T9: config_dir None → configs/paths.json, 7 chiến dịch, reports/T9_EDA_Seckin, P6 theo adapter (như cũ).

    config_dir (vd. configs/t9c) → <config_dir>/paths.json, chiến dịch, run_p6, expected_parts lấy từ t9_config của nó; out_dir phải nằm dưới reports/T9c/.
    """
    root = Path(root)
    paths_file = root / (config_dir or "configs") / "paths.json"
    paths = json.loads(paths_file.read_text(encoding="utf-8"))
    t9_file = root / paths["t9_config"]
    cfg = json.loads(t9_file.read_text(encoding="utf-8"))
    default_out = (root / json.loads((root / "configs" / "paths.json").read_text(encoding="utf-8"))["t9_output_dir"]).resolve()
    out_dir = (root / paths["t9_output_dir"]).resolve()
    under_t9c = (root / T9C_ROOT).resolve() in out_dir.parents
    if not (under_t9c or (config_dir is None and out_dir == default_out)):
        raise ValueError(f"t9_output_dir = {paths['t9_output_dir']} không được phép: chỉ thư mục mặc định (không có KLTN_CONFIG_DIR) hoặc thư mục dưới {T9C_ROOT}/.")
    return dict(paths=paths, t9=cfg, campaigns=tuple(cfg.get("campaigns", DEFAULT_CAMPAIGNS)), run_p6=bool(cfg.get("run_p6", True)), expected_parts=dict(cfg.get("expected_parts", {})), out_dir=out_dir, config_dir=config_dir, config_sha256={str(path.relative_to(root)).replace("\\", "/"): file_sha256(path) for path in (paths_file, t9_file)})


def expected_parts(root, paths):
    """expected_parts của t9_config trong paths (configs/t9.json không có khóa này → {})."""
    return dict(json.loads((Path(root) / paths["t9_config"]).read_text(encoding="utf-8")).get("expected_parts", {}))


def check_parts(files, campaign, n_parts):
    """Bắt buộc đủ phần 1…n_parts liên tục, không trùng, không tệp nguyên (campaign_files dùng chung không kiểm thiếu phần)."""
    pattern = re.compile(rf"{re.escape(campaign)}_part_(\d+)(?:\.gzip)?\.parquet", re.IGNORECASE)
    parts = []
    for path in files:
        match = pattern.fullmatch(Path(path).name)
        if not match:
            raise ValueError(f"{campaign}: {Path(path).name} không phải tệp _part_<i>; cần đủ phần 1…{n_parts}.")
        parts.append(int(match[1]))
    missing = sorted(set(range(1, n_parts + 1)) - set(parts))
    if sorted(parts) != list(range(1, n_parts + 1)):
        raise ValueError(f"{campaign} cần đủ phần 1…{n_parts} liên tục, không trùng: có {sorted(parts)}, thiếu {missing}. DỪNG.")
    return parts


# --- Manifest (Bước 0) ---
def manifest(files, campaign, old_files, pilot):
    """Mỗi phần: tên, byte, sha256, số dòng (IO, control), năm đầu/cuối; tổng số tài khoản IO/control; sha256 tệp của chiến dịch cũ; đối chiếu part_1 với pilot T11b."""
    entries, frames = [], []
    for path in files:
        frame = harmonize_time(pd.read_parquet(path, columns=INPUT_COLUMNS))
        years = frame["post_time"].dt.year
        entries.append(dict(file=Path(path).name, bytes=Path(path).stat().st_size, sha256=file_sha256(path), rows=len(frame), rows_io=int((~frame["is_control"]).sum()), rows_control=int(frame["is_control"].sum()), year_start=int(years.min()), year_end=int(years.max())))
        frames.append(frame[["accountid", "is_control", "day"]])
    first = harmonize_time(pd.read_parquet(files[0], columns=INPUT_COLUMNS))
    daily = daily_coverage(first, EpisodeRules())
    part1 = dict(n_rows=len(first), first_day=str(daily.index.min().date()), last_day=str(daily.index.max().date()), io_actions=int(daily["io_actions"].sum()))
    expected = dict(n_rows=pilot["extra"]["n_rows"], first_day=pilot["pilot"]["first_day"], last_day=pilot["pilot"]["last_day"], io_actions=pilot["pilot"]["io_actions"])
    whole = pd.concat(frames, ignore_index=True)
    if whole.groupby("accountid")["is_control"].nunique().gt(1).any():
        raise ValueError(f"{campaign}: có tài khoản mang cả hai nhãn giữa các phần.")
    totals = dict(rows=len(whole), rows_io=int((~whole["is_control"]).sum()), rows_control=int(whole["is_control"].sum()), io_accounts=int(whole.loc[~whole["is_control"], "accountid"].nunique()), control_accounts=int(whole.loc[whole["is_control"], "accountid"].nunique()), first_day=str(whole["day"].min().date()), last_day=str(whole["day"].max().date()))
    old = {name: [dict(file=Path(path).name, bytes=Path(path).stat().st_size, sha256=file_sha256(path)) for path in paths] for name, paths in old_files.items()}
    return dict(campaign=campaign, license=LICENSE, source=SOURCE, n_files=len(entries), files=entries, totals=totals, pilot_part_1=dict(ours=part1, t11b=expected, match=part1 == expected), old_campaigns_sha256=old)


# --- Bảng số ngày hiện diện ---
def presence_row(frame, campaign, scope):
    """Số tài khoản, tài khoản–ngày, ngày/tài khoản của IO và control; cận dưới tỷ lệ control chỉ 1 ngày = 1 − (TK–ngày − TK)/TK và các giá trị chính xác (chỉ số tổng hợp)."""
    days = frame[["is_control", "accountid", "day"]].drop_duplicates().groupby(["is_control", "accountid"]).size()
    row = dict(campaign=campaign, scope=scope)
    per = {}
    for flag, label in ((False, "io"), (True, "ctrl")):
        values = days.xs(flag, level="is_control") if flag in days.index.get_level_values("is_control") else pd.Series(dtype=float)
        per[label] = values
        accounts, account_days = len(values), int(values.sum())
        row.update({f"accounts_{label}": accounts, f"account_days_{label}": account_days, f"days_per_account_{label}": account_days / accounts if accounts else np.nan})
    a, ad = row["accounts_ctrl"], row["account_days_ctrl"]
    row.update(ctrl_one_day_share_lower_bound=1 - (ad - a) / a if a else np.nan, ctrl_one_day_share_exact=float(per["ctrl"].eq(1).mean()) if a else np.nan, io_days_median=float(per["io"].median()) if len(per["io"]) else np.nan, io_one_day_share_exact=float(per["io"].eq(1).mean()) if len(per["io"]) else np.nan)
    return row


def presence_rows(frame, campaign, control_min=1):
    """Hai dòng: scope all_observed và covered_c{control_min} (ngày được phủ theo daily_coverage)."""
    # ASSUMPTION: presence_table tính lại từ dữ liệu gốc (harmonize_time trên các tệp Parquet), không đọc từ CSV của T9; account_days được đối chiếu với p2_account_day_activity.csv (check_presence).
    daily = daily_coverage(frame, EpisodeRules())
    covered = frame.loc[frame["day"].isin(daily.index[daily[f"covered_c{control_min}"]])]
    return [presence_row(frame, campaign, "all_observed"), presence_row(covered, campaign, f"covered_c{control_min}")]


def check_presence(table, p2):
    """account_days (IO, control) ở mọi scope trùng p2_account_day_activity.csv; 7 dòng cũ (all_observed) trùng Review 05 §3.2. Trả danh sách lệch."""
    problems = []
    labels = {"io": "IO", "ctrl": "Control"}
    for row in table.to_dict("records"):
        for label, name in labels.items():
            match = p2.loc[p2["campaign"].eq(row["campaign"]) & p2["scope"].eq(row["scope"]) & p2["label"].eq(name), "account_days"]
            if len(match) != 1 or int(match.iloc[0]) != int(row[f"account_days_{label}"]):
                problems.append(f"{row['campaign']} {row['scope']} {name}: account_days {row[f'account_days_{label}']} ≠ p2 {match.tolist()}")
        if row["scope"] == "all_observed" and row["campaign"] in REVIEW05_PRESENCE:
            ours = (row["accounts_io"], row["account_days_io"], row["accounts_ctrl"], row["account_days_ctrl"])
            if tuple(int(v) for v in ours) != REVIEW05_PRESENCE[row["campaign"]]:
                problems.append(f"{row['campaign']}: {ours} ≠ Review 05 §3.2 {REVIEW05_PRESENCE[row['campaign']]}")
    return problems


# --- Đối chiếu dòng của chiến dịch cũ ---
def read_text_table(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def compare_frames(new, old, name, key=None, drop=()):
    """So hai bảng dạng chuỗi (giữ nguyên văn bản số), cùng thứ tự cột; key: sắp theo các cột này trước khi so (mặc định giữ thứ tự tệp)."""
    out = dict(file=name, same_columns=list(new.columns) == list(old.columns))
    if not out["same_columns"]:
        return dict(out, identical=False, reason=f"cột khác: {list(new.columns)} vs {list(old.columns)}")
    new, old = new.drop(columns=list(drop)), old.drop(columns=list(drop))
    if key:
        new, old = (frame.sort_values(list(key), kind="stable") for frame in (new, old))
    new, old = new.reset_index(drop=True), old.reset_index(drop=True)
    out.update(n_rows_new=len(new), n_rows_old=len(old))
    if len(new) != len(old):
        return dict(out, identical=False, reason="số dòng khác")
    same = new == old
    return dict(out, identical=bool(same.all().all()), n_rows_diff=int((~same.all(axis=1)).sum()), columns_diff=sorted(new.columns[~same.all(axis=0)]))


def compare_old_rows(new_path, old_path, campaigns, key=None, drop=(), old_filter=None):
    """Dòng của `campaigns` trong hai CSV (old_filter(frame) → mặt nạ lọc thêm bảng cũ, vd. bỏ B1), so bằng compare_frames."""
    new, old = read_text_table(new_path), read_text_table(old_path)
    new, old = new.loc[new["campaign"].isin(campaigns)], old.loc[old["campaign"].isin(campaigns)]
    if old_filter is not None:
        old = old.loc[old_filter(old)]
    return compare_frames(new, old, Path(old_path).name, key, drop)


def p4b_summary(baselines, selection, seed, reps):
    """Như ô P5 của notebook T9: aggregate_episodes(F1_star_best_direction) trên dòng oracle, ghép set của p3_campaign_selection (control_min chính)."""
    oracle = baselines.drop_duplicates([*CHECKPOINT_KEYS, "method"])
    return aggregate_episodes(oracle, "F1_star_best_direction", seed, reps).merge(selection[["campaign", "set"]], on="campaign", validate="many_to_one")


def p4b_check(new_dir, old_dir, campaigns, seed, reps):
    """(1) summarize trên đúng 7 chiến dịch cũ từ p5_baselines mới phải trùng từng byte p4b_p5_summary cũ; (2) tệp 8 chiến dịch: estimate, n_episodes trùng mọi dòng cũ, ghi max |Δ| ci95 (RNG chung của aggregate_episodes)."""
    baselines = pd.read_csv(Path(new_dir) / "p5_baselines.csv", float_precision="round_trip")
    selection = pd.read_csv(Path(new_dir) / "p3_campaign_selection.csv")
    selection = selection.loc[selection["main_threshold"].astype(bool)]
    redo = p4b_summary(baselines.loc[baselines["campaign"].isin(campaigns)], selection, seed, reps)
    old_text = (Path(old_dir) / "p4b_p5_summary.csv").read_text(encoding="utf-8")
    byte_identical = redo.to_csv(index=False, lineterminator="\n") == old_text.replace("\r\n", "\n")
    keys = ["campaign", "checkpoint_type", "checkpoint_value", "method", "weighting"]
    new = pd.read_csv(Path(new_dir) / "p4b_p5_summary.csv", float_precision="round_trip")
    old = pd.read_csv(Path(old_dir) / "p4b_p5_summary.csv", float_precision="round_trip")
    merged = old.merge(new.loc[new["campaign"].isin(campaigns)], on=keys, how="outer", suffixes=("_old", "_new"), indicator=True)
    same_rows = bool(merged["_merge"].eq("both").all())
    same_est = same_rows and bool(np.allclose(merged["estimate_old"], merged["estimate_new"], rtol=0, atol=0, equal_nan=True)) and merged["n_episodes_old"].equals(merged["n_episodes_new"])
    deltas = {column: float((merged[f"{column}_old"] - merged[f"{column}_new"]).abs().max()) for column in ("ci95_low", "ci95_high")}
    changed = sorted(merged.loc[(merged["ci95_low_old"] - merged["ci95_low_new"]).abs().gt(0) | (merged["ci95_high_old"] - merged["ci95_high_new"]).abs().gt(0), "campaign"].unique())
    return dict(redo_7_byte_identical=byte_identical, rows_8_match_keys=same_rows, estimate_n_episodes_identical=same_est, max_abs_diff_ci95=deltas, campaigns_ci95_changed=changed)


# --- K_c, K (Bước 4) ---
def k_values(p2, campaign, control_min=1):
    """K_c = ceil(P90), K = ceil(median) hành động/tài khoản/ngày của IO trên covered_c{control_min} (ceil_k như check_k của run_p6_vc); kèm P10/median/P90 của IO và control."""
    scope = p2.loc[p2["campaign"].eq(campaign) & p2["scope"].eq(f"covered_c{control_min}")].set_index("label")
    io, ctrl = scope.loc["IO"], scope.loc["Control"]
    return dict(campaign=campaign, k_c=ceil_k(io["p90"]), cap_k=ceil_k(io["median"]), io_p10=float(io["p10"]), io_median=float(io["median"]), io_p90=float(io["p90"]), ctrl_p10=float(ctrl["p10"]), ctrl_median=float(ctrl["median"]), ctrl_p90=float(ctrl["p90"]))


K_NOTE = "K_c, K của chiến dịch mới ghi bằng run_t9c k --write từ reports/T9c/T9/p2_account_day_activity.csv (ceil_k của IO trên covered_c1), chốt trước mọi lần chạy B1 (Review-2026-11-28 §6.4); kiểm bằng run_t9c k --verify."


def config_with_k(vc, d1, p6, values, sets):
    """Bản sao config T9c sau khi chốt K: chiến dịch mới vào p5_campaigns + k_c (vc), campaigns + k_c (d1); cap_k_p6 chỉ khi set = main. Không đụng method_campaigns (vc, d1) hay campaigns (p6)."""
    vc, d1, p6 = (json.loads(json.dumps(cfg)) for cfg in (vc, d1, p6))
    for campaign, value in values.items():
        for cfg, key in ((vc, "p5_campaigns"), (d1, "campaigns")):
            if campaign not in cfg[key]:
                cfg[key].append(campaign)
            cfg["k_c"][campaign] = int(value["k_c"])
        if sets[campaign] == "main":
            p6["cap_k_p6"][campaign] = int(value["cap_k"])
        else:
            p6["cap_k_p6"].pop(campaign, None)
    for cfg in (vc, d1, p6):
        cfg["t9c_k_note"] = K_NOTE
    return vc, d1, p6


def verify_k(vc, d1, p6, values, sets, old_vc, old_p6):
    """Đối chiếu config T9c với K tính lại: mọi chiến dịch (cũ và mới) k_c của vc, d1 = ceil(P90); cap_k_p6 = ceil(median); chiến dịch cũ trùng configs/vc.json, p6.json; chiến dịch mới không ở method_campaigns hay campaigns của p6. Trả danh sách lệch."""
    problems = []
    for campaign, value in values.items():
        new = campaign not in old_vc["k_c"]
        for name, cfg in (("vc", vc), ("d1", d1)):
            if cfg["k_c"].get(campaign) != value["k_c"]:
                problems.append(f"{name}.k_c[{campaign}] = {cfg['k_c'].get(campaign)} ≠ {value['k_c']}")
        if not new and old_vc["k_c"][campaign] != value["k_c"]:
            problems.append(f"configs/vc.json k_c[{campaign}] = {old_vc['k_c'][campaign]} ≠ {value['k_c']}")
        if campaign in old_p6["cap_k_p6"] and old_p6["cap_k_p6"][campaign] != value["cap_k"]:
            problems.append(f"configs/p6.json cap_k_p6[{campaign}] = {old_p6['cap_k_p6'][campaign]} ≠ {value['cap_k']}")
        if campaign in p6["cap_k_p6"] and p6["cap_k_p6"][campaign] != value["cap_k"]:
            problems.append(f"p6.cap_k_p6[{campaign}] = {p6['cap_k_p6'][campaign]} ≠ {value['cap_k']}")
        if new:
            if campaign not in vc["p5_campaigns"] or campaign not in d1["campaigns"]:
                problems.append(f"{campaign} thiếu trong p5_campaigns (vc) hoặc campaigns (d1)")
            if campaign in vc["method_campaigns"] or campaign in d1["method_campaigns"] or campaign in p6["campaigns"]:
                problems.append(f"{campaign} không được ở method_campaigns hay campaigns của p6 trước Bước 7")
            if (campaign in p6["cap_k_p6"]) != (sets[campaign] == "main"):
                problems.append(f"cap_k_p6[{campaign}] phải có khi và chỉ khi set = main (set = {sets[campaign]})")
    return problems


def dump_config(path, cfg):
    """Ghi config như configs/t9c: mỗi khóa cấp một trên một dòng, UTF-8."""
    body = ",\n".join(f"    {json.dumps(key, ensure_ascii=False)}: {json.dumps(value, ensure_ascii=False)}" for key, value in cfg.items())
    Path(path).write_text("{\n" + body + "\n}\n", encoding="utf-8")


# --- LOCO 7 so với 8 chiến dịch ---
def mean_other(pool, campaign, score, direction, score_col):
    other = pool.loc[pool["campaign"].ne(campaign) & pool["eligible"].astype(bool)]
    return float(other.loc[other["method"].eq(score) & other["direction"].eq(direction), score_col].mean())


def loco_7_vs_8(pool, old_campaigns, new_campaigns, score_col):
    """loco_choice trên các chiến dịch cũ (7) và trên cũ + mới (8); một dòng mỗi chiến dịch, chiến dịch mới chỉ có lựa chọn 8."""
    rows = []
    small = pool.loc[pool["campaign"].isin(old_campaigns)]
    full = pool.loc[pool["campaign"].isin([*old_campaigns, *new_campaigns])]
    for campaign in [*old_campaigns, *new_campaigns]:
        row = dict(campaign=campaign, score_7=None, direction_7=None, mean_F1_other_7=np.nan)
        if campaign in old_campaigns:
            score, direction = loco_choice(small, campaign, score_col=score_col)
            row.update(score_7=score, direction_7=direction, mean_F1_other_7=mean_other(small, campaign, score, direction, score_col))
        score, direction = loco_choice(full, campaign, score_col=score_col)
        row.update(score_8=score, direction_8=direction, mean_F1_other_8=mean_other(full, campaign, score, direction, score_col))
        row["changed"] = None if row["score_7"] is None else bool((row["score_7"], row["direction_7"]) != (score, direction))
        rows.append(row)
    return pd.DataFrame(rows)


def check_loco_reference(table, reference, columns, tolerance=1e-12):
    """Lựa chọn 7 chiến dịch phải trùng tệp tham chiếu (cột score, direction, mean) và |Δ mean| ≤ tolerance; trả danh sách lệch."""
    score, direction, mean = columns
    ref = reference.set_index("campaign")
    problems = []
    for row in table.loc[table["score_7"].notna()].to_dict("records"):
        if row["campaign"] not in ref.index:
            problems.append(f"{row['campaign']}: không có trong tệp tham chiếu")
            continue
        r = ref.loc[row["campaign"]]
        if (row["score_7"], row["direction_7"]) != (r[score], r[direction]):
            problems.append(f"{row['campaign']}: lựa chọn {row['score_7']}/{row['direction_7']} ≠ {r[score]}/{r[direction]}")
        elif not abs(row["mean_F1_other_7"] - float(r[mean])) <= tolerance:
            problems.append(f"{row['campaign']}: mean_F1_other {row['mean_F1_other_7']!r} ≠ {float(r[mean])!r}")
    return problems


def paired_compare(m_table, r_table, method, ref, cmp):
    """B1 (m_table: episode, tau, n_io, n_ctrl, io_actions_episode, f1) − R (cùng cột) theo đợt bằng compare (T12), trọng số đều và io_actions_episode; assert mốc khớp."""
    from src.eval.t7_checkpoints import format_tau
    paired = m_table[["episode", "tau", "n_io", "n_ctrl", "io_actions_episode", "f1"]].merge(r_table[["episode", "tau", "n_io", "n_ctrl", "io_actions_episode", "f1"]], on="episode", suffixes=("_m", "_r"), validate="one_to_one")
    if not paired["tau_m"].map(format_tau).equals(paired["tau_r"].map(format_tau)):
        raise AssertionError(f"tau của {method} và {ref} khác nhau. DỪNG.")
    for column in ("n_io", "n_ctrl", "io_actions_episode"):
        if not paired[f"{column}_m"].astype(int).equals(paired[f"{column}_r"].astype(int)):
            raise AssertionError(f"{column} của {method} và {ref} khác nhau. DỪNG.")
    long = pd.concat([paired.assign(method=method, f1=paired["f1_m"]), paired.assign(method=ref, f1=paired["f1_r"])], ignore_index=True).rename(columns={"io_actions_episode_m": "io_actions_episode"})[["episode", "method", "f1", "io_actions_episode"]]
    out = {}
    for weighting, column in cmp["weightings"].items():
        out[weighting] = compare(long, method, ref, delta=cmp["delta"], n_boot=cmp["n_boot"], seed=cmp["bootstrap_seed"], weights=column, min_episodes=cmp["min_episodes"])
    return out


# --- Ước tính thời gian B1 (Bước 6) ---
def runtime_fit(x, runtime):
    """log(runtime) = a + b·log(x) bằng bình phương tối thiểu; trả a, b, R², số điểm, phần dư P10/P90 (thang log)."""
    lx, ly = np.log(np.asarray(x, dtype=float)), np.log(np.asarray(runtime, dtype=float))
    b, a = np.polyfit(lx, ly, 1)
    resid = ly - (a + b * lx)
    total = float(((ly - ly.mean()) ** 2).sum())
    return dict(a=float(a), b=float(b), r2=float(1 - (resid ** 2).sum() / total) if total > 0 else np.nan, n_points=len(lx), resid_p10=float(np.quantile(resid, 0.10)), resid_p90=float(np.quantile(resid, 0.90)))


def predict_hours(fit, x, n_seeds):
    """Tổng giờ CPU dự báo cho các mốc có số hành động x (mỗi mốc n_seeds đơn vị), kèm khoảng theo phần dư P10–P90."""
    # ASSUMPTION: khoảng P10–P90 nhân cả tổng với một hệ số phần dư chung (exp(phần dư P10/P90)), không cộng phần dư từng đơn vị; khoảng chỉ phản ánh phần dư trong vùng x đã khớp.
    seconds = np.exp(fit["a"] + fit["b"] * np.log(np.asarray(x, dtype=float))).sum() * n_seeds
    return dict(hours=seconds / 3600, hours_p10=seconds * np.exp(fit["resid_p10"]) / 3600, hours_p90=seconds * np.exp(fit["resid_p90"]) / 3600)


# --- russia5_summary.json ---
def auc_q25_table(summary, campaign, scores, directions, q_main):
    """AUC trung bình và số đợt ở mốc io_pct q_main của `campaign` từ d1_p5_summary.csv: {giao thức: {TRIV_<điểm>_<chiều>: {auc_mean, n_episodes}}}, đủ điểm × chiều."""
    part = summary.loc[summary["campaign"].eq(campaign) & summary["checkpoint_type"].eq("io_pct") & np.isclose(summary["q"].astype(float), q_main) & summary["method"].isin(scores) & summary["direction"].isin(directions)]
    out = {}
    for protocol, rows in part.groupby("protocol", sort=True):
        out[protocol] = {f"TRIV_{row['method']}_{row['direction']}": dict(auc_mean=float(row["auc_mean"]), n_episodes=int(row["n_episodes"])) for row in rows.sort_values(["method", "direction"]).to_dict("records")}
        if len(out[protocol]) != len(scores) * len(directions):
            raise AssertionError(f"{campaign} {protocol}: {len(out[protocol])} tổ hợp AUC, cần {len(scores) * len(directions)}.")
    return out


def eligible_flags(counts, min_episodes):
    """Cờ số đợt eligible ≥ min_episodes theo giao thức."""
    return {protocol: bool(n >= min_episodes) for protocol, n in counts.items()}


# --- Giấy phép ---
def forbidden_columns(frame):
    """Cột có tên chứa account/post/hashtag/url/mention mà không phải cột đếm (số/bool/trống)."""
    bad = []
    for column in frame.columns:
        if any(token in str(column).lower() for token in FORBIDDEN_TOKENS):
            values = frame[column].dropna()
            if len(values) and not (pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values)):
                bad.append(column)
    return bad


# --- Trạng thái cây làm việc ---
CODE_SCOPE = ("src", "scripts", "configs", "tests", "notebooks/T9_EDA_Seckin.ipynb")  # phạm vi code_dirty của T9c (run_p6_vc + notebook T9)


def preexisting_entries(porcelain, exclude=(T9C_ROOT,)):
    """Dòng `git status --porcelain` ngoài CODE_SCOPE và ngoài thư mục kết quả T9c: các mục có sẵn (sửa, xóa, chưa track) phải giữ nguyên qua mọi commit T9c."""
    out = []
    for line in porcelain.splitlines():
        if not line.strip():
            continue
        path = line[3:].strip().strip('"').split(" -> ")[-1]
        if any(path == item or path.startswith(f"{item.rstrip('/')}/") for item in (*CODE_SCOPE, *exclude)):
            continue
        out.append(line.rstrip())
    return sorted(out)
