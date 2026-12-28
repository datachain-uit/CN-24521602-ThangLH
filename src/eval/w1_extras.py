"""Phần dùng chung của W1-ext, W1-drop, W1-sim mở rộng (configs/w1_ext.json, w1_drop.json, w1_sim_ext.json).

B1-score và recall theo mức hoạt động của mỗi lượt W1; hash config, run.json không lộ thông tin cá nhân, cổng so với CSV đã commit, thư mục phần chạy tiếp được theo đợt.
Accountid và phân hoạch chỉ giữ trong bộ nhớ; mọi dòng trả về là số tổng hợp.
"""
from __future__ import annotations

import csv
import getpass
import hashlib
import json
import os
import platform
import re
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

from src.eval.metrics import best_cluster_scores
from src.eval.presence import permutation_scores

ROOT = Path(__file__).resolve().parents[2]
RUN_TAG = "env-khoa-v1"  # một tag cho mọi lượt chính thức; tag trong config chỉ là nhãn
CODE = ("src", "scripts", "configs", "tests", "notebooks/T9_EDA_Seckin.ipynb")  # notebook T9 cũng sinh số liệu
JOBS = "jobs"  # ngoài CODE: sửa tệp job rồi gửi lại được, chỉ cảnh báo
SCORE_FIELDS = ["n_io", "n_ctrl", "auc", "f1_mean20", "f1_min", "f1_max", "f1_std", "share_zero"]


# --- B1-score ---
def round_significant(values, digits):
    """Làm tròn từng giá trị tới `digits` chữ số có nghĩa, để sai số dấu phẩy động không thay cho phép phá hòa."""
    return values.map(lambda value: float(f"{float(value):.{int(digits) - 1}e}"))


def multiplex_strength(graphs, info, layers, digits=12):
    """Bậc có trọng số trên mạng đa lớp của B1: Σ lớp (edges_author của lớp / tổng) × (bậc có trọng số), làm tròn trước khi xếp hạng. Nút cô lập có điểm 0."""
    edges = np.array([info[layer]["edges_author"] for layer in layers], dtype=float)
    share = edges / edges.sum() if edges.sum() else edges
    total = None
    for weight, graph in zip(share, graphs, strict=True):
        degree = pd.Series(dict(graph.degree(weight="weight")), dtype=float) * weight
        total = degree if total is None else total.add(degree)
    if total.isna().any():
        raise AssertionError("Các lớp không có cùng tập nút.")
    return round_significant(total, digits)


def b1_score_row(strength, current, permutation_seeds):
    """Một dòng B1-score của một ngày: permutation_scores (20 hoán vị), chỉ chiều high."""
    labels = ~current.groupby("accountid")["is_control"].first()
    score = strength.reindex(labels.index)
    if score.isna().any():
        raise AssertionError("B1-score thiếu tài khoản của tập đánh giá.")
    found = permutation_scores(score.rename("B1_score").to_frame(), labels, list(permutation_seeds))
    row = found.loc[found["direction"].eq("high")].iloc[0]
    return dict(n_io=int(labels.sum()), n_ctrl=int((~labels).sum()), **{key: float(row[key]) for key in ("auc", "f1_mean20", "f1_min", "f1_max", "f1_std")}, share_zero=float(score.eq(0).mean()))


# --- Recall theo mức hoạt động ---
def bin_name(low, high):
    return f"{low}p" if high is None else str(low) if low == high else f"{low}_{high}"


def recall_fields(bins):
    names = [bin_name(*item) for item in bins]
    return [f"n_io_{name}" for name in names] + [f"n_hit_{name}" for name in names]


def recall_row(partition, current, truth, counts, bins, recall_star):
    """n_io, n_hit theo mức số bài trong ngày của IO (counts: số bài theo tài khoản). Cụm tốt nhất như F1*; assert Σ n_hit / n_io = recall_star."""
    population = set(current["accountid"])
    restricted = [cluster & population for cluster in partition if cluster & population]
    index = best_cluster_scores(restricted, truth, return_index=True)[3]
    hits = restricted[index] & truth if index >= 0 else set()
    actions = counts.reindex(sorted(truth))
    if actions.isna().any() or actions.lt(1).any():
        raise AssertionError("Có IO không có số bài trong ngày.")
    is_hit = np.array([account in hits for account in actions.index], dtype=bool)
    out = {}
    for low, high in bins:
        inside = actions.ge(low).to_numpy() & (np.ones(len(actions), dtype=bool) if high is None else actions.le(high).to_numpy())
        out[f"n_io_{bin_name(low, high)}"] = int(inside.sum())
        out[f"n_hit_{bin_name(low, high)}"] = int((inside & is_hit).sum())
    n_io = sum(value for key, value in out.items() if key.startswith("n_io_"))
    n_hit = sum(value for key, value in out.items() if key.startswith("n_hit_"))
    if n_io != len(truth) or abs(n_hit / n_io - recall_star) > 1e-12:
        raise AssertionError("Recall theo mức hoạt động không khớp recall_star.")
    return out


def extras_of(found, method, counts, score_cfg, recall_cfg, permutation_seeds):
    """Phần ghi thêm của một lượt (dict do day_hook / unit_hook truyền ra): (dòng B1-score, [dòng recall theo Leiden seed × cách đếm]). counts: {cách đếm: số bài theo tài khoản}."""
    strength = multiplex_strength(found["graphs"], found["info"], found["layers"], score_cfg["significant_digits"])
    score = b1_score_row(strength, found["current"], permutation_seeds)
    recalls = []
    for row in found["rows"]:
        if row["method"] != method:
            continue
        seed = int(row["leiden_seed"])
        for name, values in counts.items():
            recalls.append(dict(leiden_seed=seed, count_by=name, **recall_row(found["partitions"][(method, seed)], found["current"], found["truth"], values, recall_cfg["bins"], row["recall_star"])))
    return score, recalls


def recall_summary(frame, cell_columns, unit_column, seed_column, bins):
    """Cộng n_hit, n_io trong đợt, trung bình các seed, rồi trung bình các đợt có mức đó; kèm số đợt. unit_column: đợt (dữ liệu thật) hoặc data seed."""
    rows = []
    fields = recall_fields(bins)
    sums = frame.groupby([*cell_columns, unit_column, seed_column], dropna=False)[fields].sum().reset_index()
    for low, high in bins:
        name = bin_name(low, high)
        part = sums.loc[sums[f"n_io_{name}"].gt(0)]
        part = part.assign(recall=part[f"n_hit_{name}"] / part[f"n_io_{name}"])
        by_unit = part.groupby([*cell_columns, unit_column], dropna=False).agg(recall=("recall", "mean"), n_io=(f"n_io_{name}", "first")).reset_index()
        for key, found in by_unit.groupby(list(cell_columns), dropna=False):
            rows.append(dict(zip(cell_columns, key), activity=name, recall=float(found["recall"].mean()), n_units=len(found), n_io_total=int(found["n_io"].sum())))
    return pd.DataFrame(rows, columns=[*cell_columns, "activity", "recall", "n_units", "n_io_total"])


# --- Config ---
def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _unique_keys(pairs):
    """object_pairs_hook: khóa trùng thì báo lỗi, vì json.loads lặng lẽ giữ khóa sau."""
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError(f"Khóa JSON trùng: {sorted({key for key, _ in pairs if [name for name, _ in pairs].count(key) > 1})}.")
    return out


def config_sha256(path):
    """sha256 của nội dung JSON chuẩn hóa: không phụ thuộc xuống dòng, thụt lề, thứ tự khóa."""
    node = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    return hashlib.sha256(json.dumps(node, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def is_ref(node):
    return isinstance(node, dict) and "file" in node and "key" in node


def resolve_refs(node, root=ROOT):
    """Thay mọi {file, key} (key dạng a.b là khóa lồng) bằng giá trị; thiếu tệp hoặc khóa thì báo lỗi."""
    if is_ref(node):
        value = read_json(Path(root) / node["file"])
        for key in node["key"].split("."):
            value = value[key]
        return resolve_refs(value, root)
    if isinstance(node, dict):
        return {key: resolve_refs(value, root) for key, value in node.items()}
    if isinstance(node, list):
        return [resolve_refs(value, root) for value in node]
    return node


def referenced_configs(node):
    """Mọi đường dẫn configs/*.json được dẫn trong config."""
    if isinstance(node, dict):
        return set().union(*[referenced_configs(value) for value in node.values()], set())
    if isinstance(node, list):
        return set().union(*[referenced_configs(value) for value in node], set())
    return {node} if isinstance(node, str) and re.fullmatch(r"configs/[\w/]+\.json", node) else set()


def config_hashes(path, extra=(), root=ROOT):
    """{tệp: hash JSON chuẩn hóa} của config và mọi config nó dẫn tới (một bước), cùng các tệp trong extra."""
    names = {str(path)} | referenced_configs(read_json(Path(root) / path)) | set(extra)
    return {name: config_sha256(Path(root) / name) for name in sorted(names)}


# --- Git ---
def _git(*args, root=ROOT):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)


def head_tags(root=ROOT):
    """Mọi tag trỏ vào HEAD (ba tag cùng một commit nên không dùng git describe)."""
    return sorted(_git("tag", "--points-at", "HEAD", root=root).stdout.split())


def code_changes(root=ROOT):
    """Dòng `git status --porcelain` của CODE (sửa, xóa, chưa track)."""
    return _git("status", "--porcelain", "--", *CODE, root=root).stdout.splitlines()


def same_code(left, right=None, root=ROOT):
    """CODE không đổi giữa hai commit hoặc tag; right trống thì so với cây làm việc. Thiếu commit thì False."""
    return _git("diff", "--quiet", left, *([right] if right else []), "--", *CODE, root=root).returncode == 0


def official_run(root=ROOT):
    """Điều kiện của mọi lượt chính thức: CODE sạch và trùng RUN_TAG. HEAD được có thêm commit chỉ chứa kết quả."""
    return not code_changes(root) and same_code(RUN_TAG, root=root)


def run_tag(root=ROOT):
    """Giá trị run_tag ghi vào run.json: RUN_TAG khi đạt official_run, ngược lại None."""
    return RUN_TAG if official_run(root) else None


def require_official(root=ROOT):
    dirty = code_changes(root)
    if dirty:
        raise SystemExit(f"TỪ CHỐI: cây không sạch: {dirty}.")
    if _git("rev-parse", "-q", "--verify", f"refs/tags/{RUN_TAG}", root=root).returncode:
        raise SystemExit(f"TỪ CHỐI: thiếu tag {RUN_TAG}.")
    if not same_code(RUN_TAG, root=root):
        changed = _git("diff", "--name-only", RUN_TAG, "--", *CODE, root=root).stdout.split()
        raise SystemExit(f"TỪ CHỐI: mã khác tag {RUN_TAG}: {changed}.")


def warn_jobs(root=ROOT):
    """Tệp trong jobs/ khác RUN_TAG: chỉ in cảnh báo vào log, không dừng."""
    changed = _git("diff", "--name-only", RUN_TAG, "--", JOBS, root=root).stdout.split() + _git("ls-files", "--others", "--exclude-standard", "--", JOBS, root=root).stdout.split()
    if changed:
        print(f"CẢNH BÁO: jobs/ khác tag {RUN_TAG}: {sorted(changed)}.", flush=True)
    return sorted(changed)


def code_state(root=ROOT):
    """commit, tag trỏ vào HEAD, run_tag, code_dirty của CODE."""
    return dict(commit=_git("rev-parse", "HEAD", root=root).stdout.strip() or None, tags=head_tags(root), run_tag=run_tag(root), code_dirty=bool(code_changes(root)))


def check_clean(state):
    if state["code_dirty"] or not state["commit"]:
        raise SystemExit(f"TỪ CHỐI: code_dirty = True ({', '.join(CODE)}).")


# --- run.json ---
def private_words(env=None):
    """Tên máy và tên người dùng của môi trường (Windows và Linux)."""
    if env is None:
        env = dict(os.environ)
        env["_HOST"] = socket.gethostname()
        try:
            env["_USER"] = getpass.getuser()
        except (OSError, KeyError, ImportError):
            pass
    names = ("COMPUTERNAME", "HOSTNAME", "USERNAME", "USER", "LOGNAME", "_HOST", "_USER")
    return sorted({env[name].strip() for name in names if len(env.get(name, "").strip()) >= 2})


def check_private(text, env=None):
    """Dừng khi nội dung có ổ đĩa kiểu X:\\, /home/, /Users/, tên máy hoặc tên người dùng. Thông báo không in lại giá trị tìm thấy."""
    if re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", text) or re.search(r"[\\/](home|users)[\\/]", text, re.IGNORECASE):
        raise SystemExit("TỪ CHỐI ghi: nội dung có đường dẫn cá nhân.")
    for word in private_words(env):
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(word)}(?![A-Za-z0-9])", text, re.IGNORECASE):
            raise SystemExit("TỪ CHỐI ghi: nội dung có tên máy hoặc tên người dùng.")


def clean_args(args):
    """vars(args), mọi tham số thư mục (một hoặc danh sách) chỉ giữ tên thư mục cuối. PureWindowsPath hiểu cả \\ và /, nên đúng trên Windows lẫn Linux."""
    last = lambda value: [PureWindowsPath(item).name for item in value] if isinstance(value, (list, tuple)) else PureWindowsPath(value).name  # noqa: E731
    return {key: last(value) if key.endswith("_dir") and value else value for key, value in vars(args).items()}


def write_json(path, payload, env=None):
    text = json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n"
    check_private(text, env)
    temp = Path(path).with_suffix(".json.tmp")
    temp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temp, path)


def machine_label(spec, required=True):
    """Nhãn máy từ biến spec["env"] (KLTN_MACHINE), chỉ nhận spec["labels"]; không lấy từ tên máy. required=False (merge): thiếu thì trả None."""
    label = os.environ.get(spec["env"], "").strip()
    if label in spec["labels"]:
        return label
    if not label and not required:
        return None
    raise SystemExit(f"TỪ CHỐI: {spec['env']} phải là một trong {spec['labels']}.")


def system_name():
    """Windows: tên và bản chính, không có số build. Linux: tên và phiên bản bản phân phối, không có kernel."""
    if platform.system() != "Linux":
        return f"{platform.system()} {platform.release()}"
    try:
        found = platform.freedesktop_os_release()
    except OSError:
        return "Linux"
    return f"{found.get('NAME', 'Linux')} {found.get('VERSION_ID', '')}".strip()


def cpu_name():
    if platform.system() == "Windows":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    info = Path("/proc/cpuinfo")
    found = re.search(r"^model name\s*:\s*(.+)$", info.read_text(encoding="utf-8"), re.MULTILINE) if info.is_file() else None
    return found.group(1).strip() if found else platform.processor()


def environment(machine=None):
    from scripts.run_t7 import package_versions

    return dict(machine=machine, python=platform.python_version(), system=system_name(), cpu=cpu_name(), packages=package_versions())


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --- CSV ---
def read_rows(path, columns):
    """CSV dạng chuỗi; rỗng nếu chưa có; sai schema thì báo lỗi."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame(columns=columns, dtype=str)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(frame.columns) != list(columns):
        raise ValueError(f"{path.name} không đúng schema.")
    return frame


def write_rows(path, frame, columns):
    from scripts.summarize_qt19 import assert_no_account_ids

    frame = frame.reindex(columns=columns)
    assert_no_account_ids(frame, Path(path).name)
    temp = Path(path).with_suffix(".csv.tmp")
    frame.to_csv(temp, index=False, encoding="utf-8")
    os.replace(temp, path)


def as_text(rows, columns):
    """Bảng chuỗi đúng như khi ghi CSV bằng append_rows (để so với CSV đọc lại)."""
    from scripts.run_t13 import _text

    return pd.DataFrame([{column: str(_text(column, row[column])) for column in columns} for row in rows], columns=columns, dtype=str)


# --- Cổng ---
def _key_text(value):
    """'17', '17.0' và 17 cùng một khóa."""
    try:
        return repr(float(value))
    except ValueError:
        return str(value)


def gate_compare(new, old, keys, columns, tolerance):
    """So hai bảng chuỗi theo khóa: tập khóa trùng hẳn, cột số lệch ≤ tolerance, ô trống và cột chữ trùng hẳn. Trả dict(passed, n_rows, max_diff, failed {cột: số dòng lệch}, note)."""
    index = lambda frame: pd.MultiIndex.from_arrays([frame[key].map(_key_text) for key in keys])  # noqa: E731
    a, b = new[columns].set_axis(index(new)), old[columns].set_axis(index(old))
    out = dict(passed=False, n_rows=len(a), n_expected=len(b), max_diff=0.0, failed={}, note="")
    if a.index.has_duplicates or b.index.has_duplicates:
        return dict(out, note="khóa trùng")
    if len(a) != len(b) or len(a.index.difference(b.index)):
        return dict(out, note="tập khóa khác")
    b = b.reindex(a.index)
    for column in columns:
        x, y = pd.to_numeric(a[column], errors="coerce"), pd.to_numeric(b[column], errors="coerce")
        number = x.notna() & y.notna()
        diff = (x - y).abs().where(number)
        bad = (number & diff.gt(tolerance)) | (~number & a[column].ne(b[column]))
        if number.any():
            out["max_diff"] = max(out["max_diff"], float(diff.max()))
        if bad.any():
            out["failed"][column] = int(bad.sum())
    out["passed"] = not out["failed"]
    if out["failed"]:
        out["note"] = "chỉ lệch beta" if all(column.startswith("beta_") for column in out["failed"]) else "lệch cả cột khác beta"
    return out


# --- Thư mục phần ---
DONE_COLUMNS = ["stage", "unit", "rows", "seconds"]


def check_same_part(name, run, identity, environment=None):
    """Chỉ chạy tiếp khi run.json của phần có cùng identity và cùng môi trường."""
    wrong = [key for key, value in identity.items() if run.get(key) != value]
    if environment is not None and run.get("environment") != environment:
        wrong.append("environment")
    if wrong:
        raise SystemExit(f"TỪ CHỐI chạy tiếp {name}: {', '.join(wrong)} khác run.json của phần.")


class PartStore:
    """Một thư mục phần (biến thể × chiến dịch × giao thức), chạy tiếp theo đợt.

    tables: {tên: (giai đoạn, cột)}; mọi bảng có cột episode. Đợt chỉ tính là xong khi có dòng trong done.csv (ghi sau cùng) và đủ số dòng; đợt dở dang bị xóa rồi chạy lại.
    identity (commit, hash config, tên phần) và environment (nhãn máy, phiên bản) phải trùng run.json có sẵn. environment nằm ngoài identity vì hai máy khác nhau.
    """

    def __init__(self, directory, tables, identity, environment=None):
        self.dir, self.tables, self.identity = Path(directory), tables, identity
        self.dir.mkdir(parents=True, exist_ok=True)
        self.run_path = self.dir / "run.json"
        self.run = read_json(self.run_path) if self.run_path.is_file() else dict(identity, environment=environment, created_utc=now(), complete=False, gates={}, seconds={}, peak_rss_mb=None, info={})
        check_same_part(self.dir.name, self.run, identity, environment)
        self.done = self._trim()
        self.save()

    def path(self, name):
        return self.dir / f"{name}.csv"

    def _trim(self):
        log = read_rows(self.path("done"), DONE_COLUMNS)
        frames = {name: read_rows(self.path(name), columns) for name, (_, columns) in self.tables.items()}
        sizes = {name: frame.groupby("episode").size().to_dict() for name, frame in frames.items()}
        done = set()
        for row in log.to_dict("records"):
            try:
                expected = json.loads(row["rows"])
            except (TypeError, ValueError):
                continue
            if all(sizes[name].get(row["unit"], 0) == count for name, count in expected.items()):
                done.add((row["stage"], row["unit"]))
        for name, frame in frames.items():
            stage = self.tables[name][0]
            keep = frame["episode"].map(lambda unit, stage=stage: (stage, unit) in done).astype(bool)
            if len(frame) and not keep.all():
                write_rows(self.path(name), frame.loc[keep], self.tables[name][1])
        keep = [(row["stage"], row["unit"]) in done for row in log.to_dict("records")]
        if len(log) and not all(keep):
            write_rows(self.path("done"), log.loc[keep], DONE_COLUMNS)
        return done

    def add(self, stage, episode, rows, seconds):
        """Ghi mọi bảng của một đợt rồi mới ghi done.csv."""
        from scripts.run_b2 import append_rows

        unit = str(int(episode))
        for name, found in rows.items():
            if self.tables[name][0] != stage:
                raise ValueError(f"Bảng {name} không thuộc giai đoạn {stage}.")
            if found:
                append_rows(self.path(name), found, self.tables[name][1])
        new = not self.path("done").is_file()
        with self.path("done").open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=DONE_COLUMNS)
            if new:
                writer.writeheader()
            writer.writerow(dict(stage=stage, unit=unit, rows=json.dumps({name: len(found) for name, found in rows.items()}), seconds=round(seconds, 2)))
        self.done.add((stage, unit))
        self.save()

    def read(self, name):
        return read_rows(self.path(name), self.tables[name][1])

    def save(self, **changes):
        from scripts.run_p6_vc import peak_memory_mb

        self.run.update(changes, updated_utc=now())
        self.run["peak_rss_mb"] = max(self.run["peak_rss_mb"] or 0.0, peak_memory_mb() or 0.0)
        log = read_rows(self.path("done"), DONE_COLUMNS)
        self.run["seconds"] = log["seconds"].astype(float).groupby(log["stage"]).sum().round(1).to_dict()
        if self.run["complete"]:
            self.run["n_rows"] = {name: len(self.read(name)) for name in self.tables}
        write_json(self.run_path, self.run)


def gate_failures(gates):
    return sorted(name for name, gate in gates.items() if not gate["passed"])


def merge_parts(directories, tables, keys, identity):
    """Ghép các phần: cùng commit, cùng hash config (identity), xong hết, mọi cổng đạt, không trùng khóa. Trả ({tên: bảng chuỗi}, [run.json của từng phần])."""
    runs, frames = [], {name: [] for name in tables}
    for directory in map(Path, directories):
        if not (directory / "run.json").is_file():
            raise SystemExit(f"TỪ CHỐI merge: thiếu phần {directory.name}.")
        run = read_json(directory / "run.json")
        wrong = [key for key, value in identity.items() if run.get(key) != value]
        if wrong:
            raise SystemExit(f"TỪ CHỐI merge: {directory.name} khác {', '.join(wrong)}.")
        if not run["complete"]:
            raise SystemExit(f"TỪ CHỐI merge: {directory.name} chưa xong.")
        if not run["gates"] or gate_failures(run["gates"]):
            raise SystemExit(f"TỪ CHỐI merge: {directory.name} có cổng chưa đạt {gate_failures(run['gates'])}.")
        for name, columns in tables.items():
            frame = read_rows(directory / f"{name}.csv", columns)
            if len(frame) != run["n_rows"].get(name, 0):
                raise SystemExit(f"TỪ CHỐI merge: {directory.name}/{name}.csv có {len(frame)} dòng, run.json ghi {run['n_rows'].get(name, 0)}.")
            frames[name].append(frame)
        runs.append(run)
    out = {}
    for name, columns in tables.items():
        found = [frame for frame in frames[name] if len(frame)]
        out[name] = pd.concat(found, ignore_index=True) if found else pd.DataFrame(columns=columns, dtype=str)
        if out[name].duplicated(keys[name]).any():
            raise SystemExit(f"TỪ CHỐI merge: trùng khóa ở {name}.")
    return out, runs


def check_counts(found, expected):
    """Số dòng thật so với expected_rows của config; lệch thì từ chối."""
    wrong = {name: (found.get(name), count) for name, count in expected.items() if found.get(name) != count}
    if wrong:
        raise SystemExit(f"TỪ CHỐI merge: số dòng (có, cần) {wrong}.")
