"""B1-R5 trên Kaggle theo Review-2026-12-07 §6.2 (Russia_5, GOC 16 và 24; kiểm chéo GOC 13). Một tệp, hai vai:

1) Điều phối (chạy trong ô notebook, Internet OFF): in nproc/free, assert KHÔNG có mạng, kiểm sha256 mọi tệp theo upload_manifest.json, giải nén mã (git archive ở tag), tạo venv và cài đúng các wheel đã đóng gói (--no-index), assert phiên bản, rồi gọi vai worker trong venv. Kết quả: /kaggle/working/b1r5_out/ và b1r5_out_<MODE>.zip.
2) Worker (--worker): chỉ dựng đồ thị, chọn β (không nhãn) và Leiden trên sự kiện đã đặt bí danh; xuất β, số cụm, số cặp/cạnh, thời gian, RSS đỉnh và phân hoạch theo bí danh. Không tính F1*, G hay null (Kaggle không có nhãn). Máy SV dùng đúng worker này cho phần local của kiểm chéo.

Biến môi trường của ô notebook: MODE = crosscheck | run; B1R5_DATASET = thư mục dataset (vd. /kaggle/input/b1r5-hashed).
MODE = crosscheck: tự kiểm cộng Kahan + GOC 13 seed 42 (kèm trọng số cạnh, không ID). MODE = run: như crosscheck rồi GOC 16, 24 seed 42–44.
Mỗi bước sai thì raise và dừng.
"""
import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORK = Path("/kaggle/working")


# --- Worker ---
def kahan_selfcheck():
    """EdgePairs.edge_weights (pandas của venv) trùng từng bit tổng Kahan viết tay theo thứ tự dòng, kể cả cạnh rất lớn đứng riêng một khối."""
    import numpy as np
    from src.graph.time_aware import EdgePairs
    rng = np.random.default_rng(11)
    counts = np.array([3, 250_000, 1, 40, 120_000])
    total = int(counts.sum())
    pairs = EdgePairs(["a", "b", "c", "d"], [0, 0, 1, 1, 2], [1, 2, 2, 3, 3], counts, rng.integers(0, 5000, total).astype(np.int32), rng.integers(2, 40, total).astype(np.int32), 10.0)
    for beta in (0.0, 0.37, 12.5):
        weights = pairs.w0(0, total) * np.exp(-beta * pairs.dd(0, total))
        manual = []
        for e in range(pairs.n_edges):
            s, c = 0.0, 0.0
            for value in weights[pairs.starts[e]:pairs.starts[e + 1]]:
                y = value - c
                t = s + y
                c = (t - s) - y
                s = t
            manual.append(s)
        for limit in (1, 7, 10**9):
            if not np.array_equal(pairs.edge_weights(beta, limit=limit), np.array(manual)):
                raise AssertionError("Kahan self-check LỆCH: edge_weights khác tổng Kahan viết tay.")
    return dict(passed=True, cases=9)


def peak_rss_mb():
    import psutil
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)
    if peak is not None:
        return round(peak / 2**20, 1)
    import resource
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def run_episode(data, nodes_table, mark, seeds, params, out_dir, save_weights):
    """Một đợt: sự kiện t_min ≤ τ, timestamp phút như build_events; nút = bí danh có cờ in_<đợt>; ghép cặp, β, đồ thị một lần; Leiden mỗi seed."""
    import numpy as np
    import pandas as pd
    from src.eval.t7_checkpoints import build_b1_graphs, checkpoint_pairs, leiden_multiplex
    tau = pd.Timestamp(mark["tau"])
    episode = int(mark["episode"])
    rows = data.loc[data["t_min"] <= tau]
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    events = pd.DataFrame({"user_id": rows["user"].to_numpy(), "timestamp": ((rows["t_min"] - epoch) // pd.Timedelta(minutes=1)).to_numpy(dtype=np.int64), "content_id": rows["content"].to_numpy(), "action_type": rows["action_type"].to_numpy()})
    nodes = sorted(nodes_table.loc[nodes_table[f"in_{episode}"], "user"])
    layers = tuple(mark["layers"])
    clock = time.perf_counter()
    pairs = checkpoint_pairs(events, layers, tau)
    pairs_s = time.perf_counter() - clock
    counts = {layer: len(found) for layer, found in pairs.items()}
    clock = time.perf_counter()
    graphs, info = build_b1_graphs(pairs, nodes, True, tau, tuple(params["beta_bounds"]), params["beta_seed"], params["edge_tolerance"], params["brent_xatol"])
    graphs_s = time.perf_counter() - clock
    del pairs
    if save_weights:
        for layer, graph in zip(layers, graphs):
            np.save(out_dir / f"weights_{episode}_{layer}.npy", np.array([w for *_, w in graph.edges(data="weight")], dtype=np.float64))
    results = []
    for seed in seeds:
        clock = time.perf_counter()
        partition = leiden_multiplex(graphs, nodes, seed, [info[layer]["edges_author"] for layer in layers])
        leiden_s = time.perf_counter() - clock
        pd.DataFrame({"user": [user for cluster in partition for user in sorted(cluster)], "cluster": [index for index, cluster in enumerate(partition) for _ in cluster]}).to_parquet(out_dir / f"partition_{episode}_{seed}.parquet", index=False)
        results.append(dict(episode=episode, seed=int(seed), tau=mark["tau"], n_nodes=len(nodes), n_events=len(events), pairs_by_layer=counts, edges_author_by_layer={layer: int(info[layer]["edges_author"]) for layer in layers}, edges_by_layer={layer: graph.number_of_edges() for layer, graph in zip(layers, graphs)}, beta_by_layer={layer: repr(float(info[layer]["beta"])) for layer in layers}, q_by_layer={layer: repr(float(info[layer]["q"])) for layer in layers}, nfev_by_layer={layer: int(info[layer]["nfev"]) for layer in layers}, n_clusters=len(partition), n_clusters_ge2=sum(1 for cluster in partition if len(cluster) >= 2), pairs_s=round(pairs_s, 2), graphs_s=round(graphs_s, 2), leiden_s=round(leiden_s, 2), peak_rss_mb=peak_rss_mb()))
        print(json.dumps(results[-1]), flush=True)
    return results


def worker(data_dir, out_dir, mode):
    """Đọc sự kiện/nút/mốc đã đặt bí danh, chạy đợt kiểm chéo (và đợt lớn khi mode = run), ghi metrics.json."""
    import pandas as pd
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    marks = json.loads((data_dir / "marks.json").read_text(encoding="utf-8"))
    params = marks["params"]
    data = pd.read_parquet(data_dir / "events.parquet")
    nodes_table = pd.read_parquet(data_dir / "nodes.parquet")
    if list(data.columns) != marks["event_columns"] or list(nodes_table.columns) != marks["node_columns"]:
        raise AssertionError("Cột của events/nodes khác marks.json.")
    report = dict(mode=mode, python=sys.version.split()[0], kahan_selfcheck=kahan_selfcheck(), results=[])
    by_episode = {int(mark["episode"]): mark for mark in marks["marks"]}
    plan = [(marks["crosscheck_episode"], [params["crosscheck_seed"]], True)]
    if mode == "run":
        plan += [(episode, params["seeds"], False) for episode in marks["run_episodes"]]
    for episode, seeds, save_weights in plan:
        report["results"] += run_episode(data, nodes_table, by_episode[episode], seeds, params, out_dir, save_weights)
        (out_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return report


# --- Điều phối trên Kaggle ---
def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def assert_offline():
    """Notebook phải tắt Internet: mọi kết nối ra ngoài phải lỗi; kết nối được thì dừng."""
    for host, port in (("8.8.8.8", 53), ("pypi.org", 443), ("github.com", 443)):
        try:
            connection = socket.create_connection((host, port), timeout=3)
        except OSError:
            continue
        connection.close()
        raise RuntimeError(f"Notebook đang có mạng (kết nối được {host}:{port}). Tắt Internet rồi chạy lại.")
    return True


def sh(command, **kwargs):
    print(f"$ {command}", flush=True)
    done = subprocess.run(command, shell=True, **kwargs)
    if done.returncode != 0:
        raise RuntimeError(f"Lệnh lỗi (mã {done.returncode}): {command}")


def tree_matches(folder, code_files):
    """Thư mục chứa đúng các tệp của archive: đủ, không thừa, đúng sha256 từng tệp."""
    present = {str(path.relative_to(folder)).replace("\\", "/") for path in Path(folder).rglob("*") if path.is_file()}
    return present == set(code_files) and all(sha256(Path(folder) / name) == digest for name, digest in code_files.items())


def extracted_code_dir(dataset, code_files):
    """Thư mục con của dataset do Kaggle tự giải nén archive mã, khớp tree_matches; None nếu không có."""
    return next((folder for folder in sorted(path for path in Path(dataset).iterdir() if path.is_dir()) if tree_matches(folder, code_files)), None)


def prepare_code(dataset, upload, code):
    """Mã ở tag vào code/: archive còn nguyên thì kiểm sha256 rồi giải nén và kiểm từng tệp; Kaggle đã tự giải nén thì kiểm từng tệp đã giải nén (đủ, không thừa, đúng sha256) rồi chép. Sai thì raise."""
    archive = Path(dataset) / upload["code_archive"]
    if code.exists():
        shutil.rmtree(code)
    if archive.is_file():
        entry = next(item for item in upload["files"] if item["name"] == upload["code_archive"])
        if sha256(archive) != entry["sha256"]:
            raise RuntimeError("Archive mã sai sha256.")
        code.mkdir(parents=True)
        with tarfile.open(archive) as handle:
            handle.extractall(code, filter="data")
        if not tree_matches(code, upload["code_files"]):
            raise RuntimeError("Archive mã giải nén khác code_files.")
        return "archive"
    folder = extracted_code_dir(dataset, upload["code_files"])
    if folder is None:
        raise RuntimeError("Không có archive mã và không có thư mục giải nén khớp code_files (đủ tệp, đúng sha256).")
    shutil.copytree(folder, code)
    return f"kaggle_extracted:{folder.name}"


def orchestrate(mode, dataset):
    if mode not in ("crosscheck", "run"):
        raise ValueError(f"MODE = {mode!r}; cần crosscheck hoặc run.")
    sh("nproc")
    sh("free -g")
    assert_offline()
    dataset = Path(dataset)
    upload = json.loads((dataset / "upload_manifest.json").read_text(encoding="utf-8"))
    for entry in upload["files"]:
        path = dataset / entry["name"]
        if entry["name"] == upload["code_archive"]:
            continue  # kiểm trong prepare_code (Kaggle có thể tự giải nén archive)
        if not path.is_file() or sha256(path) != entry["sha256"]:
            raise RuntimeError(f"Tệp {entry['name']} thiếu hoặc sai sha256.")
    if sys.version_info[:2] != tuple(upload["python_minor"]):
        raise RuntimeError(f"Python {sys.version.split()[0]} khác minor của wheel {upload['python_minor']}.")
    code = WORK / "b1r5_code"
    code_source = prepare_code(dataset, upload, code)
    print(f"Mã: {code_source}, {len(upload['code_files'])} tệp đúng sha256.", flush=True)
    venv = WORK / "b1r5_venv"
    if venv.exists():
        shutil.rmtree(venv)
    # Python của Kaggle không có ensurepip (2026-12-10): venv không kèm pip, pip của hệ thống cài wheel offline vào site-packages của venv; venv không thấy gói hệ thống.
    sh(f"{sys.executable} -m venv --without-pip {venv}")
    python = venv / "bin" / "python"
    site = subprocess.run([str(python), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"], capture_output=True, text=True, check=True).stdout.strip()
    wheels = [str(dataset / entry["name"]) for entry in upload["files"] if entry["name"].endswith(".whl")]
    sh(f"{sys.executable} -m pip install --quiet --no-index --no-deps --no-compile --target {site} " + " ".join(wheels))
    leaked = subprocess.run([str(python), "-c", f"import sys; print([p for p in sys.path if ('site-packages' in p or 'dist-packages' in p) and not p.startswith({str(venv)!r})])"], capture_output=True, text=True, check=True).stdout.strip()
    if leaked != "[]":
        raise RuntimeError(f"venv còn thấy thư mục gói ngoài venv: {leaked}")
    versions = json.loads(subprocess.run([str(python), "-c", "import json, importlib.metadata as m; print(json.dumps({d.metadata['Name'].lower(): d.version for d in m.distributions()}))"], capture_output=True, text=True, check=True).stdout)
    for name, version in upload["packages"].items():
        if versions.get(name.lower()) != version:
            raise RuntimeError(f"Gói {name} trong venv là {versions.get(name.lower())}, cần {version}.")
    out = WORK / "b1r5_out"
    if out.exists():
        shutil.rmtree(out)
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH=str(code), PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")  # notebook Kaggle đặt MPLBACKEND inline (matplotlib_inline không có trong venv); worker không vẽ
    sh(f"{python} {code / 'scripts' / 'kaggle' / 'b1_r5_kaggle.py'} --worker --mode {mode} --data {dataset} --out {out}", env=env, cwd=code)
    import platform
    import psutil
    (out / "env.json").write_text(json.dumps(dict(mode=mode, python=sys.version.split()[0], platform=platform.platform(), nproc=os.cpu_count(), ram_total_mb=round(psutil.virtual_memory().total / 2**20), venv_packages={name: versions.get(name.lower()) for name in upload["packages"]}, upload_manifest_sha256=sha256(dataset / "upload_manifest.json"), code_source=code_source, code_files_verified=len(upload["code_files"]), offline=True, finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), indent=1) + "\n", encoding="utf-8")
    archive = WORK / f"b1r5_out_{mode}"
    shutil.make_archive(str(archive), "zip", out)
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    print(json.dumps(dict(mode=mode, kahan_selfcheck=metrics["kahan_selfcheck"], units_done=[(r["episode"], r["seed"]) for r in metrics["results"]], archive=f"{archive}.zip"), ensure_ascii=False, indent=1), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--mode", default=os.environ.get("MODE", "crosscheck"))
    parser.add_argument("--data", default=os.environ.get("B1R5_DATASET", "/kaggle/input/b1r5-hashed"))
    parser.add_argument("--out", default=str(WORK / "b1r5_out"))
    args = parser.parse_args(argv)
    if args.worker:
        worker(args.data, args.out, args.mode)
    else:
        orchestrate(args.mode, args.data)


if __name__ == "__main__":
    main(sys.argv[1:] if not hasattr(sys, "ps1") and "ipykernel" not in sys.modules else [])
