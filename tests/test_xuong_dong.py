"""Mã băm không phụ thuộc kiểu xuống dòng: bản LF và bản CRLF của cùng tệp cho đúng giá trị đã ghi."""
import json
import os
from pathlib import Path

import pytest

from scripts import run_g_v4, run_g_v4b, run_p6_vc, run_w1_real

ROOT = run_p6_vc.ROOT
EOLS = [b"\n", b"\r\n"]
HASHES = [(None, "62f921d52d24"), ("configs/t9c_b1", "6a3982536800")]
G_V4 = [(run_g_v4, "g_v4_config", "G_v4", "9459244c0b8d"), (run_g_v4b, "g_v4b_config", "G_v4b", "aedfc8c4a7e6")]


def with_eol(source, target, eol):
    raw = Path(source).read_bytes().replace(b"\r\n", b"\n")
    target.write_bytes(raw.replace(b"\n", eol))
    return target


@pytest.mark.parametrize("config_dir, expected", HASHES)
@pytest.mark.parametrize("eol", EOLS)
def test_config_hash(config_dir, expected, eol, tmp_path):
    paths, t7, p6, vc = run_p6_vc.load_all(config_dir)
    p2 = with_eol(ROOT / paths["t9_output_dir"] / run_p6_vc.P2_FILE, tmp_path / "p2.csv", eol)
    assert run_p6_vc.config_hash(t7, p6, vc, p2).startswith(expected)


@pytest.mark.parametrize("linesep", ["\n", "\r\n"])
@pytest.mark.parametrize("eol", EOLS)
def test_ds2_digest(linesep, eol, tmp_path, monkeypatch):
    monkeypatch.setattr(os, "linesep", linesep)
    run = json.loads((ROOT / "reports/W1/run.json").read_text(encoding="utf-8"))
    found = run_w1_real.ds2_digest(with_eol(ROOT / "reports/W1/w1_null_g.csv", tmp_path / "null.csv", eol))
    assert found == run["parts"]["w1_real"]["ds2_null_sha256"] and found.startswith("ab5934afff92")


@pytest.mark.parametrize("module, key, folder, expected", G_V4)
@pytest.mark.parametrize("eol", EOLS)
def test_config_sha(module, key, folder, expected, eol, tmp_path, monkeypatch):
    config = with_eol(ROOT / module.PATHS[key], tmp_path / "config.json", eol)
    monkeypatch.setitem(module.PATHS, key, str(config))
    run = json.loads((ROOT / "reports" / folder / "run.json").read_text(encoding="utf-8"))
    assert module.config_sha() == run["config_sha256"] and run["config_sha256"].startswith(expected)
