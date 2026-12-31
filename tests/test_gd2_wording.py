"""Câu đọc của giai đoạn 2 không được kết luận quá phạm vi thí nghiệm."""
import json
from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
BANNED = ("không phải hệ quả của thu thập", "là do khối lượng")


def load(name):
    return json.loads((CONFIGS / name).read_text(encoding="utf-8"))


def test_readings_leave_the_origin_of_volume_open():
    for name in ("sim_vol.json", "w1_vm.json"):
        for row in load(name)["readings"]["rows"]:
            for phrase in BANNED:
                assert phrase not in row["read"], (name, row["id"])


def test_gate_c_failure_fixes_what_the_paper_reports():
    text = load("w1_vm.json")["gates"]["C"]["on_fail"]
    assert "G vượt null" in text and "không nêu số của dữ liệu thật" in text
