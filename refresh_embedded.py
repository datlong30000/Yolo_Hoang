"""Thay base64 đã nhúng trong report.md bằng base64 MỚI từ PNG hiện tại,
map theo alt text 'Hình N'. Dùng khi regenerate hình."""
import base64, re, sys
from pathlib import Path

MD = Path("/mnt/c/Users/PC/PROJECTS/Yolo/Hoang/handover/report.md")
E = MD.parent / "evidence"
MAP = {
    "Hình 1": E / "01_before_preprocessing/proof_leakage_same_source_train_test.png",
    "Hình 2": E / "01_before_preprocessing/proof_augmentation_x8_family.png",
    "Hình 3": E / "03_metrics/training_curves.png",
    "Hình 4": E / "03_metrics/per_class_accuracy.png",
    "Hình 5": E / "03_metrics/test_confusion_matrix.png",
    "Hình 6": E / "04_realworld_test/realworld_test_result.png",
}
txt = MD.read_text(encoding="utf-8")
pat = re.compile(r'!\[([^\]]*)\]\(data:image/[^)]+\)')
n = 0


def repl(m):
    global n
    alt = m.group(1)
    for kbey, path in MAP.items():
        if kbey in alt:
            b64 = base64.b64encode(path.read_bytes()).decode()
            n += 1
            print(f"  refresh {kbey} <- {path.name} ({path.stat().st_size//1024} KB)")
            return f"![{alt}](data:image/png;base64,{b64})"
    print(f"  !! không map được alt: {alt[:40]}")
    return m.group(0)


MD.write_text(pat.sub(repl, txt), encoding="utf-8")
print(f"DONE: refreshed {n} ảnh -> {MD} ({MD.stat().st_size//1024} KB)")
