"""Web UI (Gradio) — nhận diện loại quả + độ chín từ ảnh.

Upload ảnh -> hiển thị ảnh có bounding box + bảng: Loại quả | Tình trạng |
Độ tin (%). "%" là CONFIDENCE của model cho trạng thái đó (đúng bản chất
object detection), không phải thang chín sinh học liên tục.

Chạy:
    python detection/app/app.py
    python detection/app/app.py --model <path> --device cpu
Mở trình duyệt tại http://127.0.0.1:7860
"""
import argparse
from pathlib import Path

import gradio as gr
from PIL import Image
from ultralytics import YOLO

# --- map tên lớp EN (dataset) -> tiếng Việt ---
FRUIT_VI = {
    "Apple": "Táo", "Banana": "Chuối", "Grape": "Nho", "Mango": "Xoài",
    "Melon": "Dưa", "Orange": "Cam", "Peach": "Đào", "Pear": "Lê",
}
STATE_VI = {
    "Unripe": "Chưa chín", "Ripe": "Chín",
    "Overripe": "Chín quá", "Rotten": "Hỏng",
}
STATE_EMOJI = {"Unripe": "🟢", "Ripe": "🟡", "Overripe": "🟠", "Rotten": "🔴"}


def split_label(name: str):
    """'Apple Overripe' -> ('Táo', 'Chín quá', 'Overripe')."""
    parts = name.split()
    fruit = parts[0] if parts else name
    state = parts[1] if len(parts) > 1 else ""
    return FRUIT_VI.get(fruit, fruit), STATE_VI.get(state, state), state


def build_app(model_path: str, device):
    model = YOLO(model_path)
    names = model.names

    def predict(img, conf):
        if img is None:
            return None, "Hãy tải lên một ảnh."
        r = model.predict(img, conf=conf, device=device, imgsz=640, verbose=False)[0]
        plotted = r.plot()                      # BGR ndarray có box
        plotted = Image.fromarray(plotted[:, :, ::-1])   # -> RGB

        rows = []
        for b in r.boxes:
            cid = int(b.cls[0])
            cf = float(b.conf[0]) * 100
            fruit_vi, state_vi, state_en = split_label(names[cid])
            emoji = STATE_EMOJI.get(state_en, "")
            rows.append([fruit_vi, f"{emoji} {state_vi}", f"{cf:.1f}%"])
        rows.sort(key=lambda x: -float(x[2][:-1]))

        if not rows:
            md = "**Không phát hiện quả nào** (thử giảm ngưỡng conf)."
        else:
            md = f"**Phát hiện {len(rows)} vật:**\n\n"
            md += "| Loại quả | Tình trạng | Độ tin |\n|---|---|---|\n"
            md += "\n".join(f"| {f} | {s} | {c} |" for f, s, c in rows)
            md += ("\n\n*Ghi chú: \"Độ tin\" là mức chắc chắn của model cho "
                   "trạng thái đó, không phải % chín sinh học.*")
        return plotted, md

    with gr.Blocks(title="Nhận diện độ chín trái cây") as demo:
        gr.Markdown("# 🍎 Nhận diện loại quả & độ chín\n"
                    "Tải ảnh lên → model khoanh vùng từng quả và cho biết "
                    "**loại quả**, **tình trạng** (Chưa chín / Chín / Chín quá "
                    "/ Hỏng) kèm **độ tin (%)**.")
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Ảnh đầu vào")
                conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05,
                                 label="Ngưỡng độ tin (conf)")
                btn = gr.Button("Nhận diện", variant="primary")
            with gr.Column():
                out_img = gr.Image(label="Kết quả (có khung)")
                out_md = gr.Markdown()
        btn.click(predict, [inp, conf], [out_img, out_md])
        inp.upload(predict, [inp, conf], [out_img, out_md])
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="detection/runs/fruit_det/weights/best.pt")
    ap.add_argument("--device", default=None, help="cpu / 0 / None(auto)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    mp = Path(a.model).resolve()
    if not mp.exists():
        raise SystemExit(f"Không thấy model: {mp}\n"
                         "Train xong hoặc trỏ --model tới best.pt.")
    print(f"[app] model={mp} device={a.device or 'auto'}", flush=True)
    demo = build_app(str(mp), a.device)
    demo.launch(server_name="127.0.0.1", server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
