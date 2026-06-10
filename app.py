"""乳腺病变检测与识别系统 —— Gradio 界面。

运行：python app.py，随后浏览器打开终端显示的本地地址（默认 http://127.0.0.1:7860）。
"""

import gradio as gr

from detectors import get_detector
from visualize import draw_detections

# 只展示已在 BUSI 上训练并接入的真实模型（未训练的占位模型不展示）
MODEL_NAMES = ["YOLOv5", "Faster-RCNN", "SSD"]
NMS_CHOICES = ["soft-NMS", "标准 NMS"]


def detect(image, model_name, nms_choice):
    """界面回调：对上传图像用所选模型 + 所选 NMS 方式做检测。"""
    if image is None:
        return None, []
    method = "hard" if nms_choice == "标准 NMS" else "soft"
    detector = get_detector(model_name)
    detections = detector.predict(image, nms=method)
    annotated = draw_detections(image, detections)
    rows = [
        [
            d["label"],
            d["score"],
            f'{d["box"][0]}, {d["box"][1]}, {d["box"][2]}, {d["box"][3]}',
        ]
        for d in detections
    ]
    return annotated, rows


with gr.Blocks(title="乳腺病变检测与识别系统") as demo:
    gr.Markdown("# 乳腺病变检测与识别系统")
    gr.Markdown(
        "上传乳腺影像并选择检测模型，系统会标注出潜在病变区域。\n\n"
        "> ⚠️ **本系统仅用于科研与学习演示，不能替代专业医学诊断。** "
        "YOLOv5、Faster-RCNN、SSD 均为在 BUSI 数据集上训练的真实检测模型，"
        "可切换标准 NMS / soft-NMS 对比改进效果。"
    )

    with gr.Row():
        with gr.Column():
            model_dropdown = gr.Dropdown(
                choices=MODEL_NAMES, value="YOLOv5", label="检测模型"
            )
            nms_radio = gr.Radio(
                choices=NMS_CHOICES, value="soft-NMS",
                label="NMS 方式（对所有模型生效）",
            )
            input_image = gr.Image(type="pil", label="上传乳腺图像")
            detect_button = gr.Button("开始检测", variant="primary")
        with gr.Column():
            output_image = gr.Image(label="检测结果")
            output_table = gr.Dataframe(
                headers=["类别", "置信度", "边界框 [x1, y1, x2, y2]"],
                label="检测详情",
                interactive=False,
            )

    detect_button.click(
        fn=detect,
        inputs=[input_image, model_dropdown, nms_radio],
        outputs=[output_image, output_table],
    )


if __name__ == "__main__":
    demo.launch(inbrowser=True)
