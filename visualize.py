"""可视化工具：在图像上绘制检测框与标签。"""

from PIL import ImageDraw, ImageFont


def _load_font(size):
    """尽量加载一个可用字体，失败则回退到 PIL 默认字体。"""
    for font_name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(font_name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def draw_detections(image, detections, box_color=(220, 38, 38), text_color=(255, 255, 255)):
    """在图像副本上绘制检测框和标签（不修改原图）。

    参数:
        image: PIL.Image，原始图像
        detections: list[dict]，每个元素形如
            {"label": str, "score": float, "box": [x1, y1, x2, y2]}
        box_color: 边框颜色 (R, G, B)
        text_color: 标签文字颜色 (R, G, B)

    返回:
        PIL.Image，绘制了检测结果的新图像
    """
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    font = _load_font(max(14, img.width // 50))

    for det in detections:
        x1, y1, x2, y2 = (float(v) for v in det["box"])
        label = str(det.get("label", "lesion"))
        score = float(det.get("score", 0.0))
        caption = f"{label} {score:.2f}"

        # 画检测框
        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=3)

        # 计算文字尺寸，加一个背景条让标签更清晰
        text_box = draw.textbbox((0, 0), caption, font=font)
        text_w = text_box[2] - text_box[0]
        text_h = text_box[3] - text_box[1]
        bg_top = max(0, y1 - text_h - 4)
        draw.rectangle(
            [x1, bg_top, x1 + text_w + 6, bg_top + text_h + 4],
            fill=box_color,
        )
        draw.text((x1 + 3, bg_top + 2), caption, fill=text_color, font=font)

    return img
