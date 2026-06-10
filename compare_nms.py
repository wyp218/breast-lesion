"""对比标准 NMS 与 soft-NMS（本项目改进点的实验脚本）。

做的事：
  1. 加载训练好的 YOLOv5（best.pt），在验证集上推理，但把内置 NMS 放开
     （iou≈1）以拿到「抑制前的候选框」；
  2. 对同一批候选框分别施加标准 NMS 和 soft-NMS（来自 soft_nms.py）；
  3. 产出：
     - 左右对比图（左：标准 NMS，右：soft-NMS）保存到 nms_compare/，优先挑选
       两种方法结果不同的图，最能体现「区别」；
     - 在整个验证集上算 mAP@0.5 与召回的对比，打印并写入 nms_compare/metrics.txt，
       体现「改进」。

用法（在已激活、装了 ultralytics 的本地环境里，项目目录下运行）：
    python compare_nms.py
默认从同级目录的 busi_yolo 读验证集；路径不同可用 --busi 指定。
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from soft_nms import apply as apply_nms, _iou
from visualize import draw_detections


# ----------------------------- 标注与指标 -----------------------------

def load_gt(label_path, w, h):
    """读 YOLO 格式标注（cls cx cy bw bh，归一化）-> (boxes[M,4] 像素, classes[M])。"""
    boxes, classes = [], []
    if Path(label_path).exists():
        for line in Path(label_path).read_text().strip().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            c, cx, cy, bw, bh = parts
            cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            boxes.append([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
            classes.append(int(c))
    if not boxes:
        return np.empty((0, 4)), np.empty((0,), dtype=int)
    return np.array(boxes, dtype=float), np.array(classes, dtype=int)


def voc_ap(recall, precision):
    """VOC「全点」式 AP：PR 曲线下面积。"""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate(preds_per_img, gts_per_img, num_classes, iou_thr=0.5):
    """计算每类 AP@iou_thr、召回，以及 mAP。

    preds_per_img: 每张图一个 dict(boxes[N,4], scores[N], classes[N])
    gts_per_img  : 每张图一个 dict(boxes[M,4], classes[M])
    返回 dict: {'ap': {c: ap}, 'recall': {c: r}, 'mAP': float, 'mRecall': float,
                'tp': int, 'n_gt': int}
    """
    ap, recall = {}, {}
    total_tp = total_gt = 0
    for c in range(num_classes):
        gt_boxes = [g["boxes"][g["classes"] == c] for g in gts_per_img]
        n_gt = sum(len(gb) for gb in gt_boxes)
        matched = [np.zeros(len(gb), dtype=bool) for gb in gt_boxes]

        entries = []  # (score, img_idx, box)
        for gi, p in enumerate(preds_per_img):
            m = p["classes"] == c
            for box, sc in zip(p["boxes"][m], p["scores"][m]):
                entries.append((float(sc), gi, box))
        entries.sort(key=lambda e: -e[0])

        tp = np.zeros(len(entries))
        fp = np.zeros(len(entries))
        for k, (sc, gi, box) in enumerate(entries):
            gb = gt_boxes[gi]
            if len(gb) == 0:
                fp[k] = 1
                continue
            ious = _iou(box, gb)
            j = int(np.argmax(ious))
            if ious[j] >= iou_thr and not matched[gi][j]:
                tp[k] = 1
                matched[gi][j] = True
            else:
                fp[k] = 1

        if n_gt == 0:
            ap[c] = float("nan")
            recall[c] = float("nan")
            continue
        tp_c, fp_c = np.cumsum(tp), np.cumsum(fp)
        rec = tp_c / n_gt
        prec = tp_c / np.maximum(tp_c + fp_c, 1e-9)
        ap[c] = voc_ap(rec, prec)
        recall[c] = float(tp_c[-1] / n_gt) if len(entries) else 0.0
        total_tp += int(tp.sum())
        total_gt += n_gt

    valid_ap = [v for v in ap.values() if not np.isnan(v)]
    valid_rec = [v for v in recall.values() if not np.isnan(v)]
    return {
        "ap": ap,
        "recall": recall,
        "mAP": float(np.mean(valid_ap)) if valid_ap else float("nan"),
        "mRecall": float(np.mean(valid_rec)) if valid_rec else float("nan"),
        "tp": total_tp,
        "n_gt": total_gt,
    }


# ----------------------------- 推理与可视化 -----------------------------

def extract_candidates(model, image, conf, iou):
    """跑 YOLO 拿「抑制前」候选框（NMS 放开）-> boxes[N,4], scores[N], classes[N]。"""
    r = model(image, conf=conf, iou=iou, verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=int)
    return (
        r.boxes.xyxy.cpu().numpy(),
        r.boxes.conf.cpu().numpy(),
        r.boxes.cls.cpu().numpy().astype(int),
    )


def to_dets(boxes, scores, classes, names, min_score=0.0):
    """组装成 draw_detections 用的字典列表（可按分数过滤，用于显示）。"""
    dets = []
    for box, sc, c in zip(boxes, scores, classes):
        if sc < min_score:
            continue
        dets.append({
            "label": str(names.get(int(c), int(c))),
            "score": round(float(sc), 2),
            "box": [round(float(v)) for v in box],
        })
    return dets


def _titled(image, dets, title):
    img = draw_detections(image, dets)
    bar = 30
    canvas = Image.new("RGB", (img.width, img.height + bar), (30, 30, 30))
    canvas.paste(img, (0, bar))
    ImageDraw.Draw(canvas).text((8, 8), title, fill=(255, 255, 255))
    return canvas


def side_by_side(image, dets_hard, dets_soft):
    left = _titled(image, dets_hard, f"Hard NMS  ({len(dets_hard)} boxes)")
    right = _titled(image, dets_soft, f"Soft-NMS  ({len(dets_soft)} boxes)")
    h = max(left.height, right.height)
    combo = Image.new("RGB", (left.width + right.width + 12, h), (0, 0, 0))
    combo.paste(left, (0, 0))
    combo.paste(right, (left.width + 12, 0))
    return combo


# ----------------------------------- 主流程 -----------------------------------

def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(here / "best.pt"))
    ap.add_argument("--busi", default=str(here.parent / "busi_yolo"),
                    help="busi_yolo 根目录（含 images/val 与 labels/val）")
    ap.add_argument("--out", default=str(here / "nms_compare"))
    ap.add_argument("--cand-conf", type=float, default=0.1, help="候选框置信度下限")
    ap.add_argument("--cand-iou", type=float, default=0.99, help="放开内置NMS的IoU阈值")
    ap.add_argument("--iou", type=float, default=0.5, help="对比用NMS的IoU阈值")
    ap.add_argument("--sigma", type=float, default=0.5, help="soft-NMS 高斯衰减sigma")
    ap.add_argument("--disp-conf", type=float, default=0.2, help="对比图显示分数下限")
    ap.add_argument("--num-viz", type=int, default=12, help="保存多少张对比图")
    args = ap.parse_args()

    busi = Path(args.busi)
    val_images = busi / "images" / "val"
    val_labels = busi / "labels" / "val"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not val_images.is_dir():
        raise SystemExit(f"找不到验证图目录：{val_images}（用 --busi 指定 busi_yolo 路径）")

    from ultralytics import YOLO  # 延迟导入
    model = YOLO(args.weights)
    names = model.names
    num_classes = len(names)

    img_paths = sorted(val_images.glob("*.png"))
    print(f"验证集图片: {len(img_paths)} 张，类别: {names}")

    preds_hard, preds_soft, gts = [], [], []
    viz = []  # (differ, img_path, image, dets_hard_disp, dets_soft_disp)

    for ip in img_paths:
        image = Image.open(ip).convert("RGB")
        w, h = image.size
        boxes, scores, classes = extract_candidates(model, image, args.cand_conf, args.cand_iou)

        kh, sh = apply_nms(boxes, scores, classes, method="hard", iou_threshold=args.iou)
        ks, ss = apply_nms(boxes, scores, classes, method="soft",
                           iou_threshold=args.iou, sigma=args.sigma)

        bh, ch = (boxes[kh], classes[kh]) if kh else (np.empty((0, 4)), np.empty((0,), int))
        bs, cs = (boxes[ks], classes[ks]) if ks else (np.empty((0, 4)), np.empty((0,), int))
        preds_hard.append({"boxes": bh, "scores": np.array(sh, dtype=float), "classes": ch})
        preds_soft.append({"boxes": bs, "scores": np.array(ss, dtype=float), "classes": cs})

        gb, gc = load_gt(val_labels / f"{ip.stem}.txt", w, h)
        gts.append({"boxes": gb, "classes": gc})

        dh = to_dets(bh, sh, ch, names, args.disp_conf)
        ds = to_dets(bs, ss, cs, names, args.disp_conf)
        viz.append((len(dh) != len(ds), ip, image, dh, ds))

    # 优先保存「两法结果不同」的对比图
    viz.sort(key=lambda v: not v[0])
    saved = 0
    for differ, ip, image, dh, ds in viz:
        if saved >= args.num_viz:
            break
        side_by_side(image, dh, ds).save(out / f"cmp_{ip.stem}.png")
        saved += 1
    print(f"已保存 {saved} 张左右对比图到: {out}")

    # 指标对比
    res_hard = evaluate(preds_hard, gts, num_classes, iou_thr=args.iou)
    res_soft = evaluate(preds_soft, gts, num_classes, iou_thr=args.iou)

    lines = []
    lines.append(f"==== NMS vs soft-NMS 对比（验证集 {len(img_paths)} 张，IoU={args.iou}）====")
    lines.append(f"{'指标':<16}{'标准NMS':>12}{'soft-NMS':>12}{'变化':>12}")

    def row(name, a, b):
        d = b - a
        return f"{name:<16}{a:>12.4f}{b:>12.4f}{d:>+12.4f}"

    lines.append(row("mAP@0.5", res_hard["mAP"], res_soft["mAP"]))
    lines.append(row("mRecall", res_hard["mRecall"], res_soft["mRecall"]))
    for c in range(num_classes):
        nm = names.get(c, c)
        a, b = res_hard["ap"].get(c, float("nan")), res_soft["ap"].get(c, float("nan"))
        if not (np.isnan(a) and np.isnan(b)):
            lines.append(row(f"AP[{nm}]", a, b))
    lines.append(f"{'召回的GT数':<16}{res_hard['tp']:>10}/{res_hard['n_gt']:<1}"
                 f"{res_soft['tp']:>10}/{res_soft['n_gt']:<1}")

    report = "\n".join(lines)
    print("\n" + report)
    (out / "metrics.txt").write_text(report, encoding="utf-8")
    print(f"\n指标已写入: {out / 'metrics.txt'}")


if __name__ == "__main__":
    main()
