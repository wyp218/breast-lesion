r"""把 BUSI 数据集（分割 mask）转换成 YOLOv5 检测格式（框标注）。

输入（BUSI 原始结构）：
    Dataset_BUSI_with_GT/
    ├── benign/      benign (1).png, benign (1)_mask.png, ...
    ├── malignant/   malignant (1).png, malignant (1)_mask.png, ...
    └── normal/      normal (1).png, normal (1)_mask.png, ...
  说明：同名 _mask.png 是病灶分割掩码（白色=病灶）；多病灶时会有
       _mask_1.png、_mask_2.png 等多个掩码文件；normal 的掩码是全黑（无病灶）。

输出（YOLOv5 格式）：
    busi_yolo/
    ├── images/{train,val}/   原图（重命名为无空格的安全文件名）
    ├── labels/{train,val}/   每张图一个 .txt：每行 "类别 cx cy w h"（均归一化到 0~1）
    └── data.yaml             YOLOv5 训练配置

类别：0=benign（良性），1=malignant（恶性）；normal 图不产生框，作为背景负样本。

用法（在已激活 pytorch 环境的 PowerShell 里）：
    python prepare_busi.py --src "完整路径\Dataset_BUSI_with_GT" --dst "完整路径\busi_yolo"
"""

import argparse
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

CLASS_MAP = {"benign": 0, "malignant": 1}  # normal 不在此（无框）
CLASS_NAMES = ["benign", "malignant"]
MIN_AREA = 30  # 白色像素少于此值的掩码视为噪声，忽略


def safe_name(stem):
    """把 'benign (1)' 这种带空格/括号的名字转成 'benign_1'。"""
    chars = []
    for ch in stem:
        if ch.isalnum():
            chars.append(ch)
        elif ch in (" ", "(", ")", "-"):
            chars.append("_")
    name = "".join(chars)
    while "__" in name:
        name = name.replace("__", "_")
    return name.strip("_")


def mask_to_box(mask_path):
    """读一张掩码，返回所有白色像素的外接框 [x1, y1, x2, y2]；全黑/过小返回 None。

    每个 _mask 文件取一个整体外接框（符合 BUSI「多病灶分多文件」的约定）。
    """
    arr = np.array(Image.open(mask_path).convert("L"))
    ys, xs = np.where(arr > 127)
    if xs.size < MIN_AREA:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def to_yolo_line(cls_id, box, w, h):
    """[x1,y1,x2,y2] 像素框 -> YOLO 行 '类别 cx cy w h'（归一化）。"""
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0 / w
    cy = (y1 + y2) / 2.0 / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def collect_samples(src):
    """遍历三个类别文件夹，返回 [(image_path, class_name, [mask_path, ...]), ...]。"""
    samples = []
    for class_name in ("benign", "malignant", "normal"):
        folder = src / class_name
        if not folder.is_dir():
            print(f"  [警告] 没找到文件夹：{folder}")
            continue
        images = sorted(p for p in folder.glob("*.png") if "_mask" not in p.stem)
        for img in images:
            masks = sorted(folder.glob(f"{img.stem}_mask*.png"))
            samples.append((img, class_name, masks))
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="./Dataset_BUSI_with_GT", help="BUSI 根目录")
    ap.add_argument("--dst", default="./busi_yolo", help="输出目录")
    ap.add_argument("--val-ratio", type=float, default=0.2, help="验证集比例")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    if not src.is_dir():
        raise SystemExit(f"找不到输入目录：{src}（请确认 --src 指向 Dataset_BUSI_with_GT）")

    samples = collect_samples(src)
    if not samples:
        raise SystemExit("没有读到任何图像，请检查 --src 路径。")

    rng = random.Random(args.seed)
    rng.shuffle(samples)
    n_val = int(len(samples) * args.val_ratio)
    splits = {"val": samples[:n_val], "train": samples[n_val:]}

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (dst / sub).mkdir(parents=True, exist_ok=True)

    stats = {"train": 0, "val": 0, "boxes": 0, "normal": 0, "no_mask": 0, "skipped": 0}

    for phase, items in splits.items():
        for img_path, class_name, mask_paths in items:
            with Image.open(img_path) as im:
                w, h = im.size
            base = safe_name(img_path.stem)
            shutil.copyfile(img_path, dst / "images" / phase / f"{base}.png")

            lines = []
            if class_name == "normal":
                stats["normal"] += 1  # 留空 .txt，作为背景负样本
            else:
                cls_id = CLASS_MAP[class_name]
                if not mask_paths:
                    stats["no_mask"] += 1
                for mp in mask_paths:
                    box = mask_to_box(mp)
                    if box is None:
                        stats["skipped"] += 1
                        continue
                    lines.append(to_yolo_line(cls_id, box, w, h))
                stats["boxes"] += len(lines)

            (dst / "labels" / phase / f"{base}.txt").write_text(
                "\n".join(lines), encoding="utf-8"
            )
            stats[phase] += 1

    yaml_text = (
        f"path: {dst.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {CLASS_NAMES}\n"
    )
    (dst / "data.yaml").write_text(yaml_text, encoding="utf-8")

    print("=== 转换完成 ===")
    print(f"  训练图片: {stats['train']}   验证图片: {stats['val']}")
    print(f"  生成检测框: {stats['boxes']}   (normal 背景图: {stats['normal']})")
    if stats["no_mask"]:
        print(f"  [提醒] {stats['no_mask']} 张良/恶性图没找到掩码")
    if stats["skipped"]:
        print(f"  [提醒] {stats['skipped']} 个掩码因全黑/过小被跳过")
    print(f"  输出目录: {dst.resolve()}")
    print(f"  配置文件: {(dst / 'data.yaml').resolve()}")


if __name__ == "__main__":
    main()
