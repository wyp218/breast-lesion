"""检测器接口与实现。

- BaseDetector  : 统一接口，predict(image, nms=...) 返回检测列表
- MockDetector  : 占位检测器（未接真模型的几个用它，忽略 nms 参数）
- Yolov5Detector: 加载训练好的 YOLOv5（best.pt），支持标准 NMS / soft-NMS 切换
- FasterRCNNDetector / SSDDetector: 加载 torchvision 训好的权重，同样支持切换

predict 统一返回 [{"label": str, "score": float, "box": [x1,y1,x2,y2]}, ...]。
nms 取 "soft"（默认）或 "hard"，Mock 之外的检测器实际使用。
"""

import zlib
import random
from pathlib import Path
from abc import ABC, abstractmethod

import numpy as np

from soft_nms import apply as apply_nms


class BaseDetector(ABC):
    """所有检测模型的统一接口。"""

    name = "base"

    @abstractmethod
    def predict(self, image, nms="soft"):
        raise NotImplementedError


class MockDetector(BaseDetector):
    """占位检测器：随机但可复现的框，仅用于未接真模型时打通界面（忽略 nms）。"""

    def __init__(self, name):
        self.name = name

    def predict(self, image, nms="soft"):
        w, h = image.size
        seed = zlib.crc32(f"{self.name}-{w}-{h}".encode("utf-8"))
        rng = random.Random(seed)
        detections = []
        for _ in range(rng.randint(1, 3)):
            box_w = rng.randint(max(1, int(w * 0.10)), max(2, int(w * 0.30)))
            box_h = rng.randint(max(1, int(h * 0.10)), max(2, int(h * 0.30)))
            x1 = rng.randint(0, max(1, w - box_w))
            y1 = rng.randint(0, max(1, h - box_h))
            detections.append({
                "label": "lesion?",
                "score": round(rng.uniform(0.55, 0.95), 2),
                "box": [x1, y1, x1 + box_w, y1 + box_h],
            })
        return detections


class Yolov5Detector(BaseDetector):
    """YOLOv5 真实检测，支持标准 NMS / soft-NMS 切换。

    流程：先放开内置 NMS 拿候选框，再用 soft_nms.apply 施加所选方法。
    """

    name = "YOLOv5"

    def __init__(self, weights="best.pt", cand_conf=0.1, cand_iou=0.99,
                 nms_iou=0.5, sigma=0.5, disp_conf=0.2):
        self.weights = Path(__file__).parent / weights
        self.cand_conf = cand_conf
        self.cand_iou = cand_iou
        self.nms_iou = nms_iou
        self.sigma = sigma
        self.disp_conf = disp_conf
        self._model = None

    def _load(self):
        if self._model is None:
            from ultralytics import YOLO
            if not self.weights.exists():
                raise FileNotFoundError(
                    f"找不到权重文件：{self.weights}，请确认 best.pt 在项目目录下。"
                )
            self._model = YOLO(str(self.weights))
        return self._model

    def predict(self, image, nms="soft"):
        model = self._load()
        r = model(image, conf=self.cand_conf, iou=self.cand_iou, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        boxes = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy().astype(int)
        names = r.names

        method = "hard" if nms == "hard" else "soft"
        keep, kept_scores = apply_nms(
            boxes, scores, classes, method=method,
            iou_threshold=self.nms_iou, sigma=self.sigma,
            score_threshold=self.disp_conf,
        )

        dets = []
        for idx, sc in zip(keep, kept_scores):
            if sc < self.disp_conf:
                continue
            x1, y1, x2, y2 = boxes[idx].tolist()
            dets.append({
                "label": str(names.get(int(classes[idx]), int(classes[idx]))),
                "score": round(float(sc), 2),
                "box": [round(x1), round(y1), round(x2), round(y2)],
            })
        return dets


# torchvision 训练时的类别映射：0=背景，1=benign，2=malignant（与 train_torchvision.py 一致）
_TV_NUM_CLASSES = 3
_TV_LABELS = {1: "benign", 2: "malignant"}


class _TorchvisionDetector(BaseDetector):
    """Faster-RCNN / SSD 的公共逻辑。

    与 YOLOv5 一致：把模型内置的 NMS 放到很松（几乎不抑制）拿到候选框，
    再交给 soft_nms.apply 按所选方法（hard / soft）后处理。
    懒加载：import detectors 时不需要装 torch/torchvision，选到该模型才加载。
    """

    weights_file = None   # 子类指定，如 "fasterrcnn.pth"
    model_kind = None     # "fasterrcnn" 或 "ssd"

    def __init__(self, weights=None, cand_conf=0.1, cand_iou=0.99,
                 nms_iou=0.5, sigma=0.5, disp_conf=0.2):
        self.weights = Path(__file__).parent / (weights or self.weights_file)
        self.cand_conf = cand_conf
        self.cand_iou = cand_iou
        self.nms_iou = nms_iou
        self.sigma = sigma
        self.disp_conf = disp_conf
        self._model = None
        self._to_tensor = None

    def _build(self):
        """构建与训练时完全一致的模型结构（不联网下载预训练权重）。"""
        raise NotImplementedError

    def _relax_internal_nms(self, model):
        """把内置 NMS / 置信度阈值放松，多留些（含重叠的）候选框。"""
        raise NotImplementedError

    def _load(self):
        if self._model is None:
            import torch
            from torchvision import transforms
            if not self.weights.exists():
                raise FileNotFoundError(
                    f"找不到权重文件：{self.weights}，请确认它在项目目录下。"
                )
            model = self._build()
            state = torch.load(self.weights, map_location="cpu")
            model.load_state_dict(state)   # 结构需与训练时完全一致，否则报错
            model.eval()
            self._relax_internal_nms(model)
            self._model = model
            self._to_tensor = transforms.ToTensor()
        return self._model

    def predict(self, image, nms="soft"):
        import torch
        model = self._load()
        img_t = self._to_tensor(image.convert("RGB"))  # 与训练同样的预处理（[0,1]，不归一化）
        with torch.no_grad():
            out = model([img_t])[0]

        boxes = out["boxes"].cpu().numpy()
        scores = out["scores"].cpu().numpy()
        labels = out["labels"].cpu().numpy().astype(int)
        if len(boxes) == 0:
            return []

        method = "hard" if nms == "hard" else "soft"
        keep, kept_scores = apply_nms(
            boxes, scores, labels, method=method,
            iou_threshold=self.nms_iou, sigma=self.sigma,
            score_threshold=self.disp_conf,
        )

        dets = []
        for idx, sc in zip(keep, kept_scores):
            if sc < self.disp_conf:
                continue
            x1, y1, x2, y2 = boxes[idx].tolist()
            dets.append({
                "label": _TV_LABELS.get(int(labels[idx]), str(int(labels[idx]))),
                "score": round(float(sc), 2),
                "box": [round(x1), round(y1), round(x2), round(y2)],
            })
        return dets


class FasterRCNNDetector(_TorchvisionDetector):
    """Faster-RCNN (torchvision)，加载 fasterrcnn.pth。"""

    name = "Faster-RCNN"
    weights_file = "fasterrcnn.pth"
    model_kind = "fasterrcnn"

    def _build(self):
        from torchvision.models.detection import fasterrcnn_resnet50_fpn
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, _TV_NUM_CLASSES)
        return model

    def _relax_internal_nms(self, model):
        model.roi_heads.score_thresh = self.cand_conf
        model.roi_heads.nms_thresh = self.cand_iou
        model.roi_heads.detections_per_img = 300


class SSDDetector(_TorchvisionDetector):
    """SSD300-VGG16 (torchvision)，加载 ssd.pth。"""

    name = "SSD"
    weights_file = "ssd.pth"
    model_kind = "ssd"

    def _build(self):
        from torchvision.models.detection import ssd300_vgg16
        from torchvision.models.detection.ssd import SSDClassificationHead
        from torchvision.models.detection import _utils as det_utils
        model = ssd300_vgg16(weights=None, weights_backbone=None)
        in_channels = det_utils.retrieve_out_channels(model.backbone, (300, 300))
        num_anchors = model.anchor_generator.num_anchors_per_location()
        model.head.classification_head = SSDClassificationHead(
            in_channels, num_anchors, _TV_NUM_CLASSES
        )
        return model

    def _relax_internal_nms(self, model):
        model.score_thresh = self.cand_conf
        model.nms_thresh = self.cand_iou
        model.detections_per_img = 300
        model.topk_candidates = 400


# 界面下拉框里的五个模型
MODEL_NAMES = ["Cascade-RCNN", "Faster-RCNN", "SSD", "EfficientDet", "YOLOv5"]

# 注册表：YOLOv5 / Faster-RCNN / SSD 为真实模型，其余暂为占位
DETECTORS = {name: MockDetector(name) for name in MODEL_NAMES}
DETECTORS["YOLOv5"] = Yolov5Detector()
DETECTORS["Faster-RCNN"] = FasterRCNNDetector()
DETECTORS["SSD"] = SSDDetector()


def get_detector(name):
    return DETECTORS.get(name, DETECTORS[MODEL_NAMES[0]])
