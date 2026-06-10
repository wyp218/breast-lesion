"""标准 NMS 与 soft-NMS 的实现（本项目的改进点）。

- hard_nms : 标准非极大值抑制——重叠超过阈值的框直接删除。
- soft_nms : soft-NMS（Bodla et al. 2017）——重叠的框不直接删，而是按重叠程度
             降低其置信度（线性或高斯衰减），分数低于阈值才丢弃。这样彼此略有
             重叠的真实目标更容易被保留，提升召回。
- apply    : 按类别分别施加上述某一种方法的便捷封装。

仅依赖 numpy。框格式统一为 [x1, y1, x2, y2] 像素坐标。
"""

import numpy as np


def _iou(box, boxes):
    """一个框 [4] 与一组框 [N,4] 的 IoU，返回 [N]。"""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area + areas - inter
    return inter / np.clip(union, 1e-9, None)


def hard_nms(boxes, scores, iou_threshold=0.5):
    """标准 NMS。返回保留框在输入数组中的索引列表（按分数从高到低）。"""
    boxes = np.asarray(boxes, dtype=float)
    scores = np.asarray(scores, dtype=float)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        ious = _iou(boxes[i], boxes[order[1:]])
        order = order[1:][ious <= iou_threshold]   # 重叠过大的直接剔除
    return keep


def soft_nms(boxes, scores, iou_threshold=0.5, sigma=0.5,
             method="gaussian", score_threshold=0.001):
    """soft-NMS。返回 (保留索引列表, 对应的衰减后分数列表)。

    method: 'gaussian'（按 exp(-iou^2/sigma) 衰减）或 'linear'（iou>阈值时按 1-iou 衰减）。
    分数衰减到 score_threshold 以下的框被丢弃。
    """
    boxes = np.asarray(boxes, dtype=float)
    scores = np.asarray(scores, dtype=float).copy()
    ids = np.arange(len(boxes))

    keep, keep_scores = [], []
    b, s, idx = boxes.copy(), scores.copy(), ids.copy()
    while len(s) > 0:
        m = int(np.argmax(s))            # 取当前分数最高的框，保留
        keep.append(int(idx[m]))
        keep_scores.append(float(s[m]))

        m_box = b[m]
        b = np.delete(b, m, axis=0)
        idx = np.delete(idx, m)
        s = np.delete(s, m)
        if len(s) == 0:
            break

        ious = _iou(m_box, b)
        if method == "linear":
            weights = np.where(ious > iou_threshold, 1.0 - ious, 1.0)
        else:                            # gaussian（默认）
            weights = np.exp(-(ious ** 2) / sigma)
        s = s * weights                  # 不删除，只衰减分数

        mask = s > score_threshold       # 衰减到很低的丢弃
        b, idx, s = b[mask], idx[mask], s[mask]

    return keep, keep_scores


def apply(boxes, scores, classes, method="soft", iou_threshold=0.5,
          sigma=0.5, soft_method="gaussian", score_threshold=0.05):
    """按类别分别施加 NMS（method='hard'）或 soft-NMS（method='soft'）。

    返回 (保留索引列表, 对应分数列表)，索引指向输入数组。
    """
    boxes = np.asarray(boxes, dtype=float)
    scores = np.asarray(scores, dtype=float)
    classes = np.asarray(classes)

    keep_idx, keep_scores = [], []
    for c in np.unique(classes):
        sub = np.where(classes == c)[0]
        if method == "hard":
            k = hard_nms(boxes[sub], scores[sub], iou_threshold)
            keep_idx += [int(sub[i]) for i in k]
            keep_scores += [float(scores[sub[i]]) for i in k]
        else:
            k, sc = soft_nms(boxes[sub], scores[sub], iou_threshold,
                             sigma, soft_method, score_threshold)
            keep_idx += [int(sub[i]) for i in k]
            keep_scores += [float(x) for x in sc]
    return keep_idx, keep_scores
