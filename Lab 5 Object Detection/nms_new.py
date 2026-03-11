import numpy as np

def non_max_suppression_fast(boxes, probs=None, overlapThresh=0.3):
    # 如果没有框，返回空
    if len(boxes) == 0:
        return []

    # 转换类型为 float 为了除法运算
    if boxes.dtype.kind == "i":
        boxes = boxes.astype("float")

    pick = []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    area = (x2 - x1 + 1) * (y2 - y1 + 1)

    # 关键优化：根据置信度(probs)排序，而不是坐标
    # 如果没有提供 probs，则退化为按 y2 排序（兼容旧代码逻辑，但不推荐）
    if probs is not None:
        idxs = np.argsort(probs)
    else:
        idxs = np.argsort(y2)

    while len(idxs) > 0:
        # 选取列表中概率最大的索引（最后一位）
        last = len(idxs) - 1
        i = idxs[last]
        pick.append(i)

        # 找到当前最大框与其他所有框的重叠区域坐标
        xx1 = np.maximum(x1[i], x1[idxs[:last]])
        yy1 = np.maximum(y1[i], y1[idxs[:last]])
        xx2 = np.minimum(x2[i], x2[idxs[:last]])
        yy2 = np.minimum(y2[i], y2[idxs[:last]])

        # 计算重叠区域的长宽
        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)

        # 计算重叠比例
        overlap = (w * h) / area[idxs[:last]]

        # 删除重叠率大于阈值的索引
        # np.where 返回满足条件的索引，配合 delete 删除
        idxs = np.delete(idxs, np.concatenate(([last],
            np.where(overlap > overlapThresh)[0])))

    # 返回整数类型的坐标
    return boxes[pick].astype("int")