"""
ORB特征提取与匹配引擎
"""
import cv2
import numpy as np
from config import ORB_FEATURES, HAMMING_DISTANCE_RATIO


def create_orb_detector():
    """创建ORB检测器"""
    return cv2.ORB_create(nfeatures=ORB_FEATURES)


def extract_features(image_path):
    """
    从图片提取ORB特征
    返回: (keypoints, descriptors) 或 (None, None)
    """
    # 使用 np.fromfile + cv2.imdecode 替代 cv2.imread
    # 因为 cv2.imread 在 Windows 上不支持中文/非ASCII路径
    try:
        img_data = np.fromfile(image_path, dtype=np.uint8)
        img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
    except Exception:
        return None, None

    if img is None:
        return None, None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 直方图均衡化增强对比度
    gray = cv2.equalizeHist(gray)

    orb = create_orb_detector()
    keypoints, descriptors = orb.detectAndCompute(gray, None)

    return keypoints, descriptors


def extract_features_from_image(img):
    """
    从numpy图片数组直接提取ORB特征（避免重复读取文件）
    返回: (keypoints, descriptors) 或 (None, None)
    """
    if img is None:
        return None, None
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    gray = cv2.equalizeHist(gray)
    orb = create_orb_detector()
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    return keypoints, descriptors


def match_features(desc1, desc2):
    """
    匹配两组描述符
    返回: (good_matches_count, match_score)
    match_score = good_matches / min(kp1, kp2)
    """
    if desc1 is None or desc2 is None:
        return 0, 0.0

    if len(desc1) < 2 or len(desc2) < 2:
        return 0, 0.0

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    try:
        matches = bf.knnMatch(desc1, desc2, k=2)
    except cv2.error:
        return 0, 0.0

    # Lowe's ratio test：筛选高质量匹配点
    good_matches = []
    for pair in matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < HAMMING_DISTANCE_RATIO * n.distance:
                good_matches.append(m)
        elif len(pair) == 1:
            good_matches.append(pair[0])

    min_kp = min(len(desc1), len(desc2))
    if min_kp == 0:
        return 0, 0.0

    match_score = len(good_matches) / min_kp
    return len(good_matches), match_score


def match_features_from_db(input_desc, db_descriptors):
    """
    将输入图片的描述符与数据库中一组描述符进行匹配
    db_descriptors: 列表 [(img_id, descriptors), ...]
    返回: 最佳匹配 (img_id, good_matches, score)
    """
    best_match = (None, 0, 0.0)
    for img_id, db_desc in db_descriptors:
        good_count, score = match_features(input_desc, db_desc)
        if score > best_match[2]:
            best_match = (img_id, good_count, score)
    return best_match
