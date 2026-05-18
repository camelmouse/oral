"""
诊断调度模块：遍历所有类别数据库，对比匹配，返回最佳诊断结果
"""
from database import db_manager
from engine.feature_matcher import extract_features, match_features
from config import MATCH_THRESHOLD


class DiagnosisResult:
    """诊断结果数据类"""

    def __init__(self, condition_id, condition_name, educational_content,
                 confidence, match_count, matched_image_id, matched_image_path):
        self.condition_id = condition_id
        self.condition_name = condition_name
        self.educational_content = educational_content
        self.confidence = confidence          # 0.0 - 1.0
        self.match_count = match_count        # 匹配上的特征点数
        self.matched_image_id = matched_image_id
        self.matched_image_path = matched_image_path

    def __repr__(self):
        return (f"DiagnosisResult(condition={self.condition_name}, "
                f"confidence={self.confidence:.2%}, matches={self.match_count})")


def diagnose(image_path):
    """
    对输入图片执行诊断
    参数: image_path - 用户选择的图片路径
    返回: (best_result, all_results)
      - best_result: DiagnosisResult 或 None（无可信匹配时）
      - all_results: 所有类别的匹配结果列表（按置信度降序）
    """
    # 1. 提取输入图片的特征
    input_kp, input_desc = extract_features(image_path)
    if input_desc is None or len(input_desc) < 5:
        return None, []

    # 2. 获取所有口腔问题类别
    conditions = db_manager.get_all_conditions()
    if not conditions:
        return None, []

    all_results = []

    # 3. 遍历每个类别数据库进行匹配
    for cond in conditions:
        cond_id, cond_name, cond_desc, cond_content = cond

        # 获取该类别下的所有图片特征
        image_rows = db_manager.get_images_by_condition(cond_id)
        if not image_rows:
            continue

        best_score = 0.0
        best_count = 0
        best_img_id = None
        best_img_path = None

        for img_row in image_rows:
            img_id, _, file_path, features_blob, kp_blob, _ = img_row

            if features_blob is None:
                continue

            try:
                db_desc, _ = db_manager.deserialize_features(features_blob, kp_blob)
                good_count, score = match_features(input_desc, db_desc)

                if score > best_score:
                    best_score = score
                    best_count = good_count
                    best_img_id = img_id
                    best_img_path = file_path
            except Exception:
                continue

        result = DiagnosisResult(
            condition_id=cond_id,
            condition_name=cond_name,
            educational_content=cond_content,
            confidence=best_score,
            match_count=best_count,
            matched_image_id=best_img_id,
            matched_image_path=best_img_path,
        )
        all_results.append(result)

    # 4. 按置信度降序排列
    all_results.sort(key=lambda r: r.confidence, reverse=True)

    # 5. 检查最佳结果是否超过阈值
    best_result = None
    if all_results and all_results[0].confidence >= MATCH_THRESHOLD:
        best_result = all_results[0]
        # 记录诊断历史
        db_manager.add_diagnosis_history(
            image_path, best_result.condition_id, best_result.confidence
        )

    return best_result, all_results
