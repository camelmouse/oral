"""
诊断调度模块：AI深度分类 + 数据库embedding相似度验证
"""
from database import db_manager
from engine.ai_classifier import get_classifier, cosine_similarity
from config import MATCH_THRESHOLD


class DiagnosisResult:
    """诊断结果数据类"""

    def __init__(self, condition_id, condition_name, educational_content,
                 confidence, match_count, matched_image_id, matched_image_path):
        self.condition_id = condition_id
        self.condition_name = condition_name
        self.educational_content = educational_content
        self.confidence = confidence          # 0.0 - 1.0
        self.match_count = match_count        # 匹配上的参考图片数
        self.matched_image_id = matched_image_id
        self.matched_image_path = matched_image_path

    def __repr__(self):
        return (f"DiagnosisResult(condition={self.condition_name}, "
                f"confidence={self.confidence:.2%}, matches={self.match_count})")


def diagnose(image_path):
    """
    对输入图片执行AI诊断

    流程:
    1. AI模型直接分类 → 得到预测类别 + 置信度
    2. 提取输入图片的embedding向量
    3. 在对应类别数据库中找到最相似的参考图片
    4. 结合AI置信度 + embedding相似度 = 最终置信度
    5. 为所有类别构建DiagnosisResult（使用模型全部分类概率）

    返回: (best_result, all_results)
    """
    classifier = get_classifier()
    if not classifier.is_loaded:
        ok = classifier.load()
        if not ok:
            # 模型加载失败，返回空结果
            return None, []

    # 1. AI分类
    predicted_class, ai_confidence, all_probs = classifier.classify(image_path)
    if predicted_class is None:
        return None, []

    # 2. 提取输入图片的embedding
    input_embedding = classifier.extract_embedding(image_path)

    # 3. 获取所有条件，构建名称→条件映射
    conditions = db_manager.get_all_conditions()
    if not conditions:
        return None, []

    # 模型类别名 → 数据库condition映射
    cond_by_name = {}
    for cond in conditions:
        cond_by_name[cond[1]] = cond

    all_results = []

    # 4. 为每个模型预测类别构建DiagnosisResult
    for class_name, class_prob in all_probs:
        # 映射到数据库condition
        mapped_name = classifier.map_to_condition(class_name)
        cond = cond_by_name.get(mapped_name)

        if cond is None:
            # 数据库中没有对应类别，使用AI结果直接展示
            all_results.append(DiagnosisResult(
                condition_id=-1,
                condition_name=mapped_name,
                educational_content="（数据库中暂无此类别，请通过管理后台添加）",
                confidence=class_prob,
                match_count=0,
                matched_image_id=None,
                matched_image_path=None,
            ))
            continue

        cond_id, cond_name, cond_desc, cond_content = cond

        # 在数据库中查找最相似的参考图片
        best_similarity = 0.0
        best_img_id = None
        best_img_path = None

        if input_embedding is not None:
            emb_rows = db_manager.get_embeddings_by_condition(cond_id)
            for emb_row in emb_rows:
                img_id, emb_blob = emb_row
                if emb_blob is None:
                    continue
                try:
                    db_emb = db_manager.deserialize_embedding(emb_blob)
                    sim = cosine_similarity(input_embedding, db_emb)
                    if sim > best_similarity:
                        best_similarity = sim
                        best_img_id = img_id
                        # 获取图片路径
                        conn = db_manager.get_connection()
                        cur = conn.cursor()
                        cur.execute(
                            "SELECT file_path FROM images WHERE id = ?", (img_id,)
                        )
                        row = cur.fetchone()
                        conn.close()
                        if row:
                            best_img_path = row[0]
                except Exception:
                    continue

        # 综合置信度：AI分类概率 70% + embedding相似度 30%
        if best_similarity > 0:
            combined_confidence = class_prob * 0.7 + best_similarity * 0.3
        else:
            combined_confidence = class_prob

        result = DiagnosisResult(
            condition_id=cond_id,
            condition_name=cond_name,
            educational_content=cond_content,
            confidence=combined_confidence,
            match_count=1 if best_similarity > 0 else 0,
            matched_image_id=best_img_id,
            matched_image_path=best_img_path,
        )
        all_results.append(result)

    # 5. 按置信度降序排列
    all_results.sort(key=lambda r: r.confidence, reverse=True)

    # 6. 检查最佳结果
    best_result = None
    if all_results and all_results[0].confidence >= MATCH_THRESHOLD:
        best_result = all_results[0]
        if best_result.condition_id > 0:
            db_manager.add_diagnosis_history(
                image_path, best_result.condition_id, best_result.confidence
            )

    return best_result, all_results
