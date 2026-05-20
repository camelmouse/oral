"""
AI口腔疾病分类器 — 基于 SigLIP 2 深度学习模型
使用 HuggingFace 预训练模型: prithivMLmods/tooth-agenesis-siglip2
"""
import numpy as np
from PIL import Image


class OralDiseaseClassifier:
    """口腔疾病AI分类器

    支持的类别:
    - Calculus (牙结石)
    - Caries (龋齿)
    - Gingivitis (牙龈炎/牙周炎)
    - Mouth Ulcer (口腔溃疡)
    - Tooth Discoloration (牙齿变色/氟斑牙)
    - Hypodontia (牙齿缺失)
    """

    CLASS_NAMES = [
        "Calculus",
        "Caries",
        "Gingivitis",
        "Hypodontia",
        "Mouth Ulcer",
        "Tooth Discoloration",
    ]

    # 模型类别 → 数据库 condition 名称映射
    CLASS_TO_CONDITION = {
        "Calculus": "牙结石",
        "Caries": "龋齿（蛀牙）",
        "Gingivitis": "牙周炎",
        "Mouth Ulcer": "口腔溃疡",
        "Tooth Discoloration": "氟斑牙",
        "Hypodontia": "牙齿缺失",
    }

    def __init__(self):
        self.model = None
        self.processor = None
        self._loaded = False
        self._load_error = None

    def load(self):
        """加载模型（首次运行自动下载 ~400MB，之后从缓存读取）"""
        if self._loaded:
            return True
        if self._load_error:
            return False

        try:
            import os
            import torch
            from transformers import SiglipForImageClassification, AutoImageProcessor

            # 优先使用HF镜像（解决网络受限问题）
            if "HF_ENDPOINT" not in os.environ:
                os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

            model_name = "prithivMLmods/tooth-agenesis-siglip2"
            self.model = SiglipForImageClassification.from_pretrained(
                model_name, torch_dtype=torch.float32
            )
            self.processor = AutoImageProcessor.from_pretrained(model_name)
            self._loaded = True
            return True
        except Exception as e:
            self._load_error = str(e)
            return False

    @property
    def is_loaded(self):
        return self._loaded

    @property
    def error_message(self):
        return self._load_error

    def classify(self, image_path):
        """对口腔图片进行分类

        返回: (predicted_class, confidence, all_probs)
          - predicted_class: 模型类别名(如 'Caries')
          - confidence: 置信度 0.0-1.0
          - all_probs: [(class_name, probability), ...] 按概率降序排列
        """
        if not self._loaded:
            ok = self.load()
            if not ok:
                return None, 0.0, []

        import torch

        try:
            image = Image.open(image_path).convert("RGB")
        except Exception:
            return None, 0.0, []

        inputs = self.processor(images=image, return_tensors="pt")

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]

        all_probs = []
        for i, name in enumerate(self.CLASS_NAMES):
            all_probs.append((name, float(probs[i])))
        all_probs.sort(key=lambda x: x[1], reverse=True)

        best_idx = int(torch.argmax(probs))
        return self.CLASS_NAMES[best_idx], float(probs[best_idx]), all_probs

    def extract_embedding(self, image_path):
        """从图片提取深度学习特征向量 (embedding)

        返回: numpy array (768维), 或 None
        """
        if not self._loaded:
            ok = self.load()
            if not ok:
                return None

        import torch

        try:
            image = Image.open(image_path).convert("RGB")
        except Exception:
            return None

        inputs = self.processor(images=image, return_tensors="pt")

        with torch.no_grad():
            vision_outputs = self.model.vision_model(
                pixel_values=inputs["pixel_values"]
            )
            embedding = vision_outputs.pooler_output[0].cpu().numpy()

        return embedding.astype(np.float32)

    def map_to_condition(self, class_name):
        """将模型类别映射到数据库 condition 名称"""
        return self.CLASS_TO_CONDITION.get(class_name, class_name)


# 全局单例
_classifier_instance = None


def get_classifier():
    """获取全局分类器实例（单例模式，避免重复加载模型）"""
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = OralDiseaseClassifier()
    return _classifier_instance


def cosine_similarity(a, b):
    """计算两个向量的余弦相似度"""
    if a is None or b is None or len(a) == 0 or len(b) == 0:
        return 0.0
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))
