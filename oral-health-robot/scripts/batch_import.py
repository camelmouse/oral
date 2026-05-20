"""
批量导入脚本：从Kaggle Oral Diseases数据集导入图片到数据库
用法: python scripts/batch_import.py [--max-per-class N] [--limit M]
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import shutil
from database import db_manager
from database.db_manager import serialize_embedding
from engine.ai_classifier import get_classifier
from config import IMAGE_DIR


# 数据集文件夹 → 数据库condition名称映射
FOLDER_TO_CONDITION = {
    "Calculus": "牙结石",
    "Data caries": "龋齿（蛀牙）",
    "Gingivitis": "牙周炎",
    "Mouth Ulcer": "口腔溃疡",
    "Tooth Discoloration": "氟斑牙",
    "hypodontia": "牙齿缺失",
}

KAGGLE_PATH = os.path.join(
    os.path.expanduser("~"),
    ".cache", "kagglehub", "datasets", "salmansajid05",
    "oral-diseases", "versions", "3"
)


def get_condition_map():
    """获取数据库condition名称→ID映射"""
    conditions = db_manager.get_all_conditions()
    return {c[1]: c[0] for c in conditions}


def batch_import(max_per_class=50, dry_run=False):
    """
    批量导入图片
    max_per_class: 每个类别最多导入多少张
    dry_run: 仅打印计划，不实际导入
    """
    if not os.path.exists(KAGGLE_PATH):
        print(f"数据集路径不存在: {KAGGLE_PATH}")
        print("请先运行 kagglehub.dataset_download('salmansajid05/oral-diseases')")
        return

    classifier = get_classifier()
    if not classifier.is_loaded:
        print("正在加载AI模型...")
        if not classifier.load():
            print(f"AI模型加载失败: {classifier.error_message}")
            return
    print("AI模型就绪")

    cond_map = get_condition_map()

    # 确保所有需要的condition存在
    for cond_name in FOLDER_TO_CONDITION.values():
        if cond_name not in cond_map:
            print(f"数据库缺少类别: {cond_name}，请先通过管理后台添加")
            # 自动创建缺失的类别
            new_id = db_manager.add_condition(
                cond_name,
                f"{cond_name}的科普内容（待补充）",
                f"{cond_name}相关问题"
            )
            cond_map[cond_name] = new_id
            print(f"  已自动创建类别: {cond_name} (id={new_id})")

    total_imported = 0
    total_failed = 0
    total_skipped = 0

    for folder_name, cond_name in FOLDER_TO_CONDITION.items():
        folder_path = os.path.join(KAGGLE_PATH, folder_name)
        if not os.path.isdir(folder_path):
            print(f"跳过不存在的目录: {folder_path}")
            continue

        cond_id = cond_map.get(cond_name)
        if cond_id is None:
            print(f"未找到类别: {cond_name}")
            continue

        # 递归查找所有图片文件
        image_files = []
        for root, dirs, files in os.walk(folder_path):
            for f in files:
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    image_files.append(os.path.join(root, f))

        # 限制每类数量
        image_files = image_files[:max_per_class]
        print(f"\n{'='*50}")
        print(f"类别: {cond_name} ({folder_name})")
        print(f"待导入: {len(image_files)} 张 (每类上限 {max_per_class})")

        if dry_run:
            for f in image_files[:3]:
                print(f"  [DRY RUN] {os.path.basename(f)}")
            continue

        imported = 0
        for i, fpath in enumerate(image_files):
            fname = os.path.basename(fpath)
            dest = None
            try:
                # 复制图片
                base, ext = os.path.splitext(fname)
                dest = os.path.join(IMAGE_DIR, fname)
                counter = 1
                while os.path.exists(dest):
                    dest = os.path.join(IMAGE_DIR, f"{base}_{counter}{ext}")
                    counter += 1

                shutil.copy2(fpath, dest)

                if not os.path.exists(dest) or os.path.getsize(dest) == 0:
                    total_failed += 1
                    continue

                # 提取AI embedding
                embedding = classifier.extract_embedding(dest)
                if embedding is None:
                    os.remove(dest)
                    total_failed += 1
                    continue

                embedding_blob = serialize_embedding(embedding)
                if embedding_blob is None:
                    os.remove(dest)
                    total_failed += 1
                    continue

                # 存入数据库
                db_manager.add_image(
                    cond_id, dest,
                    features_blob=None, keypoints_blob=None,
                    embedding_blob=embedding_blob
                )
                imported += 1
                total_imported += 1

                if (imported) % 10 == 0:
                    print(f"  进度: {imported}/{len(image_files)}")

            except Exception as e:
                if dest and os.path.exists(dest):
                    os.remove(dest)
                total_failed += 1
                if total_failed <= 5:
                    print(f"  失败: {fname} - {e}")

        print(f"  完成: 导入 {imported} 张")

    print(f"\n{'='*50}")
    print(f"总计: 导入 {total_imported} 张, 失败 {total_failed} 张")
    print("批量导入完成!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="批量导入口腔疾病图片")
    parser.add_argument("--max-per-class", type=int, default=50,
                        help="每个类别最多导入图片数 (默认50)")
    parser.add_argument("--dry-run", action="store_true",
                        help="仅预览，不实际导入")
    args = parser.parse_args()

    batch_import(max_per_class=args.max_per_class, dry_run=args.dry_run)
