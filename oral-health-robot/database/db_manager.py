"""
数据库管理模块：SQLite建表、CRUD操作、特征序列化存储
"""
import sqlite3
import os
import pickle
import numpy as np
from config import DB_PATH, IMAGE_DIR


def _ensure_image_dir():
    os.makedirs(IMAGE_DIR, exist_ok=True)


def get_connection():
    """获取数据库连接"""
    _ensure_image_dir()
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    """初始化数据库，创建所有表"""
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conditions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            description TEXT DEFAULT '',
            educational_content TEXT NOT NULL DEFAULT ''
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            condition_id INTEGER NOT NULL,
            file_path TEXT NOT NULL,
            features BLOB,
            keypoints BLOB,
            embedding BLOB,
            date_added TEXT DEFAULT (datetime('now','localtime')),
            FOREIGN KEY (condition_id) REFERENCES conditions(id) ON DELETE CASCADE
        )
    """)

    # 迁移旧表：添加 embedding 列（如果不存在）
    try:
        cursor.execute("ALTER TABLE images ADD COLUMN embedding BLOB")
    except sqlite3.OperationalError:
        pass  # 列已存在

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS diagnosis_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            input_image_path TEXT NOT NULL,
            matched_condition_id INTEGER,
            confidence REAL,
            diagnosis_time TEXT DEFAULT (datetime('now','localtime')),
            FOREIGN KEY (matched_condition_id) REFERENCES conditions(id) ON DELETE SET NULL
        )
    """)

    conn.commit()
    conn.close()


def serialize_features(descriptors, keypoints):
    """将OpenCV特征序列化为BLOB存储"""
    if descriptors is None:
        return None, None

    # 序列化描述符
    desc_bytes = pickle.dumps(descriptors)

    # 序列化关键点（cv2.KeyPoint不能直接pickle）
    kp_data = []
    for kp in keypoints:
        kp_data.append({
            'pt': kp.pt,
            'size': kp.size,
            'angle': kp.angle,
            'response': kp.response,
            'octave': kp.octave,
            'class_id': kp.class_id,
        })
    kp_bytes = pickle.dumps(kp_data)

    return desc_bytes, kp_bytes


def deserialize_features(desc_bytes, kp_bytes):
    """从BLOB反序列化特征"""
    import cv2
    descriptors = pickle.loads(desc_bytes)
    kp_data = pickle.loads(kp_bytes)
    keypoints = []
    for d in kp_data:
        kp = cv2.KeyPoint(
            x=d['pt'][0], y=d['pt'][1],
            size=d['size'], angle=d['angle'],
            response=d['response'], octave=d['octave'],
            class_id=d['class_id']
        )
        keypoints.append(kp)
    return descriptors, keypoints


# ========== Conditions 增删改查 ==========

def add_condition(name, educational_content, description=""):
    """新增口腔问题类别"""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO conditions (name, description, educational_content) VALUES (?, ?, ?)",
        (name, description, educational_content)
    )
    conn.commit()
    cond_id = cursor.lastrowid
    conn.close()
    return cond_id


def get_all_conditions():
    """获取所有口腔问题类别"""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, description, educational_content FROM conditions ORDER BY id")
    rows = cursor.fetchall()
    conn.close()
    return rows


def get_condition(condition_id):
    """获取单个类别信息"""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, name, description, educational_content FROM conditions WHERE id = ?",
        (condition_id,)
    )
    row = cursor.fetchone()
    conn.close()
    return row


def update_condition(condition_id, name=None, description=None, educational_content=None):
    """更新类别信息（支持部分更新，可随时修改科普内容）"""
    conn = get_connection()
    cursor = conn.cursor()
    row = get_condition(condition_id)
    if not row:
        conn.close()
        return False

    new_name = name if name is not None else row[1]
    new_desc = description if description is not None else row[2]
    new_content = educational_content if educational_content is not None else row[3]

    cursor.execute(
        "UPDATE conditions SET name = ?, description = ?, educational_content = ? WHERE id = ?",
        (new_name, new_desc, new_content, condition_id)
    )
    conn.commit()
    conn.close()
    return True


def delete_condition(condition_id):
    """删除类别（级联删除关联图片和特征）"""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM conditions WHERE id = ?", (condition_id,))
    conn.commit()
    conn.close()


# ========== Images 增删改查 ==========

def serialize_embedding(embedding_array):
    """将numpy embedding向量序列化为BLOB"""
    if embedding_array is None:
        return None
    return pickle.dumps(embedding_array)


def deserialize_embedding(blob):
    """从BLOB反序列化embedding向量"""
    if blob is None:
        return None
    return pickle.loads(blob)


def add_image(condition_id, file_path, features_blob=None, keypoints_blob=None,
              embedding_blob=None):
    """添加图片及其特征/embedding到数据库"""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO images (condition_id, file_path, features, keypoints, embedding) "
        "VALUES (?, ?, ?, ?, ?)",
        (condition_id, file_path, features_blob, keypoints_blob, embedding_blob)
    )
    conn.commit()
    img_id = cursor.lastrowid
    conn.close()
    return img_id


def get_images_by_condition(condition_id):
    """获取某个类别下的所有图片（含特征数据）"""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, condition_id, file_path, features, keypoints, embedding, date_added "
        "FROM images WHERE condition_id = ?",
        (condition_id,)
    )
    rows = cursor.fetchall()
    conn.close()
    return rows


def get_embeddings_by_condition(condition_id):
    """获取某个类别下所有有embedding的图片"""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, embedding FROM images "
        "WHERE condition_id = ? AND embedding IS NOT NULL",
        (condition_id,)
    )
    rows = cursor.fetchall()
    conn.close()
    return rows


def get_all_images():
    """获取所有图片（含特征数据）"""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, condition_id, file_path, features, keypoints, embedding, date_added "
        "FROM images"
    )
    rows = cursor.fetchall()
    conn.close()
    return rows


def get_image_count_by_condition():
    """统计每个类别的图片数量"""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT c.id, c.name, COUNT(i.id)
        FROM conditions c LEFT JOIN images i ON c.id = i.condition_id
        GROUP BY c.id
        ORDER BY c.id
    """)
    rows = cursor.fetchall()
    conn.close()
    return rows


def delete_image(image_id):
    """删除单张图片"""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM images WHERE id = ?", (image_id,))
    conn.commit()
    conn.close()


# ========== Diagnosis History ==========

def add_diagnosis_history(input_image_path, matched_condition_id, confidence):
    """记录诊断历史"""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO diagnosis_history (input_image_path, matched_condition_id, confidence) VALUES (?, ?, ?)",
        (input_image_path, matched_condition_id, confidence)
    )
    conn.commit()
    hist_id = cursor.lastrowid
    conn.close()
    return hist_id


def get_diagnosis_history(limit=50):
    """获取诊断历史"""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT h.id, h.input_image_path, c.name, h.confidence, h.diagnosis_time
        FROM diagnosis_history h LEFT JOIN conditions c ON h.matched_condition_id = c.id
        ORDER BY h.diagnosis_time DESC LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()
    return rows
