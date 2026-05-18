import os

# 项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 数据库路径
DB_PATH = os.path.join(BASE_DIR, "data", "oral_health.db")

# 图片存储目录
IMAGE_DIR = os.path.join(BASE_DIR, "data", "images")

# ORB 特征匹配参数
ORB_FEATURES = 1500           # ORB 特征点最大数量
MATCH_THRESHOLD = 0.15        # 最低匹配比例阈值（低于此值视为不匹配）
HAMMING_DISTANCE_RATIO = 0.75 # 汉明距离比率（Lowe's ratio test）

# 界面参数
WINDOW_WIDTH = 1100
WINDOW_HEIGHT = 700
IMAGE_DISPLAY_SIZE = (400, 400)
