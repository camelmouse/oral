"""
口腔科普机器人 — 程序入口
"""
import sys
import os

# 确保项目根目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from database.db_manager import init_db
from knowledge.knowledge_base import init_presets
from ui.main_window import MainWindow


def main():
    print("正在初始化口腔科普机器人系统...")

    # 1. 初始化数据库（建表）
    init_db()
    print("  [OK] 数据库初始化完成")

    # 2. 写入预置口腔问题模板（仅首次）
    init_presets()
    print("  [OK] 科普知识库就绪")

    # 3. 启动主界面
    print("  [OK] 启动图形界面...")
    app = MainWindow()
    app.run()


if __name__ == "__main__":
    main()
