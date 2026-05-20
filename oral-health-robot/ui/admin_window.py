"""
管理界面：类别管理、科普内容编辑、图片导入、数据库统计
"""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import os
import shutil
from config import IMAGE_DIR
from database import db_manager
from engine.ai_classifier import get_classifier
from database.db_manager import serialize_features, serialize_embedding


class AdminWindow:
    """后台管理窗口"""

    def __init__(self, master=None):
        if master is None:
            self.window = tk.Toplevel()
        else:
            self.window = tk.Toplevel(master)

        self.window.title("口腔科普机器人 - 管理后台")
        self.window.geometry("1000x700")
        self._current_condition_id = None
        self._build_ui()
        self._refresh_data()

    def _build_ui(self):
        # 主布局：左(类别管理) + 右(图片管理)
        main_paned = ttk.PanedWindow(self.window, orient=tk.HORIZONTAL)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # ===== 左侧：类别管理 =====
        left_frame = ttk.LabelFrame(main_paned, text="口腔问题类别管理", padding=10)
        main_paned.add(left_frame, weight=1)

        # 类别列表
        ttk.Label(left_frame, text="已有类别（点击选中进行编辑）：").pack(anchor=tk.W)
        self.cond_listbox = tk.Listbox(left_frame, height=12)
        self.cond_listbox.pack(fill=tk.BOTH, expand=True, pady=(5, 5))
        self.cond_listbox.bind("<<ListboxSelect>>", self._on_condition_select)

        # 类别编辑区
        ttk.Label(left_frame, text="问题名称：").pack(anchor=tk.W)
        self.cond_name_var = tk.StringVar()
        ttk.Entry(left_frame, textvariable=self.cond_name_var).pack(fill=tk.X, pady=(0, 5))

        ttk.Label(left_frame, text="问题简述：").pack(anchor=tk.W)
        self.cond_desc_var = tk.StringVar()
        ttk.Entry(left_frame, textvariable=self.cond_desc_var).pack(fill=tk.X, pady=(0, 5))

        ttk.Label(left_frame, text="科普内容（可随时修改替换）：").pack(anchor=tk.W)
        self.cond_content_text = scrolledtext.ScrolledText(left_frame, height=10)
        self.cond_content_text.pack(fill=tk.BOTH, expand=True, pady=(0, 5))

        # 操作按钮
        btn_frame = ttk.Frame(left_frame)
        btn_frame.pack(fill=tk.X)
        ttk.Button(btn_frame, text="新增类别", command=self._add_condition).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="保存修改", command=self._update_condition).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="删除类别", command=self._delete_condition).pack(side=tk.LEFT, padx=2)

        # ===== 右侧：图片导入与统计 =====
        right_frame = ttk.LabelFrame(main_paned, text="参考图片导入与统计", padding=10)
        main_paned.add(right_frame, weight=1)

        # 统计区
        ttk.Label(right_frame, text="各类别图片数量：").pack(anchor=tk.W)
        self.stats_text = scrolledtext.ScrolledText(right_frame, height=8)
        self.stats_text.pack(fill=tk.X, pady=(0, 10))

        # 导入区
        ttk.Label(right_frame, text="导入参考图片到数据库：").pack(anchor=tk.W)

        import_frame = ttk.Frame(right_frame)
        import_frame.pack(fill=tk.X, pady=(5, 5))

        ttk.Label(import_frame, text="目标类别：").pack(side=tk.LEFT)
        self.import_cond_var = tk.StringVar()
        self.import_cond_combo = ttk.Combobox(import_frame, textvariable=self.import_cond_var,
                                               state="readonly", width=20)
        self.import_cond_combo.pack(side=tk.LEFT, padx=5)

        ttk.Button(import_frame, text="选择图片并导入", command=self._import_images).pack(side=tk.LEFT, padx=5)

        # 已导入图片列表
        ttk.Label(right_frame, text="已导入的参考图片：").pack(anchor=tk.W, pady=(10, 0))
        self.image_listbox = tk.Listbox(right_frame, height=10)
        self.image_listbox.pack(fill=tk.BOTH, expand=True, pady=(5, 5))

        img_btn_frame = ttk.Frame(right_frame)
        img_btn_frame.pack(fill=tk.X)
        ttk.Button(img_btn_frame, text="删除选中图片", command=self._delete_image).pack(side=tk.LEFT, padx=2)
        ttk.Button(img_btn_frame, text="刷新", command=self._refresh_data).pack(side=tk.RIGHT, padx=2)

    # ========== 数据刷新 ==========

    def _refresh_data(self):
        """刷新所有显示数据"""
        # 刷新类别列表
        self.cond_listbox.delete(0, tk.END)
        self.conditions = db_manager.get_all_conditions()
        self.cond_names = []
        for cond in self.conditions:
            self.cond_listbox.insert(tk.END, f"[{cond[0]}] {cond[1]}")
            self.cond_names.append(cond[1])

        # 刷新导入下拉框
        self.import_cond_combo["values"] = self.cond_names

        # 刷新统计
        self._refresh_stats()
        self._refresh_image_list()

    def _refresh_stats(self):
        self.stats_text.delete(1.0, tk.END)
        stats = db_manager.get_image_count_by_condition()
        for stat in stats:
            self.stats_text.insert(tk.END, f"  {stat[1]}: {stat[2]} 张参考图片\n")
        if not stats:
            self.stats_text.insert(tk.END, "  暂无数据")

    def _refresh_image_list(self):
        self.image_listbox.delete(0, tk.END)
        self.all_images = db_manager.get_all_images()
        # 构建id→名称映射
        name_map = {c[0]: c[1] for c in self.conditions}
        for img in self.all_images:
            cname = name_map.get(img[1], "未知")
            fname = os.path.basename(img[2])
            self.image_listbox.insert(tk.END, f"[{img[0]}] {cname} - {fname}")

    # ========== 类别操作 ==========

    def _on_condition_select(self, event):
        selection = self.cond_listbox.curselection()
        if not selection:
            return
        idx = selection[0]
        if idx < len(self.conditions):
            cond = self.conditions[idx]
            self._current_condition_id = cond[0]
            self.cond_name_var.set(cond[1])
            self.cond_desc_var.set(cond[2])
            self.cond_content_text.delete(1.0, tk.END)
            self.cond_content_text.insert(1.0, cond[3])

    def _add_condition(self):
        dialog = _ConditionDialog(self.window, "新增口腔问题类别")
        if dialog.result:
            name, desc, content = dialog.result
            try:
                db_manager.add_condition(name, content, desc)
                messagebox.showinfo("成功", f"类别「{name}」已添加")
                self._refresh_data()
            except Exception as e:
                messagebox.showerror("错误", f"添加失败：{e}")

    def _update_condition(self):
        if not self._current_condition_id:
            messagebox.showwarning("提示", "请先在左侧列表中选择一个类别")
            return
        name = self.cond_name_var.get().strip()
        desc = self.cond_desc_var.get().strip()
        content = self.cond_content_text.get(1.0, tk.END).strip()
        if not name or not content:
            messagebox.showwarning("提示", "问题名称和科普内容不能为空")
            return
        try:
            db_manager.update_condition(self._current_condition_id, name, desc, content)
            messagebox.showinfo("成功", f"类别「{name}」已更新（科普内容已保存）")
            self._refresh_data()
        except Exception as e:
            messagebox.showerror("错误", f"更新失败：{e}")

    def _delete_condition(self):
        if not self._current_condition_id:
            messagebox.showwarning("提示", "请先在左侧列表中选择一个类别")
            return
        cond = db_manager.get_condition(self._current_condition_id)
        if not cond:
            return
        ok = messagebox.askyesno("确认删除",
                                  f"确定要删除类别「{cond[1]}」吗？\n"
                                  "该类别下的所有参考图片和特征数据将一并删除。")
        if ok:
            db_manager.delete_condition(self._current_condition_id)
            self._current_condition_id = None
            self.cond_name_var.set("")
            self.cond_desc_var.set("")
            self.cond_content_text.delete(1.0, tk.END)
            self._refresh_data()
            messagebox.showinfo("成功", "类别已删除")

    # ========== 图片导入 ==========

    def _import_images(self):
        target_name = self.import_cond_var.get()
        if not target_name:
            messagebox.showwarning("提示", "请先选择目标类别")
            return

        # 查找类别ID
        cond_map = {c[1]: c[0] for c in self.conditions}
        cond_id = cond_map.get(target_name)
        if cond_id is None:
            messagebox.showerror("错误", "未找到该类别")
            return

        files = filedialog.askopenfilenames(
            title="选择参考图片",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp"), ("所有文件", "*.*")]
        )
        if not files:
            return

        imported = 0
        failed = 0
        error_details = []

        # 尝试加载AI分类器用于提取embedding
        classifier = get_classifier()
        ai_available = classifier.is_loaded or classifier.load()

        for fpath in files:
            fname = os.path.basename(fpath)
            dest = None
            try:
                # 复制图片到data/images目录
                base, ext = os.path.splitext(fname)
                dest = os.path.join(IMAGE_DIR, fname)
                counter = 1
                while os.path.exists(dest):
                    dest = os.path.join(IMAGE_DIR, f"{base}_{counter}{ext}")
                    counter += 1

                shutil.copy2(fpath, dest)

                # 检查文件是否复制成功
                if not os.path.exists(dest) or os.path.getsize(dest) == 0:
                    error_details.append(f"{fname}: 文件复制失败或文件为空")
                    failed += 1
                    continue

                # 提取AI embedding（主要特征）
                embedding_blob = None
                if ai_available:
                    embedding = classifier.extract_embedding(dest)
                    if embedding is not None:
                        embedding_blob = serialize_embedding(embedding)

                if embedding_blob is None and not ai_available:
                    error_details.append(f"{fname}: AI模型未加载，无法提取特征")
                    failed += 1
                    continue

                # 同时提取ORB特征作为备用
                from engine.feature_matcher import extract_features
                kp, desc = extract_features(dest)
                features_blob, kp_blob = None, None
                if desc is not None and len(desc) >= 5:
                    features_blob, kp_blob = serialize_features(desc, kp)

                # 存入数据库（embedding为主，ORB为备用）
                db_manager.add_image(cond_id, dest, features_blob, kp_blob,
                                     embedding_blob)
                imported += 1
            except Exception as e:
                if dest and os.path.exists(dest):
                    os.remove(dest)
                error_details.append(f"{fname}: {str(e)}")
                failed += 1

        # 构建详细报告
        msg = f"成功导入: {imported} 张\n失败: {failed} 张\n"
        if error_details:
            msg += "\n失败详情（前10条）：\n"
            for detail in error_details[:10]:
                msg += f"  - {detail}\n"
            if len(error_details) > 10:
                msg += f"  ... 还有 {len(error_details) - 10} 条\n"

        messagebox.showinfo("导入完成", msg)
        self._refresh_data()

    def _delete_image(self):
        selection = self.image_listbox.curselection()
        if not selection:
            messagebox.showwarning("提示", "请先选择一张图片")
            return
        idx = selection[0]
        if idx < len(self.all_images):
            img = self.all_images[idx]
            ok = messagebox.askyesno("确认删除",
                                     f"确定要删除这张参考图片吗？\n{os.path.basename(img[2])}")
            if ok:
                db_manager.delete_image(img[0])
                # 尝试删除文件
                try:
                    if os.path.exists(img[2]):
                        os.remove(img[2])
                except Exception:
                    pass
                self._refresh_data()
                messagebox.showinfo("成功", "图片已删除")


class _ConditionDialog:
    """新增类别的简易弹窗"""

    def __init__(self, parent, title):
        self.result = None
        dlg = tk.Toplevel(parent)
        dlg.title(title)
        dlg.geometry("500x400")
        dlg.transient(parent)
        dlg.grab_set()

        ttk.Label(dlg, text="问题名称：").pack(anchor=tk.W, padx=10, pady=(10, 0))
        name_var = tk.StringVar()
        ttk.Entry(dlg, textvariable=name_var).pack(fill=tk.X, padx=10, pady=(0, 5))

        ttk.Label(dlg, text="问题简述：").pack(anchor=tk.W, padx=10)
        desc_var = tk.StringVar()
        ttk.Entry(dlg, textvariable=desc_var).pack(fill=tk.X, padx=10, pady=(0, 5))

        ttk.Label(dlg, text="科普内容：").pack(anchor=tk.W, padx=10)
        content_text = scrolledtext.ScrolledText(dlg, height=10)
        content_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        def on_ok():
            name = name_var.get().strip()
            content = content_text.get(1.0, tk.END).strip()
            if not name or not content:
                messagebox.showwarning("提示", "问题名称和科普内容不能为空")
                return
            self.result = (name, desc_var.get().strip(), content)
            dlg.destroy()

        btn_frame = ttk.Frame(dlg)
        btn_frame.pack(pady=(0, 10))
        ttk.Button(btn_frame, text="确定", command=on_ok).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="取消", command=dlg.destroy).pack(side=tk.LEFT, padx=5)

        dlg.wait_window()
