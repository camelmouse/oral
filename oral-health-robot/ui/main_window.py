"""
主界面：图片诊断模式 — 选择图片 → 诊断 → 展示科普内容
"""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import os
import threading
from PIL import Image, ImageTk
from config import IMAGE_DISPLAY_SIZE
from engine.diagnosis import diagnose
from engine.ai_classifier import get_classifier
from database import db_manager
from ui.admin_window import AdminWindow


class MainWindow:
    """主窗口 — 诊断模式"""

    def __init__(self):
        self.window = tk.Tk()
        self.window.title("口腔科普机器人 - AI诊断系统")
        self.window.geometry("1100x750")
        self.window.minsize(900, 600)

        self._current_image_path = None
        self._build_ui()
        self._preload_model()

    def _build_ui(self):
        # 顶部工具栏
        toolbar = ttk.Frame(self.window)
        toolbar.pack(fill=tk.X, padx=10, pady=(10, 0))

        ttk.Label(toolbar, text="口腔科普机器人",
                  font=("Microsoft YaHei", 16, "bold")).pack(side=tk.LEFT)

        self.model_status_label = ttk.Label(toolbar, text="", foreground="gray")
        self.model_status_label.pack(side=tk.LEFT, padx=(20, 0))

        ttk.Button(toolbar, text="管理后台", command=self._open_admin).pack(side=tk.RIGHT, padx=5)
        ttk.Button(toolbar, text="查看历史", command=self._show_history).pack(side=tk.RIGHT, padx=5)

        # 分隔线
        ttk.Separator(self.window, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=10, pady=5)

        # 主体：左(图片) + 右(结果)
        main_frame = ttk.Frame(self.window)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        # ===== 左侧：图片显示 =====
        left_frame = ttk.LabelFrame(main_frame, text="待诊断图片", padding=10)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # 图片显示区
        self.image_label = ttk.Label(left_frame, text="请选择口腔图片\n支持 .jpg .png .bmp",
                                     anchor=tk.CENTER, relief=tk.SUNKEN,
                                     background="#f0f0f0")
        self.image_label.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        self._display_placeholder()

        # 操作按钮
        btn_frame = ttk.Frame(left_frame)
        btn_frame.pack(fill=tk.X)
        ttk.Button(btn_frame, text="选择图片", command=self._select_image).pack(side=tk.LEFT, padx=2)
        self.diagnose_btn = ttk.Button(btn_frame, text="开始诊断",
                                       command=self._run_diagnosis, state=tk.DISABLED)
        self.diagnose_btn.pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="清空", command=self._clear).pack(side=tk.LEFT, padx=2)

        self.status_label = ttk.Label(left_frame, text="", foreground="gray")
        self.status_label.pack(anchor=tk.W, pady=(5, 0))

        # ===== 右侧：诊断结果 =====
        right_frame = ttk.LabelFrame(main_frame, text="诊断结果", padding=10)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))

        # 诊断结果概览
        self.result_header = ttk.Label(right_frame, text="等待诊断...",
                                       font=("Microsoft YaHei", 11))
        self.result_header.pack(anchor=tk.W)

        self.confidence_label = ttk.Label(right_frame, text="")
        self.confidence_label.pack(anchor=tk.W, pady=(0, 10))

        # 科普内容区
        ttk.Label(right_frame, text="口腔科普内容：", font=("Microsoft YaHei", 10, "bold")).pack(anchor=tk.W)
        self.content_text = scrolledtext.ScrolledText(right_frame, wrap=tk.WORD, state=tk.DISABLED)
        self.content_text.pack(fill=tk.BOTH, expand=True, pady=(5, 10))

        # 备选结果
        ttk.Label(right_frame, text="其他可能问题：", font=("Microsoft YaHei", 9)).pack(anchor=tk.W)
        self.alternatives_text = scrolledtext.ScrolledText(right_frame, height=6, wrap=tk.WORD,
                                                           state=tk.DISABLED)
        self.alternatives_text.pack(fill=tk.X)

    def _preload_model(self):
        """后台预加载AI模型"""
        self.model_status_label.configure(text="AI模型加载中...", foreground="orange")

        def load_model():
            classifier = get_classifier()
            if classifier.load():
                self.window.after(0, lambda: self.model_status_label.configure(
                    text="AI模型就绪", foreground="green"))
            else:
                self.window.after(0, lambda: self.model_status_label.configure(
                    text="AI模型未加载（将使用备用方案）", foreground="red"))

        threading.Thread(target=load_model, daemon=True).start()

    def _display_placeholder(self):
        try:
            placeholder = Image.new("RGB", IMAGE_DISPLAY_SIZE, color="#f0f0f0")
            photo = ImageTk.PhotoImage(placeholder)
            self.image_label.configure(image=photo, text="", compound=tk.CENTER)
            self.image_label.image = photo
        except Exception:
            pass

    def _select_image(self):
        file_path = filedialog.askopenfilename(
            title="选择口腔图片",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp"), ("所有文件", "*.*")]
        )
        if not file_path:
            return

        self._current_image_path = file_path
        self._display_image(file_path)
        self.diagnose_btn.configure(state=tk.NORMAL)
        self.status_label.configure(text=f"已选择: {os.path.basename(file_path)}")

    def _display_image(self, image_path):
        try:
            img = Image.open(image_path)
            img.thumbnail(IMAGE_DISPLAY_SIZE, Image.LANCZOS)

            # 如果图片小于显示区，在白色背景上居中
            display = Image.new("RGB", IMAGE_DISPLAY_SIZE, color="white")
            x = (IMAGE_DISPLAY_SIZE[0] - img.width) // 2
            y = (IMAGE_DISPLAY_SIZE[1] - img.height) // 2
            display.paste(img, (x, y))

            photo = ImageTk.PhotoImage(display)
            self.image_label.configure(image=photo, text="", compound=tk.CENTER)
            self.image_label.image = photo
        except Exception as e:
            self.image_label.configure(image="", text=f"无法显示图片\n{str(e)}")
            self.image_label.image = None

    def _run_diagnosis(self):
        if not self._current_image_path:
            return

        self.status_label.configure(text="正在诊断中，请稍候...", foreground="blue")
        self.window.update_idletasks()

        try:
            best_result, all_results = diagnose(self._current_image_path)
        except Exception as e:
            messagebox.showerror("诊断出错", f"诊断过程发生错误：\n{str(e)}")
            self.status_label.configure(text="诊断失败", foreground="red")
            return

        if best_result is None:
            self.result_header.configure(text="诊断结果：未能识别", foreground="red")
            self.confidence_label.configure(text="")
            self._set_text(self.content_text,
                           "未能匹配到已知的口腔问题。\n\n可能的原因：\n"
                           "1. 数据库中的参考图片不足，请管理员补充更多图片\n"
                           "2. 图片质量不佳（光线、角度、遮挡等）\n"
                           "3. 该口腔问题尚未录入系统\n\n"
                           "建议：请在管理后台添加对应的口腔问题类别和参考图片。")
            self._set_text(self.alternatives_text, "无备选结果")
            self.status_label.configure(text="诊断完成 — 未匹配到有效结果", foreground="orange")
            return

        # 展示最佳结果
        self.result_header.configure(
            text=f"诊断结果：{best_result.condition_name}",
            foreground="#2e7d32"
        )
        self.confidence_label.configure(
            text=f"AI诊断置信度：{best_result.confidence:.1%}   |   数据库参考匹配：{best_result.match_count} 张"
        )
        self._set_text(self.content_text, best_result.educational_content)

        # 展示备选结果
        alt_lines = []
        for i, r in enumerate(all_results[1:6], 1):  # Top-5备选
            if r.confidence > 0:
                alt_lines.append(f"{i}. {r.condition_name} — 置信度 {r.confidence:.1%}")
        if alt_lines:
            self._set_text(self.alternatives_text, "\n".join(alt_lines))
        else:
            self._set_text(self.alternatives_text, "无备选结果")

        self.status_label.configure(
            text=f"诊断完成 — 匹配到「{best_result.condition_name}」",
            foreground="green"
        )

    def _set_text(self, widget, text):
        widget.configure(state=tk.NORMAL)
        widget.delete(1.0, tk.END)
        widget.insert(1.0, text)
        widget.configure(state=tk.DISABLED)

    def _clear(self):
        self._current_image_path = None
        self._display_placeholder()
        self.diagnose_btn.configure(state=tk.DISABLED)
        self.status_label.configure(text="")
        self.result_header.configure(text="等待诊断...", foreground="black")
        self.confidence_label.configure(text="")
        self._set_text(self.content_text, "")
        self._set_text(self.alternatives_text, "")
        self.image_label.image = None

    def _open_admin(self):
        AdminWindow(self.window)

    def _show_history(self):
        history = db_manager.get_diagnosis_history(limit=50)
        if not history:
            messagebox.showinfo("诊断历史", "暂无诊断记录")
            return

        dlg = tk.Toplevel(self.window)
        dlg.title("诊断历史")
        dlg.geometry("700x400")

        tree = ttk.Treeview(dlg, columns=("time", "condition", "confidence", "path"),
                            show="headings", height=15)
        tree.heading("time", text="诊断时间")
        tree.heading("condition", text="诊断结果")
        tree.heading("confidence", text="置信度")
        tree.heading("path", text="输入图片")
        tree.column("time", width=150)
        tree.column("condition", width=120)
        tree.column("confidence", width=80)
        tree.column("path", width=300)

        for h in history:
            cname = h[2] if h[2] else "未匹配"
            conf = f"{h[3]:.1%}" if h[3] else "-"
            tree.insert("", tk.END, values=(h[4], cname, conf, h[1]))

        scrollbar = ttk.Scrollbar(dlg, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)

        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=10)

    def run(self):
        self.window.mainloop()
