import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from data_loader import load_data, generate_sample_data
from analyzer import SpeedAnalyzer
from engine_model import run_simulation
from pid_controller import AreaPID


class EnginePIDApp:
    """发动机ECU分区域PID调速分析系统 GUI"""

    def __init__(self, root):
        self.root = root
        self.root.title("甲醇发电机组 ECU 分区域PID调速分析系统")
        self.root.geometry("1280x800")

        self.cal_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")
        self.data = None
        self.sim_result = None
        self.analysis_result = None

        self._build_ui()

    def _build_ui(self):
        """构建主界面"""
        # 顶部信息栏
        top_frame = ttk.Frame(self.root, padding=5)
        top_frame.pack(fill=tk.X)
        ttk.Label(top_frame, text="15L 甲醇发电机组 ECU 分区域PID调速分析系统",
                  font=("Microsoft YaHei", 14, "bold")).pack(side=tk.LEFT)
        self.status_var = tk.StringVar(value="就绪")
        ttk.Label(top_frame, textvariable=self.status_var, foreground="gray").pack(side=tk.RIGHT)

        # 标签页
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # 创建4个标签页
        self.tab_import = ttk.Frame(self.notebook)
        self.tab_analysis = ttk.Frame(self.notebook)
        self.tab_sim = ttk.Frame(self.notebook)
        self.tab_calibration = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_import, text="  数据导入  ")
        self.notebook.add(self.tab_analysis, text="  调速分析  ")
        self.notebook.add(self.tab_sim, text="  仿真模拟  ")
        self.notebook.add(self.tab_calibration, text="  PID标定  ")

        self._build_import_tab()
        self._build_analysis_tab()
        self._build_sim_tab()
        self._build_calibration_tab()

    # ==================== 数据导入标签页 ====================
    def _build_import_tab(self):
        """数据导入页面"""
        # 左侧控制面板
        ctrl = ttk.LabelFrame(self.tab_import, text="数据导入", padding=10)
        ctrl.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)

        ttk.Button(ctrl, text="导入CSV/Excel文件", command=self._import_file).pack(fill=tk.X, pady=2)
        ttk.Button(ctrl, text="生成示例数据", command=self._gen_sample).pack(fill=tk.X, pady=2)
        ttk.Separator(ctrl, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=5)

        ttk.Label(ctrl, text="数据预览:").pack(anchor=tk.W)
        self.data_info_var = tk.StringVar(value="未加载数据")
        ttk.Label(ctrl, textvariable=self.data_info_var, foreground="gray").pack(anchor=tk.W)

        # 右侧图表
        plot_frame = ttk.Frame(self.tab_import)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.fig_import = Figure(figsize=(8, 5), dpi=100)
        self.ax_import = self.fig_import.add_subplot(111)
        self.canvas_import = FigureCanvasTkAgg(self.fig_import, plot_frame)
        self.canvas_import.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas_import, plot_frame)
        toolbar.update()

    def _import_file(self):
        """导入数据文件"""
        path = filedialog.askopenfilename(
            title="选择发动机数据文件",
            filetypes=[("CSV文件", "*.csv"), ("Excel文件", "*.xlsx *.xls"), ("所有文件", "*.*")]
        )
        if not path:
            return
        try:
            self.data = load_data(path)
            self.status_var.set(f"已加载: {os.path.basename(path)}")
            self.data_info_var.set(
                f"文件: {os.path.basename(path)}\n"
                f"数据点: {len(self.data)}\n"
                f"时间范围: {self.data['time'].min():.1f} ~ {self.data['time'].max():.1f} s\n"
                f"转速范围: {self.data['speed'].min():.0f} ~ {self.data['speed'].max():.0f} rpm\n"
                f"列: {', '.join(self.data.columns)}"
            )
            self._plot_import_data()
        except Exception as e:
            messagebox.showerror("导入失败", str(e))

    def _gen_sample(self):
        """生成示例数据"""
        path = generate_sample_data(os.path.join(os.path.dirname(self.cal_path), "sample_data.csv"))
        self.data = load_data(path)
        self.status_var.set("已生成示例数据")
        self.data_info_var.set(
            f"文件: sample_data.csv\n"
            f"数据点: {len(self.data)}\n"
            f"工况: 0→150→220→300 kW\n"
            f"时间: 0~80 s"
        )
        self._plot_import_data()

    def _plot_import_data(self):
        """绘制导入的数据"""
        self.ax_import.clear()
        df = self.data

        ax1 = self.ax_import
        ax2 = ax1.twinx()

        ax1.plot(df["time"], df["speed"], "b-", linewidth=0.8, label="转速(rpm)")
        if "load" in df.columns and df["load"].notna().any():
            ax2.plot(df["time"], df["load"], "r-", linewidth=0.8, alpha=0.7, label="负荷(kW)")

        ax1.set_xlabel("时间 (s)")
        ax1.set_ylabel("转速 (rpm)", color="b")
        ax2.set_ylabel("负荷 (kW)", color="r")
        ax1.set_title("发动机数据预览")
        ax1.grid(True, alpha=0.3)

        # 合并图例
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

        self.fig_import.tight_layout()
        self.canvas_import.draw()

    # ==================== 调速分析标签页 ====================
    def _build_analysis_tab(self):
        """调速分析页面"""
        # 控制面板
        ctrl = ttk.LabelFrame(self.tab_analysis, text="分析控制", padding=10)
        ctrl.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)

        ttk.Button(ctrl, text="运行调速分析", command=self._run_analysis).pack(fill=tk.X, pady=2)
        ttk.Separator(ctrl, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=5)

        ttk.Label(ctrl, text="分析结果:").pack(anchor=tk.W)
        self.analysis_text = scrolledtext.ScrolledText(ctrl, width=40, height=20,
                                                        font=("Consolas", 9))
        self.analysis_text.pack(fill=tk.BOTH, expand=True, pady=2)

        ttk.Label(ctrl, text="调整建议:").pack(anchor=tk.W, pady=(5, 0))
        self.suggestion_text = scrolledtext.ScrolledText(ctrl, width=40, height=10,
                                                          font=("Microsoft YaHei", 9))
        self.suggestion_text.pack(fill=tk.BOTH, expand=True, pady=2)

        # 右侧图表
        plot_frame = ttk.Frame(self.tab_analysis)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.fig_analysis = Figure(figsize=(8, 6), dpi=100)
        self.ax_analysis_speed = self.fig_analysis.add_subplot(211)
        self.ax_analysis_load = self.fig_analysis.add_subplot(212)
        self.canvas_analysis = FigureCanvasTkAgg(self.fig_analysis, plot_frame)
        self.canvas_analysis.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas_analysis, plot_frame)
        toolbar.update()

    def _run_analysis(self):
        """运行调速性能分析"""
        if self.data is None:
            messagebox.showwarning("提示", "请先导入数据或生成示例数据")
            return

        df = self.data
        if "load" not in df.columns or df["load"].isna().all():
            messagebox.showwarning("提示", "数据中没有负荷列，无法分析")
            return

        analyzer = SpeedAnalyzer(rated_speed=1500.0)
        self.analysis_result = analyzer.analyze(
            df["time"].values, df["speed"].values, df["load"].values
        )

        # 显示结果
        self.analysis_text.delete("1.0", tk.END)
        self.analysis_text.insert(tk.END, "===== 调速性能分析结果 =====\n\n")
        self.analysis_text.insert(tk.END, self.analysis_result["summary"] + "\n\n")

        for i, evt in enumerate(self.analysis_result["events"], 1):
            self.analysis_text.insert(tk.END, f"--- 事件{i}: {evt['event_type']} ---\n")
            self.analysis_text.insert(tk.END, f"  发生时间: {evt['time']} s\n")
            self.analysis_text.insert(tk.END, f"  负荷变化: {evt['from_load']} → {evt['to_load']} kW\n")
            self.analysis_text.insert(tk.END, f"  {evt['extremum_label']}: {evt['extremum']} rpm\n")
            self.analysis_text.insert(tk.END, f"  最大偏差: {evt['max_speed_deviation']} rpm\n")
            self.analysis_text.insert(tk.END, f"  频率偏差: {evt['freq_deviation_hz']} Hz\n")
            self.analysis_text.insert(tk.END, f"  恢复时间: {evt['recovery_time']} s\n")
            self.analysis_text.insert(tk.END, f"  稳态波动: {evt['steady_std']} rpm\n")
            self.analysis_text.insert(tk.END, f"  振荡次数: {evt['oscillation_count']}\n\n")

        # 显示建议
        self.suggestion_text.delete("1.0", tk.END)
        self.suggestion_text.insert(tk.END, "===== PID 参数调整建议 =====\n\n")
        for sug in self.analysis_result["suggestions"]:
            self.suggestion_text.insert(tk.END, f"【{sug['event']}】\n")
            for s in sug["suggestions"]:
                self.suggestion_text.insert(tk.END, f"  • {s}\n")
            self.suggestion_text.insert(tk.END, "\n")

        # 绘图
        self._plot_analysis()
        self.status_var.set("调速分析完成")

    def _plot_analysis(self):
        """绘制分析图表"""
        df = self.data
        result = self.analysis_result

        # 转速曲线
        ax1 = self.ax_analysis_speed
        ax1.clear()
        ax1.plot(df["time"], df["speed"], "b-", linewidth=0.8, label="实际转速")
        ax1.axhline(y=1500, color="g", linestyle="--", alpha=0.5, label="额定转速")
        ax1.axhline(y=1500 * 1.02, color="r", linestyle=":", alpha=0.3, label="±2%范围")
        ax1.axhline(y=1500 * 0.98, color="r", linestyle=":", alpha=0.3)

        # 标注事件
        for evt in result["events"]:
            ax1.axvline(x=evt["time"], color="orange", linestyle="--", alpha=0.5)
            ax1.annotate(f"{evt['event_type']}\n{evt['from_load']}→{evt['to_load']}",
                         xy=(evt["time"], df["speed"].max()),
                         fontsize=7, color="orange",
                         xytext=(5, -10), textcoords="offset points")

        ax1.set_ylabel("转速 (rpm)")
        ax1.set_title("调速性能分析")
        ax1.legend(loc="lower right", fontsize=8)
        ax1.grid(True, alpha=0.3)

        # 负荷曲线
        ax2 = self.ax_analysis_load
        ax2.clear()
        ax2.plot(df["time"], df["load"], "r-", linewidth=0.8, label="负荷")
        ax2.set_xlabel("时间 (s)")
        ax2.set_ylabel("负荷 (kW)")
        ax2.legend(loc="upper left", fontsize=8)
        ax2.grid(True, alpha=0.3)

        self.fig_analysis.tight_layout()
        self.canvas_analysis.draw()

    # ==================== 仿真模拟标签页 ====================
    def _build_sim_tab(self):
        """仿真模拟页面"""
        # 控制面板
        ctrl = ttk.LabelFrame(self.tab_sim, text="仿真设置", padding=10)
        ctrl.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)

        ttk.Label(ctrl, text="负荷阶跃序列:").pack(anchor=tk.W)
        ttk.Label(ctrl, text="(每行: 时间,负荷 如: 10,150)", font=("Consolas", 8)).pack(anchor=tk.W)

        self.load_steps_text = tk.Text(ctrl, width=25, height=8, font=("Consolas", 10))
        self.load_steps_text.insert("1.0", "0,0\n10,150\n30,220\n50,300")
        self.load_steps_text.pack(fill=tk.X, pady=2)

        ttk.Button(ctrl, text="运行仿真", command=self._run_sim).pack(fill=tk.X, pady=5)
        ttk.Button(ctrl, text="与导入数据对比", command=self._sim_compare).pack(fill=tk.X, pady=2)
        ttk.Separator(ctrl, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=5)

        ttk.Label(ctrl, text="仿真信息:").pack(anchor=tk.W)
        self.sim_info_var = tk.StringVar(value="未运行仿真")
        ttk.Label(ctrl, textvariable=self.sim_info_var, foreground="gray").pack(anchor=tk.W)

        # 右侧图表
        plot_frame = ttk.Frame(self.tab_sim)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.fig_sim = Figure(figsize=(8, 6), dpi=100)
        self.ax_sim_speed = self.fig_sim.add_subplot(211)
        self.ax_sim_area = self.fig_sim.add_subplot(212)
        self.canvas_sim = FigureCanvasTkAgg(self.fig_sim, plot_frame)
        self.canvas_sim.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas_sim, plot_frame)
        toolbar.update()

    def _parse_load_steps(self):
        """解析负荷阶跃输入"""
        text = self.load_steps_text.get("1.0", tk.END).strip()
        steps = []
        for line in text.split("\n"):
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) >= 2:
                steps.append((float(parts[0]), float(parts[1])))
        return steps

    def _run_sim(self):
        """运行仿真"""
        steps = self._parse_load_steps()
        if not steps:
            messagebox.showwarning("提示", "请输入负荷阶跃序列")
            return

        try:
            self.sim_result = run_simulation(self.cal_path, steps)
            self.sim_info_var.set(
                f"仿真完成\n"
                f"时间范围: {self.sim_result['time'][0]:.1f} ~ {self.sim_result['time'][-1]:.1f} s\n"
                f"数据点: {len(self.sim_result['time'])}"
            )
            self._plot_sim()
            self.status_var.set("仿真完成")
        except Exception as e:
            messagebox.showerror("仿真失败", str(e))

    def _sim_compare(self):
        """仿真与导入数据对比"""
        if self.sim_result is None:
            messagebox.showwarning("提示", "请先运行仿真")
            return
        if self.data is None:
            messagebox.showwarning("提示", "请先导入数据")
            return

        self._plot_sim(compare=True)

    def _plot_sim(self, compare=False):
        """绘制仿真结果"""
        res = self.sim_result
        ax1 = self.ax_sim_speed
        ax1.clear()

        ax1.plot(res["time"], res["speed"], "b-", linewidth=0.8, label="仿真转速")
        ax1.axhline(y=1500, color="g", linestyle="--", alpha=0.5, label="额定转速")

        if compare and self.data is not None:
            ax1.plot(self.data["time"], self.data["speed"], "r-",
                     linewidth=0.8, alpha=0.7, label="实际数据")

        ax1.set_ylabel("转速 (rpm)")
        ax1.set_title("仿真结果" + (" (与实际数据对比)" if compare else ""))
        ax1.legend(loc="lower right", fontsize=8)
        ax1.grid(True, alpha=0.3)

        # 区域切换图
        ax2 = self.ax_sim_area
        ax2.clear()

        area_numeric = []
        area_map = {"area0": 0, "area1": 1, "area2": 2, "area3": 3, "area4": 4}
        for a in res["area"]:
            area_numeric.append(area_map.get(a, 0))

        if len(area_numeric) > 0:
            area_time = res["time"][:len(area_numeric)]
            ax2.fill_between(area_time, area_numeric, alpha=0.3, color="blue")
            ax2.plot(area_time, area_numeric, "b-", linewidth=0.5)
            ax2.set_yticks([0, 1, 2, 3, 4])
            ax2.set_yticklabels(["area0\n稳态", "area1\n过渡1", "area2\n过渡2",
                                  "area3\n瞬态", "area4\n高负荷"])
            ax2.set_ylabel("PID区域")
            ax2.set_xlabel("时间 (s)")
            ax2.grid(True, alpha=0.3)

            # 叠加负荷
            ax2b = ax2.twinx()
            ax2b.plot(res["time"], res["load"], "r-", linewidth=0.5, alpha=0.5, label="负荷")
            ax2b.set_ylabel("负荷 (kW)", color="r")

        self.fig_sim.tight_layout()
        self.canvas_sim.draw()

    # ==================== PID标定标签页 ====================
    def _build_calibration_tab(self):
        """PID标定参数页面"""
        # 控制面板
        ctrl = ttk.LabelFrame(self.tab_calibration, text="标定操作", padding=10)
        ctrl.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)

        ttk.Button(ctrl, text="加载标定文件", command=self._load_cal).pack(fill=tk.X, pady=2)
        ttk.Button(ctrl, text="保存标定文件", command=self._save_cal).pack(fill=tk.X, pady=2)
        ttk.Separator(ctrl, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=5)
        ttk.Button(ctrl, text="应用参数并重新仿真", command=self._apply_and_sim).pack(fill=tk.X, pady=2)
        ttk.Separator(ctrl, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=5)

        ttk.Label(ctrl, text="当前标定文件:").pack(anchor=tk.W)
        self.cal_path_var = tk.StringVar(value=self.cal_path)
        ttk.Label(ctrl, textvariable=self.cal_path_var, foreground="gray",
                  wraplength=200).pack(anchor=tk.W)

        # 右侧参数表格
        table_frame = ttk.Frame(self.tab_calibration)
        table_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        ttk.Label(table_frame, text="分区域PID参数表 (点击单元格可编辑)",
                  font=("Microsoft YaHei", 10, "bold")).pack(anchor=tk.W, pady=(0, 5))

        # 创建Treeview表格
        columns = ("area", "description", "Kp", "Ki", "Kd")
        self.cal_tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=7)
        self.cal_tree.heading("area", text="区域")
        self.cal_tree.heading("description", text="说明")
        self.cal_tree.heading("Kp", text="Kp")
        self.cal_tree.heading("Ki", text="Ki")
        self.cal_tree.heading("Kd", text="Kd")

        self.cal_tree.column("area", width=60, anchor="center")
        self.cal_tree.column("description", width=250)
        self.cal_tree.column("Kp", width=80, anchor="center")
        self.cal_tree.column("Ki", width=80, anchor="center")
        self.cal_tree.column("Kd", width=80, anchor="center")

        self.cal_tree.pack(fill=tk.BOTH, expand=True)

        # 双击编辑
        self.cal_tree.bind("<Double-1>", self._on_cal_edit)

        # 加载参数
        self._load_cal_table()

    def _load_cal_table(self):
        """加载标定参数到表格"""
        try:
            with open(self.cal_path, "r", encoding="utf-8") as f:
                cal = json.load(f)
            areas = cal.get("pid_areas", {})
        except Exception:
            areas = {}

        for item in self.cal_tree.get_children():
            self.cal_tree.delete(item)

        for name, params in areas.items():
            self.cal_tree.insert("", tk.END, iid=name, values=(
                name,
                params.get("description", ""),
                params.get("Kp", 0),
                params.get("Ki", 0),
                params.get("Kd", 0)
            ))

    def _on_cal_edit(self, event):
        """双击编辑表格单元格"""
        item = self.cal_tree.identify_row(event.y)
        column = self.cal_tree.identify_column(event.x)

        if not item or column == "#0":
            return

        col_idx = int(column.replace("#", "")) - 1
        if col_idx < 2:  # 区域名和说明不可编辑
            return

        old_value = self.cal_tree.item(item, "values")[col_idx]

        # 创建编辑框
        bbox = self.cal_tree.bbox(item, column)
        if not bbox:
            return

        entry = tk.Entry(self.cal_tree, width=10)
        entry.place(x=bbox[0], y=bbox[1], width=bbox[2], height=bbox[3])
        entry.insert(0, old_value)
        entry.focus_set()
        entry.select_range(0, tk.END)

        def save_edit(e):
            try:
                new_val = float(entry.get())
                values = list(self.cal_tree.item(item, "values"))
                values[col_idx] = new_val
                self.cal_tree.item(item, values=values)
            except ValueError:
                pass
            entry.destroy()

        entry.bind("<Return>", save_edit)
        entry.bind("<FocusOut>", save_edit)

    def _load_cal(self):
        """加载标定文件"""
        path = filedialog.askopenfilename(
            title="选择标定文件",
            filetypes=[("JSON文件", "*.json"), ("所有文件", "*.*")]
        )
        if path:
            self.cal_path = path
            self.cal_path_var.set(path)
            self._load_cal_table()
            self.status_var.set(f"已加载标定: {os.path.basename(path)}")

    def _save_cal(self):
        """保存标定参数到JSON"""
        cal_data = {}
        try:
            with open(self.cal_path, "r", encoding="utf-8") as f:
                cal_data = json.load(f)
        except Exception:
            pass

        areas = {}
        for item in self.cal_tree.get_children():
            values = self.cal_tree.item(item, "values")
            areas[values[0]] = {
                "description": values[1],
                "Kp": float(values[2]),
                "Ki": float(values[3]),
                "Kd": float(values[4])
            }

        cal_data["pid_areas"] = areas

        path = filedialog.asksaveasfilename(
            title="保存标定文件",
            defaultextension=".json",
            filetypes=[("JSON文件", "*.json")],
            initialfile="calibration.json"
        )
        if path:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(cal_data, f, ensure_ascii=False, indent=4)
            self.cal_path = path
            self.cal_path_var.set(path)
            self.status_var.set(f"标定已保存: {os.path.basename(path)}")
            messagebox.showinfo("保存成功", f"标定参数已保存到:\n{path}")

    def _apply_and_sim(self):
        """应用当前参数并重新仿真"""
        # 先保存到当前标定文件
        self._save_cal_auto()
        # 运行仿真
        self._run_sim()
        # 切换到仿真标签页
        self.notebook.select(self.tab_sim)

    def _save_cal_auto(self):
        """自动保存当前表格参数到标定文件"""
        cal_data = {}
        try:
            with open(self.cal_path, "r", encoding="utf-8") as f:
                cal_data = json.load(f)
        except Exception:
            pass

        areas = {}
        for item in self.cal_tree.get_children():
            values = self.cal_tree.item(item, "values")
            areas[values[0]] = {
                "description": values[1],
                "Kp": float(values[2]),
                "Ki": float(values[3]),
                "Kd": float(values[4])
            }

        cal_data["pid_areas"] = areas
        with open(self.cal_path, "w", encoding="utf-8") as f:
            json.dump(cal_data, f, ensure_ascii=False, indent=4)


def main():
    root = tk.Tk()
    app = EnginePIDApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
