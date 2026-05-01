import json
import numpy as np


class AreaPID:
    """分区域PID控制器"""

    def __init__(self, calibration_path="calibration.json"):
        with open(calibration_path, "r", encoding="utf-8") as f:
            self.cal = json.load(f)
        self.areas = self.cal["pid_areas"]
        self.engine = self.cal["engine"]
        self.current_area = "area0"
        self.integral = 0.0
        self.prev_error = 0.0
        self.area_history = []

    def get_area(self, error, error_change, load_kw):
        """根据转速偏差、偏差变化率和负荷判断当前区域"""
        abs_e = abs(error)
        abs_ec = abs(error_change)

        # 高负荷保护区域优先
        if load_kw >= 250 and abs_e < 20 and abs_ec < 10:
            return "area4"

        # 瞬态区域：偏差大或变化快
        a3 = self.areas["area3"]
        if abs_e > a3["e_threshold"] or abs_ec > a3["ec_threshold"]:
            return "area3"

        # 过渡区域2：中等偏差
        a2 = self.areas["area2"]
        if load_kw >= 150 and (abs_e > a2["e_threshold"] or abs_ec > a2["ec_threshold"]):
            return "area2"

        # 过渡区域1：轻度偏差
        a1 = self.areas["area1"]
        if abs_e > a1["e_threshold"] or abs_ec > a1["ec_threshold"]:
            return "area1"

        # 默认稳态区域
        return "area0"

    def compute(self, error, error_change, dt, load_kw):
        """计算PID输出

        Args:
            error: 转速偏差 (目标转速 - 实际转速)
            error_change: 偏差变化率
            dt: 时间步长 (秒)
            load_kw: 当前负荷 (kW)

        Returns:
            (output, area_name): PID输出修正量和当前区域名
        """
        new_area = self.get_area(error, error_change, load_kw)

        # 区域切换时重置积分，防止突变
        if new_area != self.current_area:
            self.integral *= 0.5
            self.current_area = new_area

        params = self.areas[self.current_area]
        Kp = params["Kp"]
        Ki = params["Ki"]
        Kd = params["Kd"]

        # 积分项（带抗饱和限制）
        self.integral += error * dt
        max_integral = self.engine["rated_speed"] / max(Ki, 0.01)
        self.integral = np.clip(self.integral, -max_integral, max_integral)

        # 微分项
        derivative = (error - self.prev_error) / max(dt, 1e-6)

        # PID输出
        output = Kp * error + Ki * self.integral + Kd * derivative

        self.prev_error = error
        self.area_history.append(self.current_area)

        return output, self.current_area

    def reset(self):
        """重置控制器状态"""
        self.integral = 0.0
        self.prev_error = 0.0
        self.current_area = "area0"
        self.area_history = []

    def update_params(self, area_name, Kp, Ki, Kd):
        """更新某区域的PID参数"""
        if area_name in self.areas:
            self.areas[area_name]["Kp"] = Kp
            self.areas[area_name]["Ki"] = Ki
            self.areas[area_name]["Kd"] = Kd

    def save_calibration(self, path=None):
        """保存标定参数到JSON"""
        if path is None:
            path = self.cal.get("_source_path", "calibration.json")
        self.cal["pid_areas"] = self.areas
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.cal, f, ensure_ascii=False, indent=4)

    def get_all_params(self):
        """获取所有区域参数"""
        result = {}
        for name, params in self.areas.items():
            result[name] = {
                "description": params.get("description", ""),
                "Kp": params["Kp"],
                "Ki": params["Ki"],
                "Kd": params["Kd"]
            }
        return result
