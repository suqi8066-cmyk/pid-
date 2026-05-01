import numpy as np
import json
from pid_controller import AreaPID


class EngineModel:
    """发动机简化仿真模型"""

    def __init__(self, calibration_path="calibration.json"):
        with open(calibration_path, "r", encoding="utf-8") as f:
            cal = json.load(f)
        self.engine = cal["engine"]
        self.rated_speed = self.engine["rated_speed"]  # rpm
        self.rated_power = self.engine["rated_power"]   # kW
        self.inertia = self.engine["inertia"]            # kg*m^2
        self.torque_tau = self.engine["torque_time_constant"]  # s
        self.dead_time = self.engine["dead_time"]        # s

    def simulate(self, load_steps, dt=0.01, calibration_path="calibration.json"):
        """运行仿真

        Args:
            load_steps: [(time, load_kw), ...] 负荷阶跃序列
            dt: 时间步长 (秒)
            calibration_path: 标定参数文件路径

        Returns:
            dict: {"time": [], "speed": [], "torque": [], "power": [], "load": [], "area": [], "pid_output": []}
        """
        # 确定仿真总时间
        if load_steps:
            total_time = load_steps[-1][0] + 30  # 最后一个阶跃后多仿真30秒
        else:
            total_time = 60

        n_steps = int(total_time / dt)
        pid = AreaPID(calibration_path)

        # 结果数组
        time_arr = np.zeros(n_steps)
        speed_arr = np.zeros(n_steps)
        torque_arr = np.zeros(n_steps)
        power_arr = np.zeros(n_steps)
        load_arr = np.zeros(n_steps)
        area_arr = []
        pid_out_arr = np.zeros(n_steps)

        # 初始条件
        speed_arr[0] = self.rated_speed
        current_torque = 0.0
        target_torque = 0.0
        dead_steps = int(self.dead_time / dt)

        for i in range(1, n_steps):
            time_arr[i] = i * dt

            # 当前负荷（阶跃）
            current_load = 0.0
            for step_time, step_load in load_steps:
                if time_arr[i] >= step_time:
                    current_load = step_load
            load_arr[i] = current_load

            # 转速偏差
            error = self.rated_speed - speed_arr[i - 1]
            if i >= 2:
                error_change = (speed_arr[i - 1] - speed_arr[i - 2]) / dt
            else:
                error_change = 0

            # PID计算
            pid_output, area_name = pid.compute(error, error_change, dt, current_load)
            area_arr.append(area_name)

            # 目标扭矩 = 负荷需求 + PID修正
            load_torque_frac = current_load / max(self.rated_power, 1)
            target_torque = load_torque_frac * self.rated_power * 10 + pid_output * 0.5
            target_torque = max(target_torque, 0)

            # 扭矩响应（一阶惯性 + 死区延迟）
            if i > dead_steps:
                current_torque += (target_torque - current_torque) / self.torque_tau * dt

            torque_arr[i] = current_torque

            # 发动机功率
            power_arr[i] = current_torque * speed_arr[i] / 9550.0

            # 转速变化：根据扭矩平衡
            torque_imbalance = current_torque - (current_load / max(self.rated_power, 1)) * self.rated_power * 10
            speed_change = (torque_imbalance / self.inertia) * (60.0 / (2 * np.pi)) * dt
            speed_arr[i] = speed_arr[i - 1] + speed_change

            # 转速下限保护
            speed_arr[i] = max(speed_arr[i], 0)

            pid_out_arr[i] = pid_output

        return {
            "time": time_arr,
            "speed": speed_arr,
            "torque": torque_arr,
            "power": power_arr,
            "load": load_arr,
            "area": area_arr,
            "pid_output": pid_out_arr
        }


def run_simulation(calibration_path="calibration.json", load_steps=None, dt=0.01):
    """运行一次完整仿真，返回结果字典"""
    model = EngineModel(calibration_path)
    if load_steps is None:
        with open(calibration_path, "r", encoding="utf-8") as f:
            cal = json.load(f)
        load_steps = [(s["time"], s["load"]) for s in cal.get("load_steps", [])]

    return model.simulate(load_steps, dt=dt, calibration_path=calibration_path)
