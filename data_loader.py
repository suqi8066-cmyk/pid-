import pandas as pd
import numpy as np
import os


# 列名自动识别映射
COLUMN_ALIASES = {
    "time": ["时间", "time", "Time", "TIME", "t", "T", "timestamp", "时间(s)", "time_s", "时间_s"],
    "speed": ["转速", "speed", "Speed", "rpm", "RPM", "n", "N", "转速(rpm)", "engine_speed", "实际转速", "speed_rpm"],
    "torque": ["扭矩", "torque", "Torque", "TQ", "tq", "扭矩(Nm)", "torque_nm", "engine_torque"],
    "power": ["功率", "power", "Power", "P", "p", "功率(kW)", "power_kw", "kW", "KW", "负荷"],
    "load": ["负荷", "load", "Load", "LOAD", "load_kw", "负荷(kW)", "目标负荷", "target_load", "power_setpoint"]
}


def auto_rename_columns(df):
    """自动识别并标准化列名"""
    col_map = {}
    for standard_name, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in df.columns:
                col_map[alias] = standard_name
                break
    return df.rename(columns=col_map)


def load_csv(filepath):
    """加载CSV文件"""
    encodings = ["utf-8", "gbk", "gb2312", "latin1"]
    for enc in encodings:
        try:
            df = pd.read_csv(filepath, encoding=enc)
            break
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    else:
        raise ValueError(f"无法读取CSV文件: {filepath}")

    df = auto_rename_columns(df)
    df = df.dropna(how="all")
    return df


def load_excel(filepath):
    """加载Excel文件(xlsx/xls)"""
    df = pd.read_excel(filepath, engine="openpyxl" if filepath.endswith("xlsx") else "xlrd")
    df = auto_rename_columns(df)
    df = df.dropna(how="all")
    return df


def load_data(filepath):
    """通用数据加载，自动判断格式

    Returns:
        DataFrame with standardized columns: time, speed, torque, power, load
    """
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".csv":
        df = load_csv(filepath)
    elif ext in (".xlsx", ".xls"):
        df = load_excel(filepath)
    else:
        # 尝试CSV
        df = load_csv(filepath)

    # 确保至少有时间和转速列
    if "time" not in df.columns:
        raise ValueError("未找到时间列，请检查列名是否包含: 时间/time/Time")
    if "speed" not in df.columns:
        raise ValueError("未找到转速列，请检查列名是否包含: 转速/speed/rpm")

    # 补充缺失列
    for col in ["torque", "power", "load"]:
        if col not in df.columns:
            df[col] = np.nan

    # 排序
    df = df.sort_values("time").reset_index(drop=True)

    return df


def generate_sample_data(output_path="sample_data.csv"):
    """生成示例数据：0→150→220→300 kW 突加负荷"""
    np.random.seed(42)
    dt = 0.01
    total_time = 80
    n_points = int(total_time / dt)
    rated_speed = 1500.0

    time_arr = np.arange(0, total_time, dt)
    load_arr = np.zeros(n_points)
    load_arr[time_arr >= 0] = 0
    load_arr[time_arr >= 10] = 150
    load_arr[time_arr >= 30] = 220
    load_arr[time_arr >= 50] = 300

    # 简化仿真：一阶响应
    speed = np.zeros(n_points)
    speed[0] = rated_speed
    tau = 0.8  # 响应时间常数

    for i in range(1, n_points):
        load_effect = load_arr[i] / 300.0 * 80  # 负荷导致的最大掉速约80rpm
        target_speed = rated_speed - load_effect
        speed[i] = speed[i - 1] + (target_speed - speed[i - 1]) / tau * dt
        speed[i] += np.random.normal(0, 0.5)

    torque = load_arr * 1.0 + np.random.normal(0, 0.5, n_points)
    power = load_arr + np.random.normal(0, 0.2, n_points)

    df = pd.DataFrame({
        "time": np.round(time_arr, 2),
        "speed": np.round(speed, 1),
        "torque": np.round(torque, 1),
        "power": np.round(power, 1),
        "load": load_arr
    })

    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path
