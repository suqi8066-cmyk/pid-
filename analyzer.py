import numpy as np
import pandas as pd


class SpeedAnalyzer:
    """调速性能分析器"""

    def __init__(self, rated_speed=1500.0, steady_band=0.02):
        """
        Args:
            rated_speed: 额定转速 (rpm)
            steady_band: 稳态判定范围 (相对额定转速的比例，如0.02=±2%)
        """
        self.rated_speed = rated_speed
        self.steady_band = steady_band
        self.steady_rpm = rated_speed * steady_band

    def detect_load_events(self, time_arr, load_arr):
        """检测负荷阶跃事件

        Returns:
            list of dict: [{"start_idx", "time", "from_load", "to_load", "type"}, ...]
        """
        events = []
        load_diff = np.diff(load_arr)

        i = 0
        while i < len(load_diff):
            if abs(load_diff[i]) > 1.0:  # 负荷变化超过1kW视为事件
                from_load = load_arr[i]
                to_load = load_arr[i + 1]
                # 找到阶跃结束位置（可能有多步变化）
                j = i + 1
                while j < len(load_diff) - 1 and abs(load_diff[j]) > 1.0:
                    j += 1
                to_load = load_arr[j + 1]

                event_type = "突加负荷" if to_load > from_load else "突卸负荷"
                events.append({
                    "start_idx": i,
                    "time": time_arr[i],
                    "from_load": round(from_load, 1),
                    "to_load": round(to_load, 1),
                    "type": event_type
                })
                i = j + 1
            else:
                i += 1

        return events

    def analyze_event(self, time_arr, speed_arr, load_arr, event, analysis_window=15.0):
        """分析单个负荷事件的调速性能

        Args:
            time_arr, speed_arr, load_arr: 时间序列数据
            event: 事件字典
            analysis_window: 分析窗口 (秒)，事件后多少秒内分析

        Returns:
            dict: 分析结果
        """
        start_idx = event["start_idx"]
        start_time = event["time"]
        end_time = start_time + analysis_window

        # 提取分析窗口内的数据
        mask = (time_arr >= start_time) & (time_arr <= end_time)
        win_time = time_arr[mask]
        win_speed = speed_arr[mask]

        if len(win_speed) < 2:
            return None

        is_load_up = event["to_load"] > event["from_load"]

        if is_load_up:
            # 突加负荷：找最大掉速
            min_speed = np.min(win_speed)
            max_drop = self.rated_speed - min_speed
            extremum = min_speed
            extremum_label = "最低转速"
            overshoot = 0
        else:
            # 突卸负荷：找最大超速
            max_speed = np.max(win_speed)
            max_rise = max_speed - self.rated_speed
            extremum = max_speed
            extremum_label = "最高转速"
            overshoot = max_rise

        # 找到极值点索引
        if is_load_up:
            extremum_idx = np.argmin(win_speed)
        else:
            extremum_idx = np.argmax(win_speed)

        # 恢复时间：从极值点回到±稳态范围的时间
        recovery_time = None
        for k in range(extremum_idx, len(win_speed)):
            if abs(win_speed[k] - self.rated_speed) <= self.steady_rpm:
                recovery_time = win_time[k] - start_time
                break

        # 稳态波动：事件后最后5秒的标准差
        steady_window = 5.0
        steady_mask = win_time >= (end_time - steady_window)
        steady_speed = win_speed[steady_mask]
        steady_std = np.std(steady_speed) if len(steady_speed) > 0 else 0

        # 振荡次数：过零偏差的次数
        deviation = win_speed - self.rated_speed
        zero_crossings = 0
        for k in range(1, len(deviation)):
            if deviation[k - 1] * deviation[k] < 0:
                zero_crossings += 1

        # 频率偏差 (假设转速→频率: 1500rpm=50Hz)
        freq_drop = max_drop * (50.0 / self.rated_speed) if is_load_up else 0

        return {
            "event_type": event["type"],
            "time": event["time"],
            "from_load": event["from_load"],
            "to_load": event["to_load"],
            "extremum": round(extremum, 1),
            "extremum_label": extremum_label,
            "max_speed_deviation": round(abs(max_drop if is_load_up else max_rise), 1),
            "freq_deviation_hz": round(freq_drop, 2) if is_load_up else round(max_rise * 50.0 / self.rated_speed, 2),
            "recovery_time": round(recovery_time, 2) if recovery_time is not None else ">15s",
            "steady_std": round(steady_std, 2),
            "oscillation_count": zero_crossings,
            "overshoot": round(overshoot, 1) if not is_load_up else round(max_drop, 1)
        }

    def analyze(self, time_arr, speed_arr, load_arr):
        """完整调速性能分析

        Returns:
            dict: {
                "events": [分析结果列表],
                "summary": 综合评价,
                "suggestions": 调整建议列表
            }
        """
        events = self.detect_load_events(time_arr, load_arr)
        results = []

        for event in events:
            result = self.analyze_event(time_arr, speed_arr, load_arr, event)
            if result:
                results.append(result)

        # 综合评价
        summary = self._build_summary(results)
        suggestions = self._build_suggestions(results)

        return {
            "events": results,
            "summary": summary,
            "suggestions": suggestions
        }

    def _build_summary(self, results):
        """综合性能评价"""
        if not results:
            return "无有效数据"

        max_dev = max(r["max_speed_deviation"] for r in results)
        max_freq_dev = max(r["freq_deviation_hz"] for r in results)
        recovery_times = [r["recovery_time"] for r in results if isinstance(r["recovery_time"], (int, float))]
        max_recovery = max(recovery_times) if recovery_times else 0
        max_std = max(r["steady_std"] for r in results)

        lines = [
            f"最大转速偏差: {max_dev} rpm",
            f"最大频率偏差: {max_freq_dev} Hz",
            f"最长恢复时间: {max_recovery} s" if max_recovery > 0 else "恢复时间: >15s (未恢复)",
            f"最大稳态波动: {max_std} rpm (标准差)",
            ""
        ]

        # 评级
        if max_freq_dev <= 0.5 and max_recovery <= 3:
            lines.append("综合评级: 优秀 (GB/T 2820 一类)")
        elif max_freq_dev <= 1.0 and max_recovery <= 5:
            lines.append("综合评级: 良好 (GB/T 2820 二类)")
        elif max_freq_dev <= 2.0 and max_recovery <= 10:
            lines.append("综合评级: 合格 (GB/T 2820 三类)")
        else:
            lines.append("综合评级: 不合格 (需调整)")

        return "\n".join(lines)

    def _build_suggestions(self, results):
        """生成PID调整建议"""
        suggestions = []

        for r in results:
            event_sug = []
            label = f"{r['event_type']} {r['from_load']}→{r['to_load']}kW"

            # 掉速深/恢复慢 → area3 Kp不够
            if r["max_speed_deviation"] > 30:
                event_sug.append("掉速过深: 建议增大 area3 的 Kp (瞬态响应不足)")

            # 频率偏差大
            if r["freq_deviation_hz"] > 1.5:
                event_sug.append("频率偏差超标: 建议增大 area3 的 Kp，同时检查增压器响应")

            # 恢复时间长
            if isinstance(r["recovery_time"], (int, float)) and r["recovery_time"] > 8:
                event_sug.append("恢复时间过长: 建议增大 area3 的 Kp 或 area0 的 Ki")

            # 振荡次数多
            if r["oscillation_count"] > 6:
                event_sug.append("振荡过多: 建议降低 area3 的 Ki，增大 Kd")

            # 稳态波动大
            if r["steady_std"] > 3:
                event_sug.append("稳态波动大: 建议降低 area0 的 Kp 和 Ki")

            # 超调大
            if r["overshoot"] > 20:
                event_sug.append("超调量大: 建议增大 area3 的 Kd，或降低 Kp")

            if event_sug:
                suggestions.append({"event": label, "suggestions": event_sug})
            else:
                suggestions.append({"event": label, "suggestions": ["性能良好，无需调整"]})

        return suggestions
