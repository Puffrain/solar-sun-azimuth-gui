import tkinter as tk
from tkinter import messagebox, filedialog, ttk
from datetime import datetime
import os

import numpy as np
import pytz
import pandas as pd
import pvlib
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

# ========== 中文字体设置（自动检测） ==========
font_path = r"C:\Windows\Fonts\msyh.ttc"  # 微软雅黑
if os.path.exists(font_path):
    CH_FONT = FontProperties(fname=font_path)
else:
    CH_FONT = None  # 用默认字体（不支持中文的话标题会变成方块，但不影响计算）

# 最近一次计算结果（用于保存 TXT 和图像）
last_times = None
last_elevation = None
last_azimuth = None
last_sensor_az_pos = None  # 探测器方位角 = 太阳方位 + Δ
last_sensor_az_neg = None  # 探测器方位角 = 太阳方位 - Δ
last_sensor_el = None
last_sensor_rel_az_mag = None

last_fig_elev = None
last_fig_azim = None


# ========== 工具函数部分 ==========

def parse_time(date_str: str, time_str: str) -> datetime:
    """
    把“日期字符串 + 时间字符串”合成一个 datetime（不带时区）
    自动把中文全角冒号“：”替换成半角“:”
    期望格式：
        date_str: YYYY-MM-DD   例如 2025-12-09
        time_str: HH:MM:SS     例如 06:00:00
    """
    date_str = date_str.strip()
    time_str = time_str.replace("：", ":").strip()

    if not date_str:
        raise ValueError("日期不能为空（格式：YYYY-MM-DD）")
    if not time_str:
        raise ValueError("时间不能为空（格式：HH:MM:SS）")

    try:
        dt = datetime.strptime(date_str + " " + time_str, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        raise ValueError("时间格式错误，请使用 YYYY-MM-DD 和 HH:MM:SS，例如 2025-12-09 / 06:00:00")

    return dt


def compute_solar_series(
    lat: float,
    lon: float,
    start_dt: datetime,
    end_dt: datetime,
    tz_str: str,
    step_minutes: float,
):
    """
    计算一段时间内的太阳高度角和方位角（只考虑经纬度 + 时间）
    返回：times（本地时间，带时区）、elevation_series、azimuth_series
    """
    # 设置时区
    try:
        tz = pytz.timezone(tz_str)
    except Exception:
        raise ValueError(f"无法识别时区：{tz_str}")

    # 把 naive datetime 视为本地时间并加上时区
    start_local = tz.localize(start_dt)
    end_local = tz.localize(end_dt)

    if end_local < start_local:
        raise ValueError("结束时间必须晚于或等于开始时间")

    if step_minutes <= 0:
        raise ValueError("时间步长必须为正数（分钟）")

    # 如果是“单点时间”（开始 = 结束），只生成一个时间点
    if end_local == start_local:
        times = pd.DatetimeIndex([start_local])
    else:
        times = pd.date_range(start=start_local, end=end_local, freq=f"{int(step_minutes)}min")

    # 调用 pvlib 计算太阳位置（不传 altitude，默认海平面）
    solpos = pvlib.solarposition.get_solarposition(
        time=times,
        latitude=lat,
        longitude=lon,
    )

    # 使用几何高度角和方位角
    elevation = solpos["elevation"]
    azimuth = solpos["azimuth"]

    return times, elevation, azimuth


def compute_sensor_azimuths(
    azimuth_deg: pd.Series,
    sensor_rel_az_mag_deg: float,
):
    """
    根据太阳方位角和“探测器水平方向与太阳夹角绝对值”计算：
        - 探测器方位角 (+Δ)： sensor_az_pos = azimuth + Δ
        - 探测器方位角 (-Δ)： sensor_az_neg = azimuth - Δ
    结果都归一化到 [0, 360) 度。
    """
    az = azimuth_deg.to_numpy()
    delta = sensor_rel_az_mag_deg

    sensor_az_pos = (az + delta) % 360.0
    sensor_az_neg = (az - delta) % 360.0

    sensor_az_pos_series = pd.Series(sensor_az_pos, index=azimuth_deg.index)
    sensor_az_neg_series = pd.Series(sensor_az_neg, index=azimuth_deg.index)

    return sensor_az_pos_series, sensor_az_neg_series


def plot_results(times, elevation, azimuth):
    """
    画两张图：
        1. 高度角 随时间变化
        2. 方位角 随时间变化
    返回两张图的 figure 句柄，方便之后保存
    """
    # 高度角
    fig1, ax1 = plt.subplots()
    ax1.plot(times, elevation)
    if CH_FONT:
        ax1.set_xlabel("时间", fontproperties=CH_FONT)
        ax1.set_ylabel("太阳高度角 (°)", fontproperties=CH_FONT)
        ax1.set_title("太阳高度角 随时间变化", fontproperties=CH_FONT)
    else:
        ax1.set_xlabel("Time")
        ax1.set_ylabel("Solar elevation (deg)")
        ax1.set_title("Solar elevation vs time")
    fig1.autofmt_xdate()
    fig1.tight_layout()

    # 方位角
    fig2, ax2 = plt.subplots()
    ax2.plot(times, azimuth)
    if CH_FONT:
        ax2.set_xlabel("时间", fontproperties=CH_FONT)
        ax2.set_ylabel("太阳方位角 (°)", fontproperties=CH_FONT)
        ax2.set_title("太阳方位角 随时间变化", fontproperties=CH_FONT)
    else:
        ax2.set_xlabel("Time")
        ax2.set_ylabel("Solar azimuth (deg)")
        ax2.set_title("Solar azimuth vs time")
    fig2.autofmt_xdate()
    fig2.tight_layout()

    plt.show()

    return fig1, fig2


# ========== 按钮回调函数 ==========

def on_calculate():
    """计算 +（按情况）画图 + 输出探测器方位角"""
    global last_times, last_elevation, last_azimuth
    global last_sensor_az_pos, last_sensor_az_neg
    global last_sensor_el, last_sensor_rel_az_mag
    global last_fig_elev, last_fig_azim

    try:
        # 读取输入框内容
        lat_str = entry_lat.get().strip()
        lon_str = entry_lon.get().strip()
        date_str = entry_date.get().strip()
        start_time_str = entry_start_time.get().strip()
        end_time_str = entry_end_time.get().strip()
        step_str = entry_step.get().strip()
        tz_str = combo_tz.get().strip() or "Asia/Shanghai"

        sensor_el_str = entry_sensor_el.get().strip()
        sensor_rel_az_mag_str = entry_sensor_rel_az_mag.get().strip()

        # 基本检查 + 转换
        if not lat_str or not lon_str:
            raise ValueError("纬度和经度不能为空")

        lat = float(lat_str)
        lon = float(lon_str)

        if not sensor_el_str or not sensor_rel_az_mag_str:
            raise ValueError("探测器仰角和水平夹角绝对值不能为空")

        sensor_el = float(sensor_el_str)
        sensor_rel_az_mag = float(sensor_rel_az_mag_str)

        if not step_str:
            step_minutes = 10  # 默认 10 分钟
        else:
            step_minutes = float(step_str)

        # 解析开始/结束时间（日期 + 时间）
        start_dt = parse_time(date_str, start_time_str)
        end_dt = parse_time(date_str, end_time_str)

        # 计算太阳高度角 / 方位角
        times, elevation, azimuth = compute_solar_series(
            lat, lon, start_dt, end_dt, tz_str, step_minutes
        )

        if len(times) == 0:
            raise ValueError("生成的时间序列为空，请检查时间范围和步长")

        # 根据“水平与太阳夹角绝对值”计算探测器方位角（正负两种）
        sensor_az_pos, sensor_az_neg = compute_sensor_azimuths(
            azimuth, sensor_rel_az_mag
        )

        # 保存到全局变量，方便后面导出 TXT / 保存图像
        last_times = times
        last_elevation = elevation
        last_azimuth = azimuth
        last_sensor_az_pos = sensor_az_pos
        last_sensor_az_neg = sensor_az_neg
        last_sensor_el = sensor_el
        last_sensor_rel_az_mag = sensor_rel_az_mag

        # 默认把图句柄清空（单点时不会画图）
        last_fig_elev = None
        last_fig_azim = None

        # 单点：只弹窗，不画图
        if len(times) == 1:
            t = times[0]
            elev_val = float(elevation.iloc[0])
            azi_val = float(azimuth.iloc[0])
            sensor_pos = float(sensor_az_pos.iloc[0])
            sensor_neg = float(sensor_az_neg.iloc[0])

            msg = (
                f"时间：{t.strftime('%Y-%m-%d %H:%M:%S %Z')}\n"
                f"太阳高度角：{elev_val:.3f}°\n"
                f"太阳方位角：{azi_val:.3f}°\n"
                f"探测器仰角（输入）：{sensor_el:.3f}°\n"
                f"探测器水平方向与太阳夹角绝对值：{sensor_rel_az_mag:.3f}°\n\n"
                f"[+{sensor_rel_az_mag:.1f}° 情况]\n"
                f"  探测器方位角 = 太阳方位角 + {sensor_rel_az_mag:.1f}° = {sensor_pos:.3f}°\n\n"
                f"[-{sensor_rel_az_mag:.1f}° 情况]\n"
                f"  探测器方位角 = 太阳方位角 - {sensor_rel_az_mag:.1f}° = {sensor_neg:.3f}°"
            )
            messagebox.showinfo("单点结果（探测器方位角）", msg)

        else:
            # 时间段：画出太阳高度角 & 方位角曲线
            last_fig_elev, last_fig_azim = plot_results(times, elevation, azimuth)

    except Exception as e:
        messagebox.showerror("错误", str(e))


def on_save_txt():
    """把最近一次计算结果保存为 TXT（包含探测器方位角 ±）"""
    global last_times, last_elevation, last_azimuth
    global last_sensor_az_pos, last_sensor_az_neg
    global last_sensor_el, last_sensor_rel_az_mag

    if (
        last_times is None
        or last_elevation is None
        or last_azimuth is None
        or last_sensor_az_pos is None
        or last_sensor_az_neg is None
        or last_sensor_el is None
        or last_sensor_rel_az_mag is None
    ):
        messagebox.showerror("错误", "还没有计算结果，无法保存。请先点击“计算并绘图”。")
        return

    filepath = filedialog.asksaveasfilename(
        title="保存结果为 TXT",
        defaultextension=".txt",
        filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
    )

    if not filepath:
        return  # 用户取消

    try:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(
                "index\tlocal_time\t"
                "elevation_deg\tazimuth_deg\t"
                "sensor_az_pos_deg\tsensor_az_neg_deg\t"
                "sensor_el_deg\tsensor_rel_az_mag_deg\n"
            )
            for i, (t, elev, azi, s_pos, s_neg) in enumerate(
                zip(
                    last_times,
                    last_elevation,
                    last_azimuth,
                    last_sensor_az_pos,
                    last_sensor_az_neg,
                )
            ):
                t_str = t.strftime("%Y-%m-%d %H:%M:%S %Z")
                f.write(
                    f"{i}\t{t_str}\t"
                    f"{float(elev):.6f}\t{float(azi):.6f}\t"
                    f"{float(s_pos):.6f}\t{float(s_neg):.6f}\t"
                    f"{float(last_sensor_el):.6f}\t{float(last_sensor_rel_az_mag):.6f}\n"
                )

        messagebox.showinfo("保存成功", f"结果已保存到：\n{filepath}")
    except Exception as e:
        messagebox.showerror("错误", f"保存失败：{e}")


def on_save_figs():
    """
    保存最近一次计算的两张图（高度角 / 方位角）
    支持 SVG / PDF（矢量，可无限缩放）以及 PNG
    """
    global last_fig_elev, last_fig_azim

    if last_fig_elev is None or last_fig_azim is None:
        messagebox.showerror("错误", "还没有图像可以保存，请先计算一段时间（不是单点）。")
        return

    basepath = filedialog.asksaveasfilename(
        title="选择保存文件（不含后缀）",
        defaultextension=".svg",
        filetypes=[
            ("矢量图 SVG", "*.svg"),
            ("PDF 文件", "*.pdf"),
            ("PNG 图片", "*.png"),
            ("所有文件", "*.*"),
        ],
    )

    if not basepath:
        return

    root_name, ext = os.path.splitext(basepath)
    if ext == "":
        ext = ".svg"  # 默认保存 SVG 矢量图

    elev_path = f"{root_name}_elevation{ext}"
    azim_path = f"{root_name}_azimuth{ext}"

    try:
        last_fig_elev.savefig(elev_path, dpi=300)
        last_fig_azim.savefig(azim_path, dpi=300)
        messagebox.showinfo("保存成功", f"已保存：\n{elev_path}\n{azim_path}")
    except Exception as e:
        messagebox.showerror("错误", f"保存失败：{e}")


# ========== GUI 部分 ==========

root = tk.Tk()
root.title("太阳高度角 / 方位角 & 探测器方位角 计算工具")
root.resizable(False, False)  # 固定窗口大小

PADX = 8
PADY = 4

row = 0

tk.Label(root, text="纬度 (°，北纬为正)：").grid(
    row=row, column=0, sticky="e", padx=PADX, pady=PADY
)
entry_lat = tk.Entry(root, width=20)
entry_lat.grid(row=row, column=1, padx=PADX, pady=PADY)
entry_lat.insert(0, "22.5445741")  # 默认示例：深圳附近
row += 1

tk.Label(root, text="经度 (°，东经为正)：").grid(
    row=row, column=0, sticky="e", padx=PADX, pady=PADY
)
entry_lon = tk.Entry(root, width=20)
entry_lon.grid(row=row, column=1, padx=PADX, pady=PADY)
entry_lon.insert(0, "114.0545429")
row += 1

tk.Label(root, text="探测器仰角 (°)：").grid(
    row=row, column=0, sticky="e", padx=PADX, pady=PADY
)
entry_sensor_el = tk.Entry(root, width=20)
entry_sensor_el.grid(row=row, column=1, padx=PADX, pady=PADY)
entry_sensor_el.insert(0, "40")   # 默认 40°
row += 1

tk.Label(root, text="水平方向与太阳夹角绝对值 (°)：").grid(
    row=row, column=0, sticky="e", padx=PADX, pady=PADY
)
entry_sensor_rel_az_mag = tk.Entry(root, width=20)
entry_sensor_rel_az_mag.grid(row=row, column=1, padx=PADX, pady=PADY)
entry_sensor_rel_az_mag.insert(0, "135")  # 默认 135°
row += 1

tk.Label(root, text="日期 (YYYY-MM-DD)：").grid(
    row=row, column=0, sticky="e", padx=PADX, pady=PADY
)
entry_date = tk.Entry(root, width=20)
entry_date.grid(row=row, column=1, padx=PADX, pady=PADY)
entry_date.insert(0, "2025-12-09")
row += 1

tk.Label(root, text="开始时间 (HH:MM:SS)：").grid(
    row=row, column=0, sticky="e", padx=PADX, pady=PADY
)
entry_start_time = tk.Entry(root, width=20)
entry_start_time.grid(row=row, column=1, padx=PADX, pady=PADY)
entry_start_time.insert(0, "06:00:00")
row += 1

tk.Label(root, text="结束时间 (HH:MM:SS)：").grid(
    row=row, column=0, sticky="e", padx=PADX, pady=PADY
)
entry_end_time = tk.Entry(root, width=20)
entry_end_time.grid(row=row, column=1, padx=PADX, pady=PADY)
entry_end_time.insert(0, "18:00:00")
row += 1

tk.Label(root, text="时间步长 (分钟)：").grid(
    row=row, column=0, sticky="e", padx=PADX, pady=PADY
)
entry_step = tk.Entry(root, width=20)
entry_step.grid(row=row, column=1, padx=PADX, pady=PADY)
entry_step.insert(0, "10")
row += 1

tk.Label(root, text="时区：").grid(
    row=row, column=0, sticky="e", padx=PADX, pady=PADY
)

COMMON_TZS = [
    "Asia/Shanghai",
    "UTC",
    "Asia/Tokyo",
    "Europe/Berlin",
    "Europe/London",
    "America/New_York",
    "America/Los_Angeles",
]
combo_tz = ttk.Combobox(root, values=COMMON_TZS, width=18, state="readonly")
combo_tz.grid(row=row, column=1, padx=PADX, pady=PADY)
combo_tz.set("Asia/Shanghai")
row += 1

# 按钮行
btn_calc = tk.Button(root, text="计算并绘图 / 给出探测器方位角", command=on_calculate)
btn_calc.grid(row=row, column=0, pady=10, padx=PADX)

btn_save_txt = tk.Button(root, text="保存结果为 TXT", command=on_save_txt)
btn_save_txt.grid(row=row, column=1, pady=10, padx=PADX)
row += 1

btn_save_fig = tk.Button(root, text="保存图像 (SVG/PDF/PNG)", command=on_save_figs)
btn_save_fig.grid(row=row, column=0, columnspan=2, pady=5)

root.mainloop()
