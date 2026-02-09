import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.animation as animation
import os

# 修复 Matplotlib 负号显示问题
plt.rcParams['axes.unicode_minus'] = False

# === 传感器硬件量程配置 ===
# 定义各通道的物理量程上限，用于将数据归一化至 [-1, 1] 区间以便统一绘图。
# 格式: Limit_Value -> Range (-Limit, +Limit)
CUSTOM_LIMITS = [
    # --- Acceleration (g) ---
    0.5,   # Acc X
    2.0,   # Acc Y
    4.0,   # Acc Z (主受力轴)
    
    # --- Gyroscope (°/s) ---
    3.0,   # Gyro X
    3.0,   # Gyro Y
    6.0,   # Gyro Z
    
    # --- Velocity (mm/s) ---
    8.0,   # Vel X
    15.0,  # Vel Y
    25.0   # Vel Z
]

# === 渲染参数配置 ===
FRAME_STEP = 5        # 动画帧步长
FPS = 30              # 输出视频帧率
VIEW_WINDOW = 300     # 滑动窗口宽度 (样本点数)

def generate_oscilloscope_video(csv_path: str):
    """生成多通道传感器数据的示波器风格可视化视频.

    读取 CSV 数据，应用归一化处理，并生成包含 9 个通道 (Acc/Gyro/Vel x XYZ)
    的动态波形视频。图例采用 3x3 矩阵布局以优化空间利用率。

    Args:
        csv_path: 输入数据的 CSV 文件路径.
    """
    # === 1. 资源初始化 ===
    SAMPLING_RATE = 200 
    DURATION_SEC = VIEW_WINDOW / SAMPLING_RATE 
    
    font_path = 'SimHei.ttf'
    if os.path.exists(font_path):
        base_font = fm.FontProperties(fname=font_path, size=10)
        title_font = fm.FontProperties(fname=font_path, size=14, weight='bold')
        legend_font = fm.FontProperties(fname=font_path, size=9)
        en_font = fm.FontProperties(family='sans-serif', size=9, weight='normal')
    else:
        print("Warning: Font resource 'SimHei.ttf' not found.")
        return

    if not os.path.exists(csv_path):
        print(f"Error: File not found: {csv_path}")
        return

    # === 2. 数据加载与预处理 ===
    print("Loading and normalizing data...")
    df = pd.read_csv(csv_path).fillna(0)
    df.columns = [c.strip() for c in df.columns]

    def get_data(keywords):
        """按关键字模糊匹配列并提取 numpy 数组."""
        for col in df.columns:
            if all(k in col for k in keywords):
                return df[col].values
        return np.zeros(len(df))

    # 提取原始数据
    raw_data_list = [
        get_data(['加速度X']), get_data(['加速度Y']), get_data(['加速度Z']),
        get_data(['角速度X']), get_data(['角速度Y']), get_data(['角速度Z']),
        get_data(['X', '速度']), get_data(['Y', '速度']), get_data(['Z', '速度']),
    ]
    
    # 执行归一化 (Data Normalization)
    scaled_data_list = []
    for i in range(9):
        scaled_data_list.append(raw_data_list[i] / CUSTOM_LIMITS[i])

    # === 3. 绘图上下文构建 ===
    fig, ax = plt.subplots(figsize=(12, 7), dpi=120)
    plt.subplots_adjust(bottom=0.10, top=0.92, left=0.06, right=0.97)

    colors = [
        '#1f77b4', '#ff7f0e', '#2ca02c', 
        '#d62728', '#9467bd', '#e377c2', 
        '#17becf', '#7f7f7f', '#bcbd22'
    ]
    labels = ['Acc X', 'Acc Y', 'Acc Z', 'Gyro X', 'Gyro Y', 'Gyro Z', 'Vel X', 'Vel Y', 'Vel Z']
    styles = ['-', '-', '-', '-.', '-.', '-.', '--', '--', '--']

    lines = []
    dots = []
    
    # 初始化绘图对象：线条 (历史轨迹) + 散点 (当前值锚点)
    for i in range(9):
        lw = 1.8 if i in [2, 5, 8] else 1.0  # 强调 Z 轴
        line, = ax.plot([], [], color=colors[i], linestyle=styles[i], linewidth=lw, alpha=0.9, zorder=10, label=labels[i])
        lines.append(line)
        
        dot, = ax.plot([], [], marker='o', color=colors[i], markersize=5, zorder=11)
        dots.append(dot)

    # === 4. 图例布局优化 (3x3 Grid) ===
    # 原始句柄顺序: [AccX, AccY, AccZ, GyroX, GyroY, GyroZ, VelX, VelY, VelZ]
    # 目标视觉布局 (Row-Major):
    # Row 1: Acc X (0) | Gyro X (3) | Vel X (6)
    # Row 2: Acc Y (1) | Gyro Y (4) | Vel Y (7)
    # Row 3: Acc Z (2) | Gyro Z (5) | Vel Z (8)
    target_indices = [0, 3, 6,  1, 4, 7,  2, 5, 8]
    
    handles, labels_txt = ax.get_legend_handles_labels()
    reordered_handles = [handles[i] for i in target_indices]
    reordered_labels = [labels_txt[i] for i in target_indices]
    
    ax.legend(
        reordered_handles, reordered_labels,
        loc='upper right',
        bbox_to_anchor=(1.0, 1.0),
        ncol=3,
        prop=en_font,
        frameon=True,
        fancybox=False,      # 工业风格直角边框
        edgecolor='black',
        framealpha=0.9,
        columnspacing=1.5,
        labelspacing=0.3
    )

    # === 5. 坐标轴渲染 ===
    
    # 背景装饰：安全区域色带与阈值线
    ax.axhspan(-1, 1, facecolor='#f2f2f2', alpha=0.6, zorder=0)
    ax.axhline(y=0, color='#666666', linewidth=1.0, alpha=0.5, zorder=1)
    ax.axhline(y=1, color='#d62728', linestyle=':', linewidth=1.2, alpha=0.4, zorder=1)
    ax.axhline(y=-1, color='#d62728', linestyle=':', linewidth=1.2, alpha=0.4, zorder=1)

    # 坐标轴设定
    x_relative = np.linspace(-DURATION_SEC, 0, VIEW_WINDOW)
    ax.set_xlim(-DURATION_SEC, 0)
    ax.set_xlabel('相对时间（秒）', fontproperties=base_font)

    ax.set_ylim(-1.3, 1.3)
    ax.set_yticks([-1, 0, 1])
    ax.set_yticklabels(['Limit-', '0', 'Limit+'], fontproperties=en_font, fontsize=8)
    ax.set_ylabel('信号强度（比例）', fontproperties=base_font)

    # 样式微调
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
        spine.set_color('black')

    ax.grid(True, which='major', linestyle=':', linewidth=0.5, color='#cccccc', alpha=0.5)
    ax.set_title('传感器实时监控终端', fontproperties=title_font, pad=10)

    # === 6. 动画回调逻辑 ===
    def update(frame_idx):
        """更新每一帧的绘图数据 (Sliding Window)."""
        if frame_idx < VIEW_WINDOW:
            s, e = 0, frame_idx
            current_len = e - s
            if current_len == 0: return lines + dots
            current_x = x_relative[-current_len:]
        else:
            s = frame_idx - VIEW_WINDOW
            e = frame_idx
            current_x = x_relative

        for i in range(9):
            y_scaled = scaled_data_list[i][s:e]
            lines[i].set_data(current_x, y_scaled)
            
            if len(y_scaled) > 0:
                dots[i].set_data([current_x[-1]], [y_scaled[-1]])
            
        return lines + dots

    # === 7. 渲染与导出 ===
    print(f"Rendering oscilloscope video (3x3 Legend Layout)...")
    frames_idx = range(10, len(df), FRAME_STEP)
    ani = animation.FuncAnimation(fig, update, frames=frames_idx, interval=30, blit=False)

    output_file = 'rail_oscilloscope_clean.mp4'
    try:
        # 使用 FFmpeg 后端保证高压缩率和兼容性
        writer = animation.FFMpegWriter(fps=FPS, metadata=dict(artist='MyGem'), bitrate=5000)
        ani.save(output_file, writer=writer)
        print(f"Video successfully saved: {output_file}")
    except Exception as e:
        print(f"Rendering failed: {e}")

if __name__ == "__main__":
    # 覆盖默认配置（可选）
    CUSTOM_LIMITS = [0.5, 2.0, 4.0, 3.0, 3.0, 6.0, 8.0, 15.0, 25.0]
    CSV_FILE = "optimized_rail_data.csv"
    generate_oscilloscope_video(CSV_FILE)
