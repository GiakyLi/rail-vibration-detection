import cv2
import pandas as pd
import numpy as np

# ================= 配置区域 =================
VIDEO_PATH = "人1.mp4"           # 原始视频
DATA_PATH = "human_intrusion_simulation.csv"  # 数据文件
OUTPUT_PATH = "video_mixed_human.mp4"    # 输出文件
# 窗口逻辑
WINDOW_SECONDS = 3.0    # 5秒滑动窗口
SENSOR_HZ = 100         # 采样率

# --- 布局设置：右下角一小条 ---
BOX_WIDTH = 450         # 宽度 (稍微宽一点，方便看清5秒的数据)
BOX_HEIGHT = 150        # 高度 (比较扁的条状)
MARGIN_RIGHT = 30       # 距离右边距
MARGIN_BOTTOM = 30      # 距离底边距
OPACITY = 0.5           # 背景透明度

# --- 信号放大设置 (让波动看起来很明显) ---
# 范围越小，视觉上的波动幅度越大
# limits = [
#     (-0.6, 0.6), (-0.6, 0.6), (-0.5, 2.5), # 加速度
#     (-4, 4),     (-4, 4),     (-4, 4),    # 角速度
#     (0, 15),     (0, 15),     (0, 15)     # 速度
# ]

limits = [
    (-0.5, 0.5), (-2, 2), (-4, 4), # 加速度
    (-3, 3),     (-3, 3),     (-6, 6),    # 角速度
    (-8, 8),     (-15, 15),     (-25, 25)     # 速度
]


# 颜色表 (高亮色)
colors = [
    (0, 50, 255),    (0, 255, 50),    (255, 50, 0),    # 红/绿/蓝
    (0, 200, 255),   (255, 0, 255),   (255, 255, 0),   # 黄/紫/青
    (200, 200, 200), (100, 150, 255), (150, 255, 100)  # 白/橙/亮绿
]

# ================= 1. 初始化 =================
print("读取数据中...")
df = pd.read_csv(DATA_PATH)
cols = [
    '加速度X(g)', '加速度Y(g)', '加速度Z(g)',
    '角速度X(°/s)', '角速度Y(°/s)', '角速度Z(°/s)',
    'X速度幅值(mm/s)', 'Y速度幅值(mm/s)', 'Z速度幅值(mm/s)'
]

cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width, height))

# 计算右下角坐标
box_x = width - BOX_WIDTH - MARGIN_RIGHT
box_y = height - BOX_HEIGHT - MARGIN_BOTTOM

points_per_window = int(WINDOW_SECONDS * SENSOR_HZ)

print(f"布局位置: 右下角 ({box_x}, {box_y}), 大小 {BOX_WIDTH}x{BOX_HEIGHT}")

# ================= 2. 逐帧绘制 =================

for i in range(total_frames):
    ret, frame = cap.read()
    if not ret:
        break

    # 获取数据片段
    current_time = i / fps
    end_idx = int(current_time * SENSOR_HZ)
    start_idx = max(0, end_idx - points_per_window)
    
    if end_idx <= 0:
        out.write(frame)
        continue
        
    chunk = df.iloc[start_idx:end_idx]
    
    # --- A. 绘制背景 (半透明黑盒) ---
    overlay = frame.copy()
    cv2.rectangle(overlay, (box_x, box_y), (box_x + BOX_WIDTH, box_y + BOX_HEIGHT), (0, 0, 0), -1)
    cv2.addWeighted(overlay, OPACITY, frame, 1 - OPACITY, 0, frame)
    
    # --- B. 混合绘制波形 ---
    if len(chunk) > 1:
        chunk_len = len(chunk)
        
        # 像素/点 比例
        pixel_per_point = BOX_WIDTH / points_per_window
        
        # 动态X轴: 数据未满5秒时从右向左生长
        current_w = chunk_len * pixel_per_point
        x_start = box_x + BOX_WIDTH - current_w
        
        xs = np.linspace(x_start, box_x + BOX_WIDTH, chunk_len)
        
        # 留白 (Padding)
        padding = 5
        draw_h = BOX_HEIGHT - (2 * padding)
        
        # 循环画线
        for idx, col_name in enumerate(cols):
            ys_data = chunk[col_name].values
            y_min, y_max = limits[idx]
            
            # 归一化 & 截断
            ys_norm = (ys_data - y_min) / (y_max - y_min)
            ys_norm = np.clip(ys_norm, 0, 1)
            
            # 翻转Y轴
            ys_norm = 1.0 - ys_norm
            
            # 映射到屏幕坐标
            final_ys = box_y + padding + (ys_norm * draw_h)
            
            # 构造点集
            pts = np.array([np.stack((xs, final_ys), axis=1)], dtype=np.int32)
            
            # 绘图 (线宽设为1，保证9条线重叠时不至于糊成一团)
            cv2.polylines(frame, pts, isClosed=False, color=colors[idx], thickness=1, lineType=cv2.LINE_AA)

    out.write(frame)
    if i % 30 == 0:
        print(f"进度: {i}/{total_frames}", end='\r')

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"\n生成完成: {OUTPUT_PATH}")