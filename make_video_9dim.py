# make_video_9dim.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.animation as animation
import torch
import os
import sys
from tqdm import tqdm
from rail_system_encoder import RailMonitorSystemEncoder

# 禁用负号乱码
plt.rcParams['axes.unicode_minus'] = False

# 参数配置
FRAME_STEP = 5         # 步长 (越小越流畅)
FPS = 30               # 视频帧率
THRESHOLD = 0.6        # 报警阈值
VIEW_WINDOW = 300      # 视野宽度

def generate_video(csv_path, model_path):
    font_path = 'SimHei.ttf'
    if os.path.exists(font_path):
        my_font = fm.FontProperties(fname=font_path, size=12)
        title_font = fm.FontProperties(fname=font_path, size=16, weight='bold')
        status_font = fm.FontProperties(fname=font_path, size=14, weight='bold')
    else:
        print("⚠️ 未找到 SimHei.ttf")
        my_font = None
        title_font = None
        status_font = None

    if not os.path.exists(csv_path) or not os.path.exists(model_path):
        print(f"❌ 文件未找到: {csv_path}")
        return

    # 数据准备
    print("⏳ 正在读取数据与加载模型...")
    df = pd.read_csv(csv_path, index_col=False)
    df.columns = [c.strip() for c in df.columns]

    system = RailMonitorSystemEncoder()
    system.load_model(model_path)
    window_size = system.window_size
    
    # 物理校准
    calib_len = min(20, len(df))
    R_fixed = system._get_rotation_matrix(df.iloc[:calib_len].fillna(0.0))
    
    # 预计算推理
    print("🚀 正在预计算推理...")
    all_probs = np.zeros(len(df))
    feature_cols = system.feature_columns
    for c in feature_cols:
        if c not in df.columns: df[c] = 0.0
    data_values = df[feature_cols].fillna(0.0).values
    
    batch_probs = []
    for i in range(len(df) - window_size + 1):
        window_raw = data_values[i : i + window_size]
        df_win = pd.DataFrame(window_raw, columns=feature_cols)
        df_cal = system._apply_rotation(df_win, R_fixed)
        raw = df_cal.values
        scaled = system.scaler.transform(raw)
        scaled = np.nan_to_num(scaled, nan=0.0)
        tensor = torch.FloatTensor(scaled).unsqueeze(0).to(system.device)
        with torch.no_grad():
            logits = system.model(tensor)
            prob = torch.softmax(logits, dim=1).cpu().numpy()[0][1]
            batch_probs.append(prob)
            
    all_probs[window_size-1:] = batch_probs
    
    # 调整布局间距
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9))
    plt.subplots_adjust(hspace=0.4, bottom=0.1, top=0.92)
    
    full_x = np.arange(len(df))
    
    # 数据源
    acc_x = df['加速度X(g)'].values
    acc_y = df['加速度Y(g)'].values
    acc_z = df['加速度Z(g)'].values
    disp_x = df['X位移幅值(um)'].values
    disp_y = df['Y位移幅值(um)'].values
    disp_z = df['Z位移幅值(um)'].values
    freq_x = df['X振动频率(Hz/s)'].values
    freq_y = df['Y振动频率(Hz/s)'].values
    freq_z = df['Z振动频率(Hz/s)'].values
    
    # 数据打包
    data_9dim_raw = [acc_x, acc_y, acc_z, disp_x, disp_y, disp_z, freq_x, freq_y, freq_z]
    # 数据截断
    data_9dim = [np.clip(arr, a_min=None, a_max=3000) for arr in data_9dim_raw]
    labels_9dim = ['Acc X', 'Acc Y', 'Acc Z', 'Disp X', 'Disp Y', 'Disp Z', 'Freq X', 'Freq Y', 'Freq Z']
    # 线型和透明度
    styles_9dim = ['-', '-', '-', '-.', '-.', '-.', '--', '--', '--']
    # alphas_9dim = [0.6, 0.6, 0.9, 0.6, 0.6, 0.9, 0.5, 0.5, 0.8]
    alphas_9dim = [1, 1, 1, 1, 1, 1, 1, 1, 1]
    full_prob = all_probs
    
    # 动态对象初始化
    lines_ax1 = []
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    for i in range(9):
        line, = ax1.plot([], [], color=colors[i % len(colors)], 
                         linestyle=styles_9dim[i],
                         linewidth=1.5 if i % 3 == 2 else 1.0, # Z轴稍粗
                         alpha=alphas_9dim[i], 
                         label=labels_9dim[i])
        lines_ax1.append(line)
    
    line_prob, = ax2.plot([], [], color='#d62728', linewidth=2, label='AI置信度')
    
    # 报警阈值线
    ax2.axhline(y=THRESHOLD, color='gray', linestyle='--', alpha=0.5)
    
    # 动态文本
    status_text = ax2.text(0.65, 1.02, '', transform=ax2.transAxes, fontproperties=status_font, va='bottom')
    
    # 样式设置
    ax1.set_title('实时传感器波形', fontproperties=title_font)
    ax1.set_ylabel('数值 (混合单位)', fontproperties=my_font) 
    ax1.grid(True, alpha=0.3)
    
    # 计算9维数据的最大最小值用于设置Y轴范围
    # all_data_flat = np.concatenate(data_9dim)
    # d_min, d_max = np.min(all_data_flat), np.max(all_data_flat)
    # margin = (d_max - d_min) * 0.05 if d_max != d_min else 1.0
    # ax1.set_ylim(d_min - margin, d_max + margin)
    ax1.set_ylim(0, 3000 * 1.05)
    # 图例改为3列显示
    ax1.legend(loc='upper right', prop=my_font, ncol=3, fontsize='small')

    # 下图设置
    ax2.set_title('实时模型判定', fontproperties=title_font)
    ax2.set_ylabel('异常置信度', fontproperties=my_font)
    ax2.set_ylim(0, 1.1)     
    ax2.set_xlim(0, VIEW_WINDOW)
    ax2.grid(True, alpha=0.3)

    # 更新函数
    def update(frame_idx):
        left_bound = max(0, frame_idx - VIEW_WINDOW)
        right_bound = max(VIEW_WINDOW, frame_idx)
        
        s, e = left_bound, frame_idx
        cx = full_x[s:e]
        
        for i, line in enumerate(lines_ax1):
            line.set_data(cx, data_9dim[i][s:e])
        
        line_prob.set_data(cx, full_prob[s:e])
        
        ax1.set_xlim(left_bound, right_bound)
        ax2.set_xlim(left_bound, right_bound)
        
        current_val = full_prob[frame_idx] if frame_idx < len(full_prob) else 0
        
        if current_val > THRESHOLD:
            status_text.set_text("状态：异常报警！")
            status_text.set_color('red')
            ax2.set_facecolor('#ffeeee') 
        else:
            status_text.set_text("状态：正常监控中")
            status_text.set_color('green')
            ax2.set_facecolor('white')
        
        return lines_ax1 + [line_prob, status_text]

    # 生成动画
    frames_idx = range(window_size, len(df), FRAME_STEP)
    
    ani = animation.FuncAnimation(fig, update, frames=frames_idx, 
                                  interval=30, blit=False)
    
    # 保存
    output_video = './data/output/demo_video_rolling_9dim.mp4'
    
    try:
        writer = animation.FFMpegWriter(fps=FPS, metadata=dict(artist='RailMonitor'), bitrate=4000)
        ani.save(output_video, writer=writer)
        print(f"✅ 视频生成成功: {output_video}")
    except Exception as e:
        print(f"⚠️ 保存MP4失败 ({e})")

if __name__ == "__main__":
    CSV_FILE = "./data/test_data/data_20251203_105626.csv"
    MODEL_FILE = "./model/rail_model_encoder.pkl"
    
    if hasattr(torch, 'serialization'):
        torch.serialization.add_safe_globals([pd.core.indexes.base.Index])

    generate_video(CSV_FILE, MODEL_FILE)