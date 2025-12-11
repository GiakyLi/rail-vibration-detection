# make_video_rolling.py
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
    freq_z = df['Z振动频率(Hz/s)'].values
    freq_x = df['X振动频率(Hz/s)'].values
    freq_y = df['Y振动频率(Hz/s)'].values
    
    full_prob = all_probs
    
    # 动态对象初始化
    line_freq_x, = ax1.plot([], [], color='#ff7f0e', linewidth=1.0, alpha=0.6, label='X轴频率')
    line_freq_y, = ax1.plot([], [], color='#2ca02c', linewidth=1.0, alpha=0.6, label='Y轴频率')
    line_freq_z, = ax1.plot([], [], color='#1f77b4', linewidth=1.8, label='Z轴频率')
    
    line_prob, = ax2.plot([], [], color='#d62728', linewidth=2, label='AI置信度')
    
    # 报警阈值线
    ax2.axhline(y=THRESHOLD, color='gray', linestyle='--', alpha=0.5)
    
    # 动态文本
    status_text = ax2.text(0.65, 1.02, '', transform=ax2.transAxes, fontproperties=status_font, va='bottom')
    
    # 样式设置
    ax1.set_title('实时传感器波形', fontproperties=title_font)
    ax1.set_ylabel('振动频率 (Hz)', fontproperties=my_font) 
    ax1.grid(True, alpha=0.3)
    
    all_freq = np.concatenate([freq_x, freq_y, freq_z])
    max_freq = np.max(all_freq)
    ax1.set_ylim(-1, max_freq + 5)
    ax1.legend(loc='upper right', prop=my_font, ncol=3)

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
        
        line_freq_x.set_data(cx, freq_x[s:e])
        line_freq_y.set_data(cx, freq_y[s:e])
        line_freq_z.set_data(cx, freq_z[s:e])
        
        line_prob.set_data(cx, full_prob[s:e])
        
        ax1.set_xlim(left_bound, right_bound)
        ax2.set_xlim(left_bound, right_bound)
        
        current_val = full_prob[frame_idx] if frame_idx < len(full_prob) else 0
        
        if current_val > THRESHOLD:
            status_text.set_text("状态：行人入侵报警！")
            status_text.set_color('red')
            ax2.set_facecolor('#ffeeee') 
        else:
            status_text.set_text("状态：正常监控中")
            status_text.set_color('green')
            ax2.set_facecolor('white')
        
        return line_freq_z, line_freq_x, line_freq_y, line_prob, status_text

    frames_idx = range(10, len(df), FRAME_STEP)
    
    ani = animation.FuncAnimation(fig, update, frames=frames_idx, 
                                  interval=30, blit=False)
    
    # 保存
    output_video = './data/output/demo_video_rolling.mp4'

    try:
        writer = animation.FFMpegWriter(fps=FPS, metadata=dict(artist='RailMonitor'), bitrate=2500)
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