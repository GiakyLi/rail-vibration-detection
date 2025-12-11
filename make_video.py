# make_video.py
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

plt.rcParams['axes.unicode_minus'] = False

# 参数配置
FRAME_STEP = 10        # 加速倍率
FPS = 30               # 视频帧率
THRESHOLD = 0.6        # 报警阈值

def generate_video(csv_path, model_path):
    font_path = 'SimHei.ttf'
    if os.path.exists(font_path):
        my_font = fm.FontProperties(fname=font_path, size=12)
        title_font = fm.FontProperties(fname=font_path, size=14, weight='bold')
        big_font = fm.FontProperties(fname=font_path, size=20, weight='bold')
    else:
        print("⚠️ 未找到 SimHei.ttf")
        my_font = None
        title_font = None
        big_font = None

    if not os.path.exists(csv_path) or not os.path.exists(model_path):
        print("❌ 文件未找到！")
        return

    # 准备数据与模型
    print("⏳ 正在读取数据与加载模型...")
    df = pd.read_csv(csv_path, index_col=False)
    df.columns = [c.strip() for c in df.columns]
    
    # 解析时间
    try:
        time_str = df.iloc[:, 0].astype(str)
        time_labels = [t.split(' ')[-1] for t in time_str] 
    except:
        time_labels = [str(i) for i in df.index]

    system = RailMonitorSystemEncoder() 
    system.load_model(model_path)
    window_size = system.window_size
    
    # 物理校准
    calib_len = min(20, len(df))
    R_fixed = system._get_rotation_matrix(df.iloc[:calib_len].fillna(0.0))
    
    # 预计算
    print("🚀 正在预计算推理...")
    
    all_probs = np.zeros(len(df))
    
    feature_cols = system.feature_columns
    for c in feature_cols:
        if c not in df.columns: df[c] = 0.0
    data_values = df[feature_cols].fillna(0.0).values
    
    # 推理循环
    batch_probs = []
    for i in tqdm(range(len(df) - window_size + 1), desc="Inference"):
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
            
    # 对齐时间轴
    all_probs[window_size-1:] = batch_probs
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    
    # 准备绘图数据
    x_data = np.arange(len(df))
    y_acc = df['加速度Z(g)'].values
    y_prob = all_probs
    
    # 初始化静态背景 (灰色全貌)
    ax1.plot(x_data, y_acc, color='lightgray', linewidth=1, label='未来数据')
    ax2.plot(x_data, y_prob, color='lightgray', linewidth=1, alpha=0.0) # 下图背景留白或浅色
    
    # 动态曲线对象
    line_acc, = ax1.plot([], [], color='#1f77b4', linewidth=1.5, label='已扫描数据')
    line_prob, = ax2.plot([], [], color='#d62728', linewidth=2, label='AI置信度')
    
    # 扫描线与游标
    v_line1 = ax1.axvline(x=0, color='red', linestyle='--', alpha=0.8)
    v_line2 = ax2.axvline(x=0, color='red', linestyle='--', alpha=0.8)
    
    # 动态文本
    status_text = ax1.text(0.02, 0.9, '', transform=ax1.transAxes, fontproperties=big_font)
    time_text = ax1.text(0.85, 0.9, '', transform=ax1.transAxes, fontproperties=my_font)
    
    # 样式设置
    ax1.set_title(f'原始传感器数据流', fontproperties=title_font)
    ax1.set_ylabel('加速度 Z (g)', fontproperties=my_font)
    ax1.legend(loc='upper right', prop=my_font)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, len(df))
    ax1.set_ylim(np.min(y_acc)-0.1, np.max(y_acc)+0.1)

    ax2.set_title(f'模型实时推理', fontproperties=title_font)
    ax2.set_ylabel('异常置信度', fontproperties=my_font)
    ax2.set_xlabel('采样点序列', fontproperties=my_font)
    ax2.set_ylim(-0.1, 1.1)
    ax2.axhline(y=THRESHOLD, color='gray', linestyle='--', alpha=0.5)
    
    # 更新函数
    def update(frame_idx):
        # 数据索引
        current_x = x_data[:frame_idx]
        
        # 更新曲线数据
        line_acc.set_data(current_x, y_acc[:frame_idx])
        line_prob.set_data(current_x, y_prob[:frame_idx])
        
        # 移动扫描线
        v_line1.set_xdata([frame_idx])
        v_line2.set_xdata([frame_idx])
        
        # 更新状态文字
        current_prob = y_prob[frame_idx] if frame_idx < len(y_prob) else 0
        current_time = time_labels[frame_idx] if frame_idx < len(time_labels) else ""
        
        if current_prob > THRESHOLD:
            status_text.set_text("警告: 检测到行人入侵！")
            status_text.set_color('red')
            v_line1.set_color('red')
            v_line2.set_color('red')
        else:
            status_text.set_text("状态: 正常监控中")
            status_text.set_color('green')
            v_line1.set_color('green')
            v_line2.set_color('green')
                    
        return line_acc, line_prob, v_line1, v_line2, status_text

    # 生成动画
    frames_idx = range(0, len(df), FRAME_STEP)

    ani = animation.FuncAnimation(fig, update, frames=frames_idx, 
                                  interval=20, blit=True)

    # 保存
    output_video = './data/output/demo_video.mp4'
    
    try:
        writer = animation.FFMpegWriter(fps=FPS, metadata=dict(artist='Me'), bitrate=1800)
        ani.save(output_video, writer=writer)
        print(f"✅ 视频生成成功: {output_video}")
    except Exception as e:
        print(f"⚠️ 保存MP4失败 ({e})，尝试保存为 GIF...")
        try:
            output_gif = './data/output/demo_video.gif'
            writer = animation.PillowWriter(fps=FPS)
            ani.save(output_gif, writer=writer)
            print(f"✅ GIF生成成功: {output_gif}")
        except Exception as e2:
            print(f"❌ 视频生成失败: {e2}")

    # 静态图
    plt.savefig('./data/output/result_visualization.png', dpi=300)
    print("✅ 静态图已保存: ./data/output/result_visualization.png")

if __name__ == "__main__":
    CSV_FILE = "./data/test_data/data_20251203_105626.csv"
    MODEL_FILE = "./model/rail_model_encoder.pkl"
    
    if hasattr(torch, 'serialization'):
        torch.serialization.add_safe_globals([pd.core.indexes.base.Index])

    generate_video(CSV_FILE, MODEL_FILE)