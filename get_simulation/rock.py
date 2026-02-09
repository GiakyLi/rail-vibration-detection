import cv2
import pandas as pd
import numpy as np
import os

# ================= 配置区域 =================
VIDEO_FILENAME = "9fffe01e0cb0c531ba902e98a54976b7.mp4" 
OUTPUT_CSV = "rockfall_human_simulation.csv"

# 视频参数 (根据你的描述固定)
FPS = 25.0              # 25帧/秒
TOTAL_FRAMES = 225      # 总帧数 225
DURATION = TOTAL_FRAMES / FPS # 9.0秒

# 传感器配置
SENSOR_HZ = 100         # 100Hz 采样率
TOTAL_SAMPLES = int(DURATION * SENSOR_HZ)
t = np.linspace(0, DURATION, TOTAL_SAMPLES)

# ================= 1. 物理事件定义 =================
# 我们定义三种核心波形生成器

def create_impact(center_time, max_g, decay_speed=50):
    """
    模拟撞击：瞬间高峰，快速衰减
    """
    # 创建一个极窄的高斯脉冲
    pulse = np.exp(-decay_speed * np.abs(t - center_time))
    # 叠加高频震荡 (撞击瞬间的高频响声)
    # 频率随机在 30-80Hz 之间
    vibration = np.sin(2 * np.pi * 50 * t) * np.random.normal(0.8, 1.2, TOTAL_SAMPLES)
    
    # 组合: 脉冲包络 * 震荡 * 幅度
    return pulse * vibration * max_g

def create_rolling(start_time, end_time, intensity):
    """
    模拟滚动：持续的摩擦噪声
    """
    # 创建时间掩码
    mask = (t >= start_time) & (t <= end_time)
    
    # 滚动是随机的杂波
    noise = np.random.normal(0, 0.3, TOTAL_SAMPLES) 
    
    # 加上一点点起伏，模拟石头不是圆的，滚动时不均匀
    wobble = np.sin(2 * np.pi * 5 * t) * 0.5 + 0.5
    
    result = np.zeros(TOTAL_SAMPLES)
    result[mask] = noise[mask] * wobble[mask] * intensity
    return result

def create_human_step(center_time, max_g):
    """
    模拟人踩踏：频率低(沉闷)，波形宽
    """
    # 衰减速度慢一点 (decay=10)，波形更胖
    pulse = np.exp(-15 * np.abs(t - center_time))
    # 频率低 (15Hz)
    vibration = np.sin(2 * np.pi * 15 * t)
    return pulse * vibration * max_g

def create_lean(start_time, end_time, offset_g):
    """
    模拟倾斜/重心偏移：极低频的偏移或压力
    """
    mask = (t >= start_time) & (t <= end_time)
    result = np.zeros(TOTAL_SAMPLES)
    # 加上一个很低频的抖动 (2Hz) 和直流偏移
    sway = np.sin(2 * np.pi * 2 * t) * 0.1
    result[mask] = offset_g + sway[mask]
    return result

# ================= 2. 构建事件剧本 =================

# 初始化三轴加速度为底噪
acc_z = np.random.normal(0, 0.02, TOTAL_SAMPLES) # Z轴底噪
acc_x = np.random.normal(0, 0.01, TOTAL_SAMPLES) 
acc_y = np.random.normal(0, 0.01, TOTAL_SAMPLES) 

print("正在合成物理事件...")

# --- 事件 1: 第一块石头 ---
# 20帧(0.8s)落地 -> 2.0g 冲击
acc_z += create_impact(center_time=20/FPS, max_g=2.0)
acc_x += create_impact(center_time=20/FPS, max_g=0.5) # X轴分量小一点

# 21-54帧(0.84s - 2.16s) 滚动 -> 强度 0.3g
acc_z += create_rolling(21/FPS, 54/FPS, intensity=0.3)
acc_y += create_rolling(21/FPS, 54/FPS, intensity=0.2) # 滚动时水平方向也有摩擦

# --- 事件 2: 第二块石头 (弹跳) ---
# 122帧(4.88s) 首次落地 -> 1.8g
acc_z += create_impact(center_time=122/FPS, max_g=1.8)

# 123-124帧(4.92s - 4.96s) 短暂滚动
acc_z += create_rolling(123/FPS, 124/FPS, intensity=0.3)

# 125-128帧 (弹起空中): 这里不做操作，保持底噪，即为"静默"

# 129帧(5.16s) 二次落地 -> 1.0g (能量减弱)
acc_z += create_impact(center_time=129/FPS, max_g=1.0)

# 130-136帧(5.2s - 5.44s) 滚动
acc_z += create_rolling(130/FPS, 136/FPS, intensity=0.2)

# --- 事件 3: 第三块石头 ---
# 164帧(6.56s) 落地 -> 2.2g
acc_z += create_impact(center_time=164/FPS, max_g=2.2)

# 165-190帧(6.6s - 7.6s) 滚动
acc_z += create_rolling(165/FPS, 190/FPS, intensity=0.4)

# --- 事件 4: 第四块石头 ---
# 208帧(8.32s) 落地 -> 1.5g
acc_z += create_impact(center_time=208/FPS, max_g=1.5)

# 209-225帧(8.36s - 9.0s) 滚动 (一直滚到视频结束)
acc_z += create_rolling(209/FPS, 225/FPS, intensity=0.3)

# --- 事件 5: 人员入侵 (与石头4重叠) ---
# 218帧(8.72s) 单脚踩踏 -> 沉闷的冲击 0.8g
# 人踩踏对Z轴影响大，且频率不同，直接叠加
acc_z += create_human_step(center_time=218/FPS, max_g=0.8)

# 219-225帧(8.76s - 9.0s) 重心倾斜 -> 导致Z轴基准线偏移，Y轴(侧向)受力
# 模拟压在铁轨上的持续力
acc_z += create_lean(219/FPS, 225/FPS, offset_g=0.2) 
acc_y += create_lean(219/FPS, 225/FPS, offset_g=0.1) 


# ================= 3. 数据封装与计算 =================

# 加重力加速度到 Z 轴
final_acc_z = acc_z + 1.0 

data = {
    '时间': t,
    '设备名称': 'ROCKFALL_DETECTOR_01',
    '视频帧索引': (t * FPS).astype(int),
    '加速度X(g)': acc_x,
    '加速度Y(g)': acc_y,
    '加速度Z(g)': final_acc_z,
}

# --- 衍生数据计算 ---

# 1. 速度幅值 (Velocity Magnitude)
# 简单的物理近似：加速度的积分或者是滑动平均的能量体现
# 人的踩踏虽然加速度G值不如石头大，但因为作用时间长，产生的能量(速度幅值)不小
acc_magnitude = np.sqrt(acc_x**2 + acc_y**2 + acc_z**2)
# 使用 rolling mean 模拟积分效果，让波形平滑
velocity = pd.Series(acc_magnitude * 15).rolling(window=10, min_periods=1).mean().fillna(0)
data['Z速度幅值(mm/s)'] = velocity.values
data['X速度幅值(mm/s)'] = velocity.values * 0.3
data['Y速度幅值(mm/s)'] = velocity.values * 0.5

# 2. 频率模拟
# 石头 = 高频 (50Hz左右), 人 = 低频 (10-20Hz)
# 我们构建一个基础频率数组
freq_array = np.zeros(TOTAL_SAMPLES) + 10 # 默认底噪频率

# 标记高频区域 (石头活动区)
rock_active = (np.abs(acc_z) > 0.1) # 只要Z轴震动大于0.1，就认为是活跃
freq_array[rock_active] = 50 + np.random.normal(0, 10, np.sum(rock_active))

# 标记低频区域 (人活动区 218帧以后)
human_start_idx = int((218/FPS) * SENSOR_HZ)
# 在人踩踏期间，频率会被强制拉低 (混合频率)
freq_array[human_start_idx:] = 20 + np.random.normal(0, 5, TOTAL_SAMPLES - human_start_idx)

data['X振动频率(Hz/s)'] = freq_array
data['Y振动频率(Hz/s)'] = freq_array
data['Z振动频率(Hz/s)'] = freq_array

# 3. 填充其他列
data['片上时间()'] = (t * 1000000).astype(int)
data['温度(℃)'] = 25.0
data['角速度X(°/s)'] = acc_x * 5 # 模拟一点微小的角度抖动
data['角速度Y(°/s)'] = acc_y * 5
data['角速度Z(°/s)'] = acc_z * 2
data['X轴振动角度(°)'] = 0
data['Y轴振动角度(°)'] = 0
data['Z轴振动角度(°)'] = 0
data['X位移幅值(um)'] = 0
data['Y位移幅值(um)'] = 0
data['Z位移幅值(um)'] = 0

# ================= 4. 保存 =================
df = pd.DataFrame(data)

# 格式化时间戳
start_dt = pd.Timestamp.now()
df['时间'] = df['时间'].apply(lambda x: (start_dt + pd.Timedelta(seconds=x)).strftime('%Y-%m-%d %H:%M:%S.%f')[:-3])

df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')

print(f"模拟完成: {OUTPUT_CSV}")
print(f"总时长: {DURATION}s, 总帧数: {TOTAL_FRAMES}")
print("事件检查点:")
print(" - [0.80s / 20帧] 石头1撞击")
print(" - [4.88s / 122帧] 石头2撞击 -> 弹起 -> [5.16s] 二次落地")
print(" - [8.72s / 218帧] 人踩踏 (叠加在石头4滚动中)")
print(" - [8.76s / 219帧] 人重心倾斜 (Z轴偏移)")