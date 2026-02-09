import cv2
import pandas as pd
import numpy as np
import os

# ================= 配置区域 =================
# 输出文件名
OUTPUT_CSV = "train_accelerating_approach.csv"

# 视频参数 (根据你的描述固定)
FPS = 25.0              # 帧率
DURATION = 10.0         # 总时长 10秒
TOTAL_FRAMES = int(DURATION * FPS) # 250帧

# 传感器配置
SENSOR_HZ = 100         # 100Hz 采样率
TOTAL_SAMPLES = int(DURATION * SENSOR_HZ)
t = np.linspace(0, DURATION, TOTAL_SAMPLES)

# ================= 1. 构建物理模型 =================

# --- A. 速度曲线 (Speed Profile) ---
# 描述：速度从慢到快，但开始不是0
# 设定：开始时是 30% 速度，结束时是 100% 速度
speed_profile = np.linspace(0.3, 1.0, TOTAL_SAMPLES)

# --- B. 距离/能量包络线 (Amplitude Envelope) ---
# 描述：从远到近，能量呈指数级上升
# 逻辑：距离越近，能量增长越快 (反比关系)

# 我们定义几个关键点的能量 (0.0 ~ 1.0)
key_times = [0.0,  5.0,  8.0,  10.0]
key_amps  = [0.1,  0.25, 0.5,  0.95] # 最后接近满格，但没爆表

# 插值生成平滑曲线
distance_envelope = np.interp(t, key_times, key_amps)

# 最终的震动强度 = 距离因素 * 速度因素
# (车速越快，撞击越猛; 距离越近，传递越强)
final_envelope = distance_envelope * speed_profile

# ================= 2. 波形生成核心 =================

def generate_wave(max_g, axis_noise=0.02):
    # 1. 底噪 (随距离拉近，底噪也会稍微变大)
    noise = np.random.normal(0, axis_noise, TOTAL_SAMPLES) * (0.5 + 0.5 * distance_envelope)
    
    # 2. 动态频率 (Doppler effect + Wheel Speed)
    # 速度越快，频率越高
    # 范围：从 15Hz (慢速隆隆声) -> 60Hz (高速啸叫声)
    current_freq = 15 + (speed_profile * 45) 
    
    # 3. 相位积分 (变频信号必须用积分)
    phase = np.cumsum(current_freq / SENSOR_HZ) * 2 * np.pi
    
    # 4. 震动信号
    # sin波(轮轨冲击) + 随机震荡(摩擦)
    # 随机震荡的烈度也随速度增加
    friction = np.random.normal(0, 0.8, TOTAL_SAMPLES) * speed_profile
    vibration = np.sin(phase) + friction
    
    return noise + (final_envelope * max_g * vibration)

# ================= 3. 数据封装 =================

data = {
    '时间': t,
    '设备名称': 'RAIL_APPROACH_FAST',
    '视频帧索引': (t * FPS).astype(int),
}

print("正在生成加速靠近数据...")

# 生成三轴加速度
# Z轴最大 (垂直冲击)
data['加速度X(g)'] = generate_wave(0.4)
data['加速度Y(g)'] = generate_wave(0.6)
data['加速度Z(g)'] = generate_wave(2.0) + 1.0 # 加重力

# 生成 UI 展示用的速度幅值 (平滑处理)
acc_mag = np.sqrt(data['加速度X(g)']**2 + data['加速度Y(g)']**2 + (data['加速度Z(g)']-1)**2)
# 窗口稍小一点，反应灵敏些
smooth_val = pd.Series(acc_mag * 12).rolling(window=8, min_periods=1).mean().fillna(0).values

data['Z速度幅值(mm/s)'] = smooth_val
data['X速度幅值(mm/s)'] = smooth_val * 0.3
data['Y速度幅值(mm/s)'] = smooth_val * 0.5

# 生成频率列 (展示加速过程)
# 这一列数据会直观地显示从 15 增加到 60
freq_curve = 15 + speed_profile * 45
data['X振动频率(Hz/s)'] = freq_curve
data['Y振动频率(Hz/s)'] = freq_curve
data['Z振动频率(Hz/s)'] = freq_curve

# 补充零填充列
data['片上时间()'] = (t * 1000000).astype(int)
data['温度(℃)'] = np.linspace(25.0, 25.1, TOTAL_SAMPLES) # 摩擦生热，微升
data['角速度X(°/s)'] = generate_wave(2.0) # 快速靠近时车身晃动加剧
data['角速度Y(°/s)'] = generate_wave(2.0)
data['角速度Z(°/s)'] = generate_wave(1.0)
data['X轴振动角度(°)'] = 0
data['Y轴振动角度(°)'] = 0
data['Z轴振动角度(°)'] = 0
data['X位移幅值(um)'] = 0
data['Y位移幅值(um)'] = 0
data['Z位移幅值(um)'] = 0

# ================= 4. 保存 =================
df = pd.DataFrame(data)

# 格式化时间
start_dt = pd.Timestamp.now()
df['时间'] = df['时间'].apply(lambda x: (start_dt + pd.Timedelta(seconds=x)).strftime('%Y-%m-%d %H:%M:%S.%f')[:-3])

df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')

print(f"生成完毕: {OUTPUT_CSV}")
print(f"设定时长: {DURATION}s (250帧)")
print("-" * 30)
print("物理逻辑检查:")
print(f" [0.0s] : 速度 30%, 能量弱 (远)")
print(f" [5.0s] : 速度 65%, 能量中 (靠近中)")
print(f" [10.0s]: 速度 100%, 能量极大 (即将到达，频率最高)")
print("-" * 30)