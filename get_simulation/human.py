import pandas as pd
import numpy as np

# ================= 配置区域 =================
OUTPUT_CSV = "human_intrusion_simulation.csv"

# 视频参数
FPS = 25.0              # 帧率
DURATION = 15.0         # 总时长 15秒
TOTAL_FRAMES = int(DURATION * FPS) # 375帧

# 传感器配置
SENSOR_HZ = 100         # 100Hz 采样率
TOTAL_SAMPLES = int(DURATION * SENSOR_HZ)
t = np.linspace(0, DURATION, TOTAL_SAMPLES)

# ================= 1. 物理事件生成器 =================

def create_footstep(center_time, max_g):
    """
    模拟脚步声：沉闷、频率低、衰减慢
    """
    # 衰减系数 15 (比石头 50 要胖很多)
    pulse = np.exp(-15 * np.abs(t - center_time))
    
    # 频率 12Hz - 18Hz (低频咚咚声)
    # 加入一点随机性
    freq = 15 + np.random.normal(0, 2, TOTAL_SAMPLES)
    vibration = np.sin(2 * np.pi * freq * t)
    
    # 叠加一点高频摩擦声 (鞋底摩擦沙石)
    friction = np.random.normal(0, 0.3, TOTAL_SAMPLES) * pulse
    
    return (pulse * vibration * max_g) + (friction * 0.2)

def create_weight_shift(start_time, peak_time, end_time, max_offset):
    """
    模拟重心偏移 (低频/直流分量)
    入侵阶段: start -> peak (线性或平滑上升)
    撤离阶段: peak -> end (线性或平滑下降)
    """
    result = np.zeros(TOTAL_SAMPLES)
    
    # 阶段1: 入侵 (渐入)
    idx_start = int(start_time * SENSOR_HZ)
    idx_peak = int(peak_time * SENSOR_HZ)
    idx_end = int(end_time * SENSOR_HZ)
    
    # 防止越界
    idx_start = max(0, min(idx_start, TOTAL_SAMPLES))
    idx_peak = max(0, min(idx_peak, TOTAL_SAMPLES))
    idx_end = max(0, min(idx_end, TOTAL_SAMPLES))
    
    # 生成上升段 (使用 sin 函数的一部分让它更圆润)
    # 0 到 pi/2
    len_rise = idx_peak - idx_start
    if len_rise > 0:
        rise_curve = np.sin(np.linspace(0, np.pi/2, len_rise)) * max_offset
        result[idx_start:idx_peak] = rise_curve
        
    # 生成下降段
    # pi/2 到 pi (或者直接线性下降)
    len_fall = idx_end - idx_peak
    if len_fall > 0:
        fall_curve = np.cos(np.linspace(0, np.pi/2, len_fall)) * max_offset
        result[idx_peak:idx_end] = fall_curve
        
    # 叠加一个极低频的呼吸效应 (模拟人体原本的不稳定性)
    body_sway = np.sin(2 * np.pi * 1.5 * t) * 0.05 * (result > 0.01) # 只有有重心时才有晃动
    
    return result + body_sway

# ================= 2. 构建剧本 =================

# 初始化底噪 (比石头场景稍微安静一点，突出人的动作)
acc_z = np.random.normal(0, 0.015, TOTAL_SAMPLES) 
acc_x = np.random.normal(0, 0.01, TOTAL_SAMPLES)
acc_y = np.random.normal(0, 0.01, TOTAL_SAMPLES)

print("正在构建行人入侵模型...")

# --- 关键时间点 ---
t_step1 = 8.0   # 第8秒：第一只脚落地
t_step2 = 9.0   # 第9秒：第二只脚落地 (双脚站立瞬间)
t_start_lean = 8.0  # 开始倾斜
t_max_lean = 9.0    # 最大倾斜 (双脚都在)
t_clear = 10.5      # 完全离开

# --- 事件 1: 第一只脚落地 (8.0s) ---
# 冲击力 0.6g (比较轻，试探性)
acc_z += create_footstep(t_step1, max_g=0.6)
acc_x += create_footstep(t_step1, max_g=0.2) # 前后也有摩擦

# --- 事件 2: 重心入侵过程 (8.0s -> 9.0s) ---
# Z轴基准线压低 (模拟重量压在上面)
# 偏移量 0.3g
lean_curve_z = create_weight_shift(t_start_lean, t_max_lean, t_clear, max_offset=0.3)
acc_z += lean_curve_z

# Y轴 (侧向) 也会有偏移，因为人是“探”进来的
lean_curve_y = create_weight_shift(t_start_lean, t_max_lean, t_clear, max_offset=0.15)
acc_y += lean_curve_y

# --- 事件 3: 第二只脚落地 (9.0s) ---
# 冲击力 0.8g (踩实了)
acc_z += create_footstep(t_step2, max_g=0.8)

# --- 事件 4: 抬脚离开 (9.2s 左右) ---
# 这是一个"负向"的动作，或者是一个摩擦声
# 模拟脚底离开道砟的摩擦声
acc_z += create_footstep(9.3, max_g=0.2) # 声音很小

# ================= 3. 数据封装 =================

# Z轴加上重力加速度 1.0
final_acc_z = acc_z + 1.0

data = {
    '时间': t,
    '设备名称': 'INTRUSION_DETECTOR_007',
    '视频帧索引': (t * FPS).astype(int),
    '加速度X(g)': acc_x,
    '加速度Y(g)': acc_y,
    '加速度Z(g)': final_acc_z,
}

# --- 衍生数据: 速度幅值 & 频率 ---

# 计算合成能量
acc_mag = np.sqrt(acc_x**2 + acc_y**2 + acc_z**2)
# 平滑处理 (模拟积分效果)
# 人的动作比较慢，窗口开大一点 (20个点 = 0.2秒)
velocity = pd.Series(acc_mag * 10).rolling(window=20, min_periods=1).mean().fillna(0)

data['Z速度幅值(mm/s)'] = velocity.values
data['X速度幅值(mm/s)'] = velocity.values * 0.4
data['Y速度幅值(mm/s)'] = velocity.values * 0.6 # 侧向动作多

# 频率模拟
# 默认环境: 50Hz (工频干扰或高频底噪)
freq_array = np.random.normal(50, 5, TOTAL_SAMPLES)

# 人的活动区域 (8s - 10.5s): 频率显著降低
# 人体活动的特征频率通常在 10-20Hz 之间
human_mask = (t >= 8.0) & (t <= 10.5)
# 在这个区间内，混合低频信号
freq_array[human_mask] = 15 + np.random.normal(0, 5, np.sum(human_mask))

data['X振动频率(Hz/s)'] = freq_array
data['Y振动频率(Hz/s)'] = freq_array
data['Z振动频率(Hz/s)'] = freq_array

# --- 补充零填充列 ---
data['片上时间()'] = (t * 1000000).astype(int)
data['温度(℃)'] = 25.0
data['角速度X(°/s)'] = acc_x * 3 # 模拟身体晃动带来的微弱角度变化
data['角速度Y(°/s)'] = acc_y * 8 # Y轴晃动明显 (探身子)
data['角速度Z(°/s)'] = acc_z * 2
data['X轴振动角度(°)'] = 0
data['Y轴振动角度(°)'] = 0
data['Z轴振动角度(°)'] = 0
data['X位移幅值(um)'] = 0
data['Y位移幅值(um)'] = 0
data['Z位移幅值(um)'] = 0

# ================= 4. 输出 =================
df = pd.DataFrame(data)

# 格式化时间
start_dt = pd.Timestamp.now()
df['时间'] = df['时间'].apply(lambda x: (start_dt + pd.Timedelta(seconds=x)).strftime('%Y-%m-%d %H:%M:%S.%f')[:-3])

df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')

print(f"生成完毕: {OUTPUT_CSV}")
print(f"总时长: {DURATION}s (15s)")
print("-" * 30)
print("剧本时间轴验证:")
print(" [0.0s - 8.0s] : 静默期")
print(" [8.0s]        : 第一脚落地 (咚...)")
print(" [8.0s - 9.0s] : 重心持续向铁轨压入 (Z轴基准线上升)")
print(" [9.0s]        : 第二脚落地 (最大压力时刻)")
print(" [9.0s - 10.5s]: 快速撤离 (重心回落)")
print("-" * 30)