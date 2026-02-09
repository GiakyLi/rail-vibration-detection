import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy.signal import butter, lfilter
from scipy.integrate import cumulative_trapezoid

class AdvancedRailSimulator:
    """高级铁轨振动多模态数据生成器.

    基于物理模型模拟铁轨在不同工况下的加速度、角速度及环境数据。
    核心特性包括基于物理积分的运动学参数计算（速度、位移）、去趋势滤波以及
    多类型异常事件（行人、落石、火车）的特征注入。

    Attributes:
        fs (int): 采样率 (Hz).
        dt (float): 采样时间间隔 (s).
        G (float): 重力加速度常数 (m/s^2).
        b (np.ndarray): 滤波器分子系数.
        a (np.ndarray): 滤波器分母系数.
    """

    def __init__(self, sampling_rate: int = 200):
        """初始化仿真器并配置高通滤波器.

        Args:
            sampling_rate: 采样率，默认 200Hz 以捕捉高频冲击特征.
        """
        self.fs = sampling_rate
        self.dt = 1.0 / sampling_rate
        self.G = 9.80665
        # 配置 0.5Hz 高通滤波器：模拟压电传感器隔直电路，消除积分漂移
        self.b, self.a = butter(2, 0.5, btype='high', fs=self.fs)

    def _apply_high_pass(self, data: np.ndarray) -> np.ndarray:
        """对信号应用高通滤波以消除低频趋势项."""
        return lfilter(self.b, self.a, data)

    def _generate_noise(self, n_samples: int, level: float, color: str = 'white') -> np.ndarray:
        """生成指定类型的背景噪声.

        Args:
            n_samples: 样本点数.
            level: 噪声标准差（强度）.
            color: 噪声颜色. 'white' 为高斯白噪; 'pink' 为 1/f 噪声（模拟电子热噪声）.

        Returns:
            np.ndarray: 生成的噪声数组.
        """
        noise = np.random.normal(0, level, n_samples)
        if color == 'pink':
            noise = np.cumsum(noise)
            noise = self._apply_high_pass(noise)  # 去除累积导致的随机游走趋势
            # 重新归一化以匹配请求的 level
            if np.std(noise) > 1e-9:
                noise = noise / np.std(noise) * level
        return noise

    def _calculate_dsp_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算数字信号处理 (DSP) 衍生指标.

        执行二次物理积分 (Acc -> Vel -> Disp) 并计算频域特征。
        采用梯形积分与高通滤波相结合的方式，以修正传感器直流偏置导致的积分发散。

        Args:
            df: 包含原始加速度数据的 DataFrame.

        Returns:
            pd.DataFrame: 包含速度、位移、频率估算等衍生特征的 DataFrame.
        """
        window_sec = 0.5
        window = int(window_sec * self.fs)
        
        for axis in ['X', 'Y', 'Z']:
            acc_col = f'加速度{axis}(g)'
            acc_data_g = df[acc_col].values
            
            # --- 1. 速度计算 (V = ∫A dt) ---
            # 先去趋势，避免积分发散
            acc_clean = self._apply_high_pass(acc_data_g)
            vel_data_m_s = cumulative_trapezoid(acc_clean * self.G, dx=self.dt, initial=0)
            vel_data_m_s = self._apply_high_pass(vel_data_m_s)  # 二次滤波
            
            # 计算 RMS 幅值 (mm/s)
            vel_series = pd.Series(vel_data_m_s * 1000)
            df[f'{axis}速度幅值(mm/s)'] = vel_series.rolling(window, min_periods=1).apply(
                lambda x: np.sqrt(np.mean(x**2))
            ).fillna(0).round(2)

            # --- 2. 位移计算 (S = ∫V dt) ---
            disp_data_m = cumulative_trapezoid(vel_data_m_s, dx=self.dt, initial=0)
            disp_data_m = self._apply_high_pass(disp_data_m)
            
            # 计算峰峰值 (um)
            disp_series = pd.Series(disp_data_m * 1e6)
            df[f'{axis}位移幅值(um)'] = disp_series.rolling(window, min_periods=1).apply(
                lambda x: np.max(x) - np.min(x)
            ).fillna(0).round(0).astype(int)

            # --- 3. 频率估算 (ZCR) ---
            # 基于过零率估算主频
            zcr_func = lambda x: ((x[:-1] * x[1:]) < 0).sum()
            local_freq = df[acc_col].rolling(window, min_periods=window).apply(zcr_func).fillna(0)
            df[f'{axis}振动频率(Hz/s)'] = (local_freq / (2 * window_sec)).round(1)

            # --- 4. 角度估算 ---
            base_angle = 90.0 if axis == 'Z' else 0.0
            df[f'{axis}轴振动角度(°)'] = (base_angle + df[acc_col]).rolling(10).mean().round(2)

        return df

    def generate_base_stream(self, duration: float, start_time: datetime) -> pd.DataFrame:
        """生成包含环境数据和极低底噪的基准数据流.

        Args:
            duration: 生成时长 (秒).
            start_time: 起始时间戳.

        Returns:
            pd.DataFrame: 初始化的数据流.
        """
        n = int(duration * self.fs)
        t = [start_time + timedelta(seconds=i*self.dt) for i in range(n)]
        
        df = pd.DataFrame({'时间': [x.strftime('%H:%M:%S.%f')[:-3] for x in t]})
        
        # 设定极低底噪 (0.0008g) 以保证微弱信号（如行人）的信噪比
        noise_level = 0.0008 
        df['加速度X(g)'] = self._generate_noise(n, noise_level, 'white')
        df['加速度Y(g)'] = self._generate_noise(n, noise_level, 'white')
        df['加速度Z(g)'] = 1.0 + self._generate_noise(n, noise_level * 1.5, 'pink')
        
        for axis in ['X', 'Y', 'Z']:
            df[f'角速度{axis}(°/s)'] = self._generate_noise(n, 0.005, 'white')
            
        df['温度(℃)'] = np.linspace(25.0, 25.05, n) + np.random.normal(0, 0.005, n)
        df['label'] = '无事发生'
        
        return self._calculate_dsp_metrics(df)

    def inject_event(self, df_base: pd.DataFrame, event_type: str) -> pd.DataFrame:
        """向数据流中叠加具备物理特征的随机事件.

        Args:
            df_base: 基准数据流 DataFrame.
            event_type: 事件类型.
                - 'pedestrian': 模拟行人步态（随机间隔、力度、畸变）.
                - 'rockfall': 模拟落石冲击（衰减正弦波、随机回弹）.
                - 'train': 模拟火车驶过（宽带噪声、低频摇摆）.

        Returns:
            pd.DataFrame: 注入事件后的完整数据流.
        """
        n = len(df_base)
        df = df_base.copy()
        
        def add_wave(col_name, start, data):
            """内部辅助：安全叠加波形."""
            end = min(start + len(data), n)
            length = end - start
            if length > 0:
                df.iloc[start:end, df.columns.get_loc(col_name)] += data[:length]

        if event_type == 'pedestrian':
            df['label'] = '行人经过'
            step_count = np.random.randint(6, 14)
            curr = np.random.randint(int(0.1*n), int(0.3*n))
            
            for _ in range(step_count):
                # 随机化步态参数：步间距、单步力度(0.02-0.12g)、触地时长
                interval = int(np.random.normal(0.6 * self.fs, 0.08 * self.fs))
                curr += interval
                if curr >= n - int(0.2*self.fs): break
                
                amp = np.random.uniform(0.02, 0.12)
                width = int(np.random.uniform(0.04, 0.08) * self.fs)
                
                # 构建含噪正弦波以模拟非刚性接触
                t_p = np.linspace(0, np.pi, width)
                noise_shape = np.random.normal(0, 0.1, width) 
                pulse = (np.sin(t_p) + noise_shape * 0.2) * amp
                
                side_force = np.random.uniform(-0.3, 0.3) 
                
                add_wave('加速度Z(g)', curr, pulse)
                add_wave('加速度Y(g)', curr, pulse * side_force)
                # 陀螺仪微分响应
                add_wave('角速度X(°/s)', curr, np.gradient(pulse) * np.random.uniform(5, 15))

        elif event_type == 'rockfall':
            df['label'] = '异常落石撞击'
            # 随机决定是否发生连续滚落 (30% 概率)
            num_rocks = 1 if np.random.random() > 0.3 else np.random.randint(2, 4)
            base_idx = np.random.randint(int(0.2*n), int(0.7*n))
            
            for i in range(num_rocks):
                impact_idx = base_idx + int(np.random.uniform(0, 0.5) * self.fs * i)
                if impact_idx >= n: break

                # 物理参数：高频衰减冲击 (80-150Hz), 强度 0.5-2.5g
                peak = np.random.uniform(0.3, 1.28) 
                freq = np.random.uniform(80, 150)
                tau = np.random.uniform(0.05, 0.15) # 衰减系数
                
                duration = int(0.5 * self.fs)
                t_impact = np.linspace(0, duration/self.fs, duration)
                
                wave_z = peak * np.exp(-t_impact / tau) * np.sin(2 * np.pi * freq * t_impact)
                
                # 随机耦合系数模拟撞击位置
                coupling_x = np.random.uniform(0.2, 0.8) * np.random.choice([-1, 1])
                
                add_wave('加速度Z(g)', impact_idx, wave_z)
                add_wave('加速度X(g)', impact_idx, wave_z * coupling_x)
                
                # 冲击导致的高频角速度抖动
                gyro_noise = np.random.normal(0, 1, duration) * peak * 3.0 * np.exp(-t_impact/tau)
                add_wave('角速度X(°/s)', impact_idx, gyro_noise)

        elif event_type == 'train':
            df['label'] = '火车正常驶过'
            train_len = int(np.random.uniform(10, 20) * self.fs)
            start_idx = np.random.randint(0, max(1, n - train_len - 100))
            t_loc = np.linspace(0, train_len/self.fs, train_len)
            
            # 组合信号：低频晃动 + 宽带摩擦噪声
            sway_freq = np.random.uniform(0.5, 1.5)
            sway = 0.3 * np.sin(2 * np.pi * sway_freq * t_loc)
            noise = np.random.normal(0, 0.3, train_len)
            
            # 梯形包络控制进出站效果
            envelope = np.ones(train_len)
            ramp = int(2.0 * self.fs)
            if ramp * 2 < train_len:
                envelope[:ramp] = np.linspace(0, 1, ramp)
                envelope[-ramp:] = np.linspace(1, 0, ramp)
            
            amp_scale = np.random.uniform(0.8, 1.2)
            signal = (sway + noise) * envelope * amp_scale
            
            add_wave('加速度Z(g)', start_idx, signal)
            add_wave('加速度X(g)', start_idx, signal * 0.5)
            add_wave('角速度Z(°/s)', start_idx, noise * 2.0)

        return self._calculate_dsp_metrics(df)

    def fill_meta_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """过滤非元数据列 (占位函数)."""
        cols = [c for c in df.columns if c != 'timestamp']
        return df[cols]

if __name__ == "__main__":
    sim = AdvancedRailSimulator(sampling_rate=200)
    start_t = datetime.now()
    
    # 生成多段数据并拼接
    df_base = sim.generate_base_stream(4.0, start_t)
    df_ped = sim.inject_event(sim.generate_base_stream(8.0, start_t), 'pedestrian')
    df_rock = sim.inject_event(sim.generate_base_stream(4.0, start_t), 'rockfall')
    df_rock2 = sim.inject_event(sim.generate_base_stream(4.0, start_t), 'rockfall')
    df_train = sim.inject_event(sim.generate_base_stream(15.0, start_t), 'train')
    
    final_df = pd.concat([df_base, df_ped, df_rock, df_rock2, df_train], ignore_index=True)
    final_df.to_csv('simulated_data.csv', index=False)