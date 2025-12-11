# rail_system_rocket.py
import pandas as pd
import numpy as np
import joblib
import os
import glob
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.linear_model import RidgeClassifierCV  # Rocket 的标配分类器
from sktime.transformations.panel.rocket import MiniRocketMultivariate # 核心算法

class RailMonitorSystemRocket:
    def __init__(self, window_size=50, step_size=10):
        # --- A组：矢量特征 (需要旋转校准) ---
        self.acc_cols = ['加速度X(g)', '加速度Y(g)', '加速度Z(g)']
        self.ang_vel_cols = ['角速度X(°/s)', '角速度Y(°/s)', '角速度Z(°/s)']
        self.vel_cols = ['X速度幅值(mm/s)', 'Y速度幅值(mm/s)', 'Z速度幅值(mm/s)']
        self.disp_cols = ['X位移幅值(um)', 'Y位移幅值(um)', 'Z位移幅值(um)']

        # --- B组：标量特征 ---
        self.freq_cols = ['X振动频率(Hz/s)', 'Y振动频率(Hz/s)', 'Z振动频率(Hz/s)']
        self.angle_cols = ['X轴振动角度(°)', 'Y轴振动角度(°)', 'Z轴振动角度(°)']

        # 汇总所有需要使用的通道 (共 18 个通道)
        self.feature_columns = (self.acc_cols + self.ang_vel_cols + 
                              self.vel_cols + self.disp_cols + 
                              self.freq_cols + self.angle_cols)
        
        self.labels_map = {}
        self.rev_labels_map = {}
        
        # -------------------------------------------------------------------------
        # 🚀 MiniRocket 核心组件
        # -------------------------------------------------------------------------
        # MiniRocket 本质是一个特征变换器，它将原始波形变换为 10,000 个特征
        # 官方推荐搭配 RidgeClassifierCV (带交叉验证的岭回归分类器) 使用，速度最快
        self.rocket = MiniRocketMultivariate(random_state=42)
        self.classifier = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
        
        # 重力校准的目标向量
        self.target_vector = np.array([0, 0, 1])

        # 窗口配置
        # 注意：MiniRocket 擅长处理波形，建议窗口稍微大一点（比如 30~50），
        # 只有 10 个点的话卷积核可能施展不开，但我保留了你的参数接口。
        self.window_size = window_size
        self.step_size = step_size
                
        print(f"🚀 [MiniRocket系统(极速波形分类)] 初始化就绪 | 窗口: {window_size}帧 | 步长: {step_size} | 通道数: {len(self.feature_columns)}")

    # =========================================================================
    # 👇 保留原有的物理校准逻辑 (完全没动)
    # =========================================================================
    def _get_rotation_matrix(self, df_segment):
        """计算校准矩阵 (基于加速度重力方向)"""
        gravity_vector = df_segment[self.acc_cols].mean().values
        norm = np.linalg.norm(gravity_vector)
        if norm == 0: return np.eye(3)
        
        gravity_vector = gravity_vector / norm
        v = np.cross(gravity_vector, self.target_vector)
        s = np.linalg.norm(v)
        c = np.dot(gravity_vector, self.target_vector)
        
        if s == 0: return np.eye(3)
        
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + (vx @ vx) * ((1 - c) / (s ** 2))
        return R

    def _apply_rotation(self, df, R):
        """应用旋转到所有【矢量】数据"""
        df_corrected = df.copy()
        vector_groups = [self.acc_cols, self.ang_vel_cols, self.vel_cols, self.disp_cols]
        for cols in vector_groups:
            if all(col in df.columns for col in cols):
                data_vec = df[cols].values
                corrected_data = np.dot(data_vec, R.T)
                df_corrected[cols] = corrected_data
        return df_corrected
    
    def _find_stable_segment(self, df, search_range=500, window_size=30):
        limit = min(len(df), search_range)
        df_search = df.iloc[:limit]
        if len(df_search) < window_size: return df_search
        rolling_std = df_search[self.acc_cols].rolling(window=window_size).std().sum(axis=1)
        best_end_idx = rolling_std.idxmin()
        if pd.isna(best_end_idx): return df_search.iloc[:window_size]
        best_start_idx = int(best_end_idx - window_size + 1)
        return df.iloc[best_start_idx : int(best_end_idx + 1)]

    # =========================================================================
    # 👇 修改部分：不再提取统计特征，而是保留原始波形
    # =========================================================================
    def load_training_data(self, data_dir):
        all_X = []
        all_y = []
        
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"目录不存在: {data_dir}")

        subdirs = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
        valid_folders = []
        for d in subdirs:
            parts = d.split('_')
            folder_path = os.path.join(data_dir, d)
            if len(parts) >= 2 and parts[0].isdigit():
                if glob.glob(os.path.join(folder_path, "*.csv")) or glob.glob(os.path.join(folder_path, "*.CSV")):
                    valid_folders.append(d)
        
        try: valid_folders.sort(key=lambda x: int(x.split('_')[0]))
        except: valid_folders.sort()

        self.labels_map = {name: idx for idx, name in enumerate(valid_folders)}
        self.rev_labels_map = {v: k for k, v in self.labels_map.items()}
        
        print(f"📂 [数据引擎] 扫描路径: {data_dir}")
        print(f"   ├── 识别类别: {len(self.labels_map)} 类")

        for label_name, label_idx in self.labels_map.items():
            folder_path = os.path.join(data_dir, label_name)
            csv_files = glob.glob(os.path.join(folder_path, "*.csv")) + glob.glob(os.path.join(folder_path, "*.CSV"))
            
            print(f"   ├── [{label_name:<10}] 发现 {len(csv_files):<3} 个样本文件")
            
            for file in csv_files:
                try:
                    df = pd.read_csv(file, index_col=False)
                    df.columns = [c.strip() for c in df.columns]
                    for c in self.feature_columns:
                        if c not in df.columns: df[c] = 0.0
                    df = df.fillna(0.0)

                    # 1. 物理校准 (保留原逻辑)
                    stable_segment = self._find_stable_segment(df)
                    R = self._get_rotation_matrix(stable_segment)
                    df_calibrated = self._apply_rotation(df, R)
                    
                    # 2. 窗口切片 (关键修改点)
                    # Sktime 需要的格式: (样本数, 通道数, 时间步长) -> (N, C, T)
                    # 所以我们需要把 window 转置一下
                    num_samples = len(df_calibrated)
                    data_matrix = df_calibrated[self.feature_columns].values # (Total_Len, Channels)
                    
                    for i in range(0, num_samples - self.window_size + 1, self.step_size):
                        # 获取 (Window, Channels)
                        window_data = data_matrix[i : i + self.window_size, :] 
                        # 转置为 (Channels, Window) -> (18, 50)
                        window_data_T = window_data.T 
                        
                        all_X.append(window_data_T)
                        all_y.append(label_idx)
                        
                except Exception as e:
                    print(f"       ❌ 损坏文件: {os.path.basename(file)} ({e})")

        if not all_X:
            raise ValueError("没有生成任何有效样本！")
            
        # 堆叠成 3D 数组 (N_samples, N_channels, N_timepoints)
        X_arr = np.stack(all_X)
        y_arr = np.array(all_y)
        
        print(f"   └── ✅ 加载完毕 | 原始波形矩阵: {X_arr.shape}")
        return X_arr, y_arr

    def train(self, data_dir, save_path='rail_model_rocket.pkl'):
        print(f"\n🚀 [训练流程] 启动 MiniRocket (Target: {save_path})")
        print("-" * 60)
        
        print("1️⃣  [准备] 加载原始波形数据...")
        X, y = self.load_training_data(data_dir)

        print("\n2️⃣  [构建] 划分训练集与测试集 (80/20)...")
        # Rocket 不需要 scaling，因为它看的是卷积特征
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print("3️⃣  [变换] MiniRocket 特征提取中 (可能需要几秒)...")
        # Fit 并 Transform 训练集
        X_train_transform = self.rocket.fit_transform(X_train)
        print(f"    -> 生成特征维度: {X_train_transform.shape}")
        
        print("4️⃣  [分类] 训练 RidgeClassifierCV...")
        self.classifier.fit(X_train_transform, y_train)
        
        print("5️⃣  [评估] 模型性能报告:")
        print("." * 60)
        # Transform 测试集进行评估
        X_test_transform = self.rocket.transform(X_test)
        print(classification_report(y_test, self.classifier.predict(X_test_transform), 
                                    target_names=self.labels_map.keys(), zero_division=0))
        print("." * 60)
        
        print(f"6️⃣  [存储] 保存模型至: {save_path}")
        # 保存整个对象 (包含 Rocket 变换器和分类器)
        joblib.dump({
            'rocket': self.rocket,
            'classifier': self.classifier,
            'window_size': self.window_size,
            'target_vector': self.target_vector,
            'feature_cols': self.feature_columns,
            'labels_map': self.labels_map
        }, save_path)
        print(f"✅ [完成] 训练结束。")

    def load_model(self, model_path='rail_model_rocket.pkl'):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件未找到: {model_path}")
            
        pkg = joblib.load(model_path)
        self.rocket = pkg['rocket']
        self.classifier = pkg['classifier']
        self.window_size = pkg['window_size']
        self.feature_columns = pkg['feature_cols']
        self.target_vector = pkg['target_vector']
        self.labels_map = pkg['labels_map']
        self.rev_labels_map = {v: k for k, v in self.labels_map.items()}
        print(f"💾 [模型加载] 成功读取 '{model_path}' (MiniRocket)")

    def predict_window_realtime(self, df_window_buffer, fixed_R=None):
        """
        实时预测接口 (适配 Rocket)
        """
        # 补全列
        for c in self.feature_columns:
            if c not in df_window_buffer.columns: df_window_buffer[c] = 0.0
            
        df_window_buffer = df_window_buffer.fillna(0.0)
        
        # 物理校准
        if fixed_R is not None:
            R = fixed_R
        else:
            R = self._get_rotation_matrix(df_window_buffer)

        df_calibrated = self._apply_rotation(df_window_buffer, R)
        
        # ⚠️ 关键差异: 不提取统计特征，直接转成 (1, C, T) 形状
        # df_calibrated shape: (Window, Channels)
        # We need: (1, Channels, Window)
        X_raw = df_calibrated[self.feature_columns].values.T
        X_batch = X_raw.reshape(1, X_raw.shape[0], X_raw.shape[1])
        
        # Rocket 变换
        X_transformed = self.rocket.transform(X_batch)
        
        # 预测
        pred_idx = self.classifier.predict(X_transformed)[0]
        
        # RidgeClassifierCV 使用 decision_function 来计算“置信度” (不如概率直观，但可以用 softmax 模拟)
        scores = self.classifier.decision_function(X_transformed)
        if len(scores.shape) == 1: # 二分类情况
             probs = 1 / (1 + np.exp(-scores))
             max_prob = probs[0] if pred_idx == 1 else 1 - probs[0]
        else: # 多分类
            exp_scores = np.exp(scores)
            probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
            max_prob = np.max(probs)
        
        return self.rev_labels_map[pred_idx], max_prob