# rail_system.py
import pandas as pd
import numpy as np
import joblib
import os
import glob
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.impute import SimpleImputer

class RailMonitorSystemWindow:
    def __init__(self, window_size=10, step_size=2):
        # 基础配置
        # --- A组：矢量特征 (需要旋转校准) ---
        self.acc_cols = ['加速度X(g)', '加速度Y(g)', '加速度Z(g)']
        self.ang_vel_cols = ['角速度X(°/s)', '角速度Y(°/s)', '角速度Z(°/s)']
        self.vel_cols = ['X速度幅值(mm/s)', 'Y速度幅值(mm/s)', 'Z速度幅值(mm/s)']
        self.disp_cols = ['X位移幅值(um)', 'Y位移幅值(um)', 'Z位移幅值(um)']

        # --- B组：标量特征 ---
        self.freq_cols = ['X振动频率(Hz/s)', 'Y振动频率(Hz/s)', 'Z振动频率(Hz/s)']
        self.angle_cols = ['X轴振动角度(°)', 'Y轴振动角度(°)', 'Z轴振动角度(°)']

        # 汇总列 (共 18 个维度)
        self.feature_columns = (self.acc_cols + self.ang_vel_cols + 
                              self.vel_cols + self.disp_cols + 
                              self.freq_cols + self.angle_cols)
        
        self.labels_map = {}
        self.rev_labels_map = {}
        
        # 初始化模型组件
        self.model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='mean')
        
        # 重力校准的目标向量 (假设重力校准后 Z 轴为垂直方向)
        self.target_vector = np.array([0, 0, 1])

        # 窗口化配置
        self.window_size = window_size
        self.step_size = step_size
        
        # 根据窗口大小自动选择特征策略
        self.stats_funcs = self._decide_feature_strategy(window_size)
        
        # 自动生成特征列名列表
        self.window_feature_names = []
        for col in self.feature_columns:
            for stat in self.stats_funcs:
                self.window_feature_names.append(f"{col}_{stat}")
                
        print(f"🏗️  [RandomForest系统(经典统计特征)] 初始化就绪 | 窗口: {window_size}帧 | 步长: {step_size} | 特征维数: {len(self.window_feature_names)} | 策略: {self.stats_funcs}")

    def _get_rotation_matrix(self, df_segment):
        """计算校准矩阵 (基于加速度重力方向)"""
        # 取加速度均值作为重力向量估算
        gravity_vector = df_segment[self.acc_cols].mean().values
        norm = np.linalg.norm(gravity_vector)
        if norm == 0: return np.eye(3)
        
        gravity_vector = gravity_vector / norm
        v = np.cross(gravity_vector, self.target_vector)
        s = np.linalg.norm(v)
        c = np.dot(gravity_vector, self.target_vector)
        
        if s == 0:
            return np.eye(3)
        
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + (vx @ vx) * ((1 - c) / (s ** 2))
        return R

    def _apply_rotation(self, df, R):
        """应用旋转到所有【矢量】数据"""
        df_corrected = df.copy()
        
        # 定义需要旋转的矢量组
        vector_groups = [
            self.acc_cols, 
            self.ang_vel_cols,
            self.vel_cols, 
            self.disp_cols
        ]
        
        for cols in vector_groups:
            if all(col in df.columns for col in cols):
                data_vec = df[cols].values
                # 矩阵乘法应用旋转
                corrected_data = np.dot(data_vec, R.T)
                df_corrected[cols] = corrected_data
                
        return df_corrected
    
    def _find_stable_segment(self, df, search_range=500, window_size=30):
        """寻找最平稳的一段数据用于计算重力方向"""
        limit = min(len(df), search_range)
        df_search = df.iloc[:limit]
        if len(df_search) < window_size: return df_search

        # 计算滚动标准差综合，越小越稳
        rolling_std = df_search[self.acc_cols].rolling(window=window_size).std().sum(axis=1)
        best_end_idx = rolling_std.idxmin()
        
        if pd.isna(best_end_idx): return df_search.iloc[:window_size]
            
        best_start_idx = int(best_end_idx - window_size + 1)
        stable_segment = df.iloc[best_start_idx : int(best_end_idx + 1)]
        return stable_segment
    
    def _decide_feature_strategy(self, w_size):
        """
        策略路由：根据窗口大小决定用哪些算子
        """
        # 策略A：瞬时模式 (窗口 = 1)
        if w_size == 1:
            return ['mean'] 
            
        # 策略B：极速模式 (窗口 < 5)
        elif w_size < 5:
            return ['mean', 'ptp', 'max']
            
        # 策略C：标准模式 (5 <= 窗口 < 40)
        elif w_size < 40:
            return ['mean', 'std', 'ptp', 'max', 'min']
            
        # 策略D：深度模式 (窗口 >= 40)
        else:
            return ['mean', 'std', 'ptp', 'max', 'min', 'rms']

    def _calculate_rms(self, series):
        """计算均方根值 (能量指标)"""
        return np.sqrt(np.mean(series**2))

    def _extract_window_features(self, df_window):
        """
        通用特征提取引擎
        根据 self.stats_funcs 里的指令动态计算
        """
        features = []
        
        # 1. 预处理：填充 NaN，防止计算报错
        df_window = df_window.fillna(0.0)
        
        # 2. 遍历所有原始传感器轴 (AccX, AccY...)
        for col in self.feature_columns:
            series = df_window[col].values
            
            # 3. 遍历当前策略选定所有的算子 (mean, std...)
            for func_name in self.stats_funcs:
                val = 0.0
                if func_name == 'mean':
                    val = np.mean(series)
                elif func_name == 'std':
                    val = np.std(series)
                elif func_name == 'ptp': # 峰峰值 (极差)
                    val = np.ptp(series)
                elif func_name == 'max':
                    val = np.max(series)
                elif func_name == 'min':
                    val = np.min(series)
                elif func_name == 'rms':
                    val = self._calculate_rms(series)
                
                features.append(val)
            
        return np.array(features)

    def load_training_data(self, data_dir):
        all_X = []
        all_y = []
        
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"目录不存在: {data_dir}")

        # 获取所有子目录
        subdirs = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
        
        # 筛选有效目录
        valid_folders = []
        for d in subdirs:
            parts = d.split('_')
            folder_path = os.path.join(data_dir, d)
            if len(parts) >= 2 and parts[0].isdigit():
                if glob.glob(os.path.join(folder_path, "*.csv")) or glob.glob(os.path.join(folder_path, "*.CSV")):
                    valid_folders.append(d)
        
        # 排序
        try:
            valid_folders.sort(key=lambda x: int(x.split('_')[0]))
        except:
            valid_folders.sort()

        # 4. 构建映射表
        self.labels_map = {name: idx for idx, name in enumerate(valid_folders)}
        self.rev_labels_map = {v: k for k, v in self.labels_map.items()}
        
        print(f"📂 [数据引擎] 扫描路径: {data_dir}")

        if not self.labels_map:
            raise ValueError(f"未发现有效数据文件夹!")

        print(f"   ├── 识别类别: {len(self.labels_map)} 类")

        for label_name, label_idx in self.labels_map.items():
            folder_path = os.path.join(data_dir, label_name)
            # 兼容大小写
            csv_files = glob.glob(os.path.join(folder_path, "*.csv")) + \
                        glob.glob(os.path.join(folder_path, "*.CSV"))
            
            print(f"   ├── [{label_name:<10}] 发现 {len(csv_files):<3} 个样本文件")
            
            for file in csv_files:
                try:
                    df = pd.read_csv(file, index_col=False)
                    df.columns = [c.strip() for c in df.columns]
                    
                    # 补全缺失列
                    for c in self.feature_columns:
                        if c not in df.columns: df[c] = 0.0
                    
                    # 填充原始数据中的 NaN
                    df = df.fillna(0.0)

                    # 物理校准
                    stable_segment = self._find_stable_segment(df)
                    R = self._get_rotation_matrix(stable_segment)
                    df_calibrated = self._apply_rotation(df, R)
                    
                    # 窗口切片与特征提取
                    num_samples = len(df_calibrated)
                    
                    for i in range(0, num_samples - self.window_size + 1, self.step_size):
                        window = df_calibrated.iloc[i : i + self.window_size]
                        feats = self._extract_window_features(window)
                        
                        # 再次清洗（防止计算出的 inf 或 nan）
                        feats = np.nan_to_num(feats)
                        
                        all_X.append(feats)
                        all_y.append(label_idx)
                        
                except Exception as e:
                    print(f"       ❌ 损坏文件: {os.path.basename(file)} ({e})")

        if not all_X:
            raise ValueError("没有生成任何有效样本！")
            
        print(f"   └── ✅ 加载完毕 | 总切片样本: {len(all_X)} | 特征矩阵: {np.vstack(all_X).shape}")
        return np.vstack(all_X), np.array(all_y)

    def train(self, data_dir, save_path='rail_model_window.pkl'):
        print(f"\n🚀 [训练流程] 启动 (Target: {save_path})")
        print("-" * 60)
        
        print("1️⃣  [准备] 加载数据集...")
        X, y = self.load_training_data(data_dir)

        print("\n2️⃣  [构建] 划分训练集与测试集 (80/20)...")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print("3️⃣  [计算] 正在训练随机森林 (RandomForestClassifier)...")
        self.model.fit(X_train_scaled, y_train)
        
        print("4️⃣  [评估] 模型性能报告:")
        print("." * 60)
        print(classification_report(y_test, self.model.predict(X_test_scaled), 
                                    target_names=self.labels_map.keys(), zero_division=0))
        print("." * 60)
        
        print(f"5️⃣  [存储] 保存模型至: {save_path}")
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'window_size': self.window_size,
            'target_vector': self.target_vector,
            'feature_cols': self.feature_columns,
            'stats_funcs': self.stats_funcs,
            'labels_map': self.labels_map
        }, save_path)
        print(f"✅ [完成] 训练结束。")

    def load_model(self, model_path='rail_model_window.pkl'):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件未找到: {model_path}")
            
        pkg = joblib.load(model_path)
        self.model = pkg['model']
        self.scaler = pkg['scaler']
        self.window_size = pkg['window_size']
        self.feature_columns = pkg['feature_cols']
        self.target_vector = pkg['target_vector']
        self.stats_funcs = pkg['stats_funcs'] # 恢复算子策略
        self.labels_map = pkg['labels_map'] # 恢复动态类别
        self.rev_labels_map = {v: k for k, v in self.labels_map.items()}
        print(f"💾 [模型加载] 成功读取 '{model_path}'")
        print(f"   └── 参数校验: 类别={list(self.labels_map.keys())}")

    def predict_window_realtime(self, df_window_buffer, fixed_R=None):
        """
        实时预测接口
        :param df_window_buffer: 包含至少 window_size 行数据的 DataFrame
        :param fixed_R: (可选) 预先计算好的旋转矩阵，如果传入则不重复计算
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
        
        # 特征提取
        feats = self._extract_window_features(df_calibrated)
        feats = np.nan_to_num(feats)
        
        # 标准化与推理
        X_scaled = self.scaler.transform(feats.reshape(1, -1))
        preds = self.model.predict(X_scaled)
        probs = self.model.predict_proba(X_scaled)
        
        return self.rev_labels_map[preds[0]], np.max(probs[0])