# rail_system_encoder.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import joblib
import os
import glob
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

# 模型定义: 动态 6层 Encoder
class TimeSeriesTransformerEncoder(nn.Module):
    def __init__(self, input_dim, num_classes, d_model=64, nhead=4, num_layers=6, dropout=0.1):
        super(TimeSeriesTransformerEncoder, self).__init__()
        
        # 动态输入层: (适配 6-18 轴)
        self.input_proj = nn.Linear(input_dim, d_model)
        
        # 位置编码
        self.pos_embedding = nn.Parameter(torch.randn(1, 500, d_model))
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=256, 
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # [CLS] Token
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        
        # 动态分类头
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes)
        )

    def forward(self, src):
        batch_size = src.shape[0]
        seq_len = src.shape[1]
        
        # 投影 + 位置编码
        x = self.input_proj(src)
        x = x + self.pos_embedding[:, :seq_len, :]
        
        # 添加 [CLS] token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        # 特征提取
        x = self.transformer_encoder(x)
        
        # 结果分类
        cls_output = x[:, 0, :]
        logits = self.classifier(cls_output)
        
        return logits

# 系统封装
class RailMonitorSystemEncoder:
    def __init__(self, window_size=5, step_size=1):
        self.feature_columns = [
            '加速度X(g)', '加速度Y(g)', '加速度Z(g)',
            '角速度X(°/s)', '角速度Y(°/s)', '角速度Z(°/s)',
            'X速度幅值(mm/s)', 'Y速度幅值(mm/s)', 'Z速度幅值(mm/s)',
            'X位移幅值(um)', 'Y位移幅值(um)', 'Z位移幅值(um)',
            'X振动频率(Hz/s)', 'Y振动频率(Hz/s)', 'Z振动频率(Hz/s)',
            'X轴振动角度(°)', 'Y轴振动角度(°)', 'Z轴振动角度(°)'
        ]
        self.acc_cols = self.feature_columns[:3]
        
        self.window_size = window_size
        self.step_size = step_size
        
        self.labels_map = {}
        self.rev_labels_map = {}
        
        self.scaler = StandardScaler()
        self.model = None
        self.target_vector = np.array([0, 0, 1])
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"⚡ [Encoder系统] 初始化完成 | 窗口大小: {window_size} | 计算设备: {self.device}")

    # 物理校准
    def _get_rotation_matrix(self, df_segment):
        gravity_vector = df_segment[self.acc_cols].mean().values
        norm = np.linalg.norm(gravity_vector)
        if norm == 0: return np.eye(3)
        gravity_vector = gravity_vector / norm
        v = np.cross(gravity_vector, self.target_vector)
        s = np.linalg.norm(v)
        c = np.dot(gravity_vector, self.target_vector)
        if s == 0: return np.eye(3)
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        return np.eye(3) + vx + (vx @ vx) * ((1 - c) / (s ** 2))

    def _apply_rotation(self, df, R):
        df_new = df.copy()
        for i in range(0, 12, 3):
            cols = self.feature_columns[i:i+3]
            if all(c in df.columns for c in cols):
                df_new[cols] = np.dot(df[cols].values, R.T)
        return df_new

    def _find_stable_segment(self, df, search_range=100, w=20):
        limit = min(len(df), search_range)
        df_search = df.iloc[:limit]
        if len(df_search) < w: return df_search
        rolling_std = df_search[self.acc_cols].rolling(window=w).std().sum(axis=1)
        best_end = rolling_std.idxmin()
        if pd.isna(best_end): return df_search.iloc[:w]
        return df.iloc[int(best_end-w+1):int(best_end+1)]

    def load_training_data(self, data_dir):
        all_X, all_y = [], []
        if not os.path.exists(data_dir): raise FileNotFoundError(f"目录不存在: {data_dir}")
        
        # 扫描所有子文件夹
        subdirs = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
        # 过滤掉非数字开头的文件夹
        valid_folders = [d for d in subdirs if d[0].isdigit() or d.lower().startswith(('normal', 'abnormal'))]
        
        # 建立动态映射表
        self.labels_map = {name: idx for idx, name in enumerate(valid_folders)}
        self.rev_labels_map = {v: k for k, v in self.labels_map.items()}
        
        print(f"📂 [自动识别] 发现 {len(self.labels_map)} 个分类: {list(self.labels_map.keys())}")

        # 加载数据
        for label_name, label_idx in self.labels_map.items():
            folder = os.path.join(data_dir, label_name)
            files = glob.glob(os.path.join(folder, "*.csv")) + glob.glob(os.path.join(folder, "*.CSV"))
            print(f"   ├── 类别 '{label_name}' (ID={label_idx}): {len(files)} 个文件")
            
            for f in files:
                try:
                    df = pd.read_csv(f, index_col=False)
                    df.columns = [c.strip() for c in df.columns]
                    for c in self.feature_columns: 
                        if c not in df.columns: df[c] = 0.0
                    df = df.fillna(0.0)
                    
                    # 物理校准
                    stable = self._find_stable_segment(df)
                    R = self._get_rotation_matrix(stable)
                    df = self._apply_rotation(df, R)
                    
                    # 滑动窗口切片
                    data = df[self.feature_columns].values
                    for i in range(0, len(data) - self.window_size + 1, self.step_size):
                        all_X.append(data[i : i + self.window_size])
                        all_y.append(label_idx)
                except Exception as e: 
                    pass
        
        if not all_X: raise ValueError("没有加载到有效数据，请检查数据目录结构")
        return np.array(all_X), np.array(all_y)

    def train(self, data_dir, save_path='rail_model_encoder.pkl', epochs=20, batch_size=32):
        print(f"\n🚀 [训练启动] 模式: Transformer Encoder (6-Layers)")
        
        # 加载数据
        X, y = self.load_training_data(data_dir)
        N, T, C = X.shape
        
        # 动态获取分类数量
        num_classes = len(self.labels_map)
        print(f"ℹ️  [网络构建] 输入维度: {C} | 输出类别数: {num_classes} (动态适配)")
        
        # 预处理
        X_flat = self.scaler.fit_transform(X.reshape(-1, C))
        X_flat = np.nan_to_num(X_flat, nan=0.0, posinf=0.0, neginf=0.0)
        X_scaled = X_flat.reshape(N, T, C)
        
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        
        train_ds = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
        test_ds = TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        
        # 实例化模型
        self.model = TimeSeriesTransformerEncoder(
            input_dim=C, 
            num_classes=num_classes
        ).to(self.device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(self.model.parameters(), lr=0.0005)
        
        # 训练循环
        self.model.train()
        print(f"▶️  开始训练 ({epochs} Epochs)...")
        for epoch in range(epochs):
            loss_sum = 0
            for bx, by in train_loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer.zero_grad()
                out = self.model(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item()
            
            if (epoch+1)%5 == 0:
                print(f"   Epoch {epoch+1}/{epochs} | Avg Loss: {loss_sum/len(train_loader):.4f}")

        # 保存必要信息
        pkg = {
            'model_state': self.model.state_dict(),
            'config': {'input_dim': C, 'num_classes': num_classes},
            'scaler': self.scaler,
            'meta': {
                'window': self.window_size, 
                'labels': self.labels_map
            }
        }
        torch.save(pkg, save_path)
        print(f"✅ 模型已保存: {save_path}")

    def load_model(self, path='rail_model_encoder.pkl'):
        if not os.path.exists(path): raise FileNotFoundError(f"未找到模型: {path}")
        pkg = torch.load(path, map_location=self.device, weights_only=False)
        
        # 恢复元数据
        self.scaler = pkg['scaler']
        self.window_size = pkg['meta']['window']
        self.labels_map = pkg['meta']['labels']
        self.rev_labels_map = {v: k for k, v in self.labels_map.items()}
        
        # 恢复模型结构
        config = pkg['config']
        self.model = TimeSeriesTransformerEncoder(**config).to(self.device)
        self.model.load_state_dict(pkg['model_state'])
        self.model.eval()
        
        print(f"💾 模型加载成功 | 识别能力: {len(self.labels_map)} 类 ({list(self.labels_map.keys())})")

    def predict_window_realtime(self, df_buffer, fixed_R=None):
        for c in self.feature_columns:
            if c not in df_buffer.columns: df_buffer[c] = 0.0
        df_buffer = df_buffer.fillna(0.0)
        
        R = fixed_R if fixed_R is not None else self._get_rotation_matrix(df_buffer)
        df = self._apply_rotation(df_buffer, R)
        
        raw = df[self.feature_columns].values
        scaled = self.scaler.transform(raw)
        scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)
        
        tensor = torch.FloatTensor(scaled).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)
            p_val, p_idx = torch.max(probs, 1)
            
        return self.rev_labels_map[p_idx.item()], p_val.item()