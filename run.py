# run_system.py
import pandas as pd
import time
import numpy as np
import argparse
import os
import glob
import sys
from collections import deque
from rail_system import RailMonitorSystemWindow
from rail_system_rocket import RailMonitorSystemRocket
from rail_system_encoder import RailMonitorSystemEncoder

try:
    import serial
    import serial.tools.list_ports
    HAS_PYSERIAL = True
except ImportError:
    HAS_PYSERIAL = False

# 数据流处理类

class CSVFileStream:
    """模式 A: 从本地文件夹读取 CSV 模拟数据流"""
    def __init__(self, folder_path, feature_columns):
        self.cols = feature_columns
        self.mode_name = "本地 CSV 测试模式"
        self.csv_files = []
        found_path = folder_path
        
        # 1. 优先判断是否是单文件
        if os.path.isfile(folder_path) and folder_path.lower().endswith('.csv'):
            self.csv_files = [folder_path]
        
        # 2. 如果不是单文件，则按顺序搜索文件夹
        else:
            search_paths = [folder_path, "./data/train_data", "./train_data"]
            for p in search_paths:
                if os.path.isdir(p):
                    # 查找当前目录及子目录下的所有 csv
                    files = sorted(glob.glob(os.path.join(p, "*.csv")))
                    if not files:
                        files = sorted(glob.glob(os.path.join(p, "**", "*.csv"), recursive=True))
                    
                    if files:
                        self.csv_files = files
                        found_path = p
                        break
        
        if not self.csv_files:
            raise FileNotFoundError(f"未找到 CSV 文件。输入路径: {folder_path}")
            
        self.data_queue = pd.DataFrame() 
        self.file_iterator = iter(self.csv_files)
        
        print(f"📂 [IO源] 模式:{'单文件' if len(self.csv_files)==1 else '文件夹'} | 文件数:{len(self.csv_files)} | 路径:{found_path}")
        self._load_next_file()

    def _load_next_file(self):
        try:
            file_path = next(self.file_iterator)
            df = pd.read_csv(file_path, index_col=False)
            df.columns = [c.strip() for c in df.columns]
            
            # 数据清洗
            for c in self.cols:
                if c in df.columns:
                    # 强制转为数字，无法转的变成 NaN (空值)
                    df[c] = pd.to_numeric(df[c], errors='coerce')
                else:
                    # 缺列补 0
                    df[c] = 0.0
            
            # 填充 NaN 为 0
            df = df.fillna(0.0)
            
            final_df = df[self.cols]
            self.data_queue = pd.concat([self.data_queue, final_df], ignore_index=True)
            return True
            
        except StopIteration:
            return False
        except Exception as e:
            print(f"⚠️ 跳过损坏文件 {os.path.basename(file_path)}: {e}")
            return self._load_next_file()

    def get_calibration_batch(self, n_rows=100):
        """获取一批数据用于初始校准"""
        while len(self.data_queue) < n_rows:
            if not self._load_next_file():
                if self.data_queue.empty: return None
                break
        
        batch = self.data_queue.iloc[:n_rows].copy()
        self.data_queue = self.data_queue.iloc[n_rows:]
        return batch

    def get_next_row(self):
        """获取单行数据"""
        if self.data_queue.empty:
            if not self._load_next_file():
                return None 
        
        row = self.data_queue.iloc[0]
        self.data_queue = self.data_queue.iloc[1:]
        return row.to_dict()


class RealSensorStream:
    """模式 B: 真实传感器数据流（待完善）"""
    def __init__(self, feature_columns, port='COM3', baudrate=115200):
        self.cols = feature_columns
        self.mode_name = "实时传感器模式"
        
        if not HAS_PYSERIAL:
            raise ImportError("未安装 pyserial 库，无法使用传感器模式")

        available_ports = [p.device for p in serial.tools.list_ports.comports()]
        if port not in available_ports:
            if len(available_ports) > 0:
                print(f"⚠️ 端口 {port} 未找到，尝试连接 {available_ports[0]}...")
                port = available_ports[0]
            else:
                raise ConnectionError("未找到任何可用串口")

        try:
            raise NotImplementedError("硬件通信协议尚未实现，请在此处接入您的传感器解析代码")
        except Exception as e:
            raise ConnectionError(f"串口初始化失败: {e}")

    def get_calibration_batch(self, n_rows=100):
        # TODO: 从串口读取 n_rows 行数据
        return pd.DataFrame(columns=self.cols)

    def get_next_row(self):
        # TODO: 从串口读取一行数据并解析
        return None

# 主程序逻辑

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv_dir', type=str, default='./data/test_data/test_1.csv')
    parser.add_argument('--model', type=str, default='rail_model_encoder.pkl')
    args = parser.parse_args()

    print("\n" + "="*50)
    print("📡   轨道安全实时监测终端 (Monitor Client)")
    print("="*50 + "\n")

    model_name_lower = args.model.lower()
    
    # 实例化系统
    if "rocket" in args.model.lower():
        system = RailMonitorSystemRocket()
    elif "encoder" in model_name_lower:
        system = RailMonitorSystemEncoder()
    else:
        system = RailMonitorSystemWindow()
    
    # 加载模型
    try:
        base_model_dir = './model'
        full_model_path = os.path.join(base_model_dir, args.model)
        system.load_model(full_model_path)
    except Exception as e:
        print(f"❌ [错误] 无法加载模型: {e}")
        return

    # IO 补充信息
    print("-" * 50)
    try:
        # 这里假设没有传感器，直接进 CSV
        raise Exception("Demo Mode")
    except:
        stream = CSVFileStream(args.csv_dir, system.feature_columns)

    # 校准逻辑
    print(f"⚖️  [校准] 正在采集基准数据 ({system.window_size}帧)...")
    calib_df = stream.get_calibration_batch(n_rows=100)
    
    if calib_df is None or len(calib_df) < system.window_size:
        print("❌ [错误] 数据源数据不足，无法校准。")
        return
        
    # 旋转矩阵
    R_fixed = system._get_rotation_matrix(calib_df)
    print("    ✅ 基准姿态已锁定。")

    # 监测循环
    print("\n▶️  [开始监测] 实时数据分析中...")
    print(f"{'TIME':<10} | {'STATUS':<12} | {'PROB':<6} | {'INFO'}")
    print("-" * 50)
    
    # 滑动窗口
    data_buffer = deque(maxlen=system.window_size)
    
    try:
        while True:
            # 获取数据
            row_dict = stream.get_next_row()
            if row_dict is None:
                print("\n⏹️  [结束] 数据流已播放完毕。")
                break
            
            # 更新窗口
            data_buffer.append(row_dict)
            
            # 推理
            if len(data_buffer) == system.window_size:
                # 转为 DataFrame
                df_window = pd.DataFrame(list(data_buffer))
                
                # 预测接口
                label, prob = system.predict_window_realtime(df_window, fixed_R=R_fixed)
                
                # 结果处理
                timestamp = time.strftime("%H:%M:%S")
                
                if 'rock' in label:
                    if prob > 0.6:
                        print(f"{timestamp:<10} | 🔴 严重警报  | {prob:.2f}   | 🪨  检测到落石撞击!")
                    else:
                        print(f"{timestamp:<10} | 🟠 疑似干扰  | {prob:.2f}   | ⚠️  信号类似落石")
                elif 'train' in label:
                    print(f"{timestamp:<10} | 🔵 列车通过  | {prob:.2f}   | 🚂  监测到列车震动")
                elif 'person' in label:
                    print(f"{timestamp:<10} | 🟡 行人入侵  | {prob:.2f}   | 🚶 轨道有人活动")
                else:
                    # 正常状态覆盖打印
                    print(f"{timestamp:<10} | 🟢 正常监控  | {prob:.2f}   | 系统稳定运行...   ", end='\r')

            # 模拟延时
            if "CSV" in stream.mode_name:
                time.sleep(0.16)

    except KeyboardInterrupt:
        print("\n\n🛑 [终止] 用户手动停止。")
    except Exception as e:
        print(f"\n❌ [异常] {e}")

if __name__ == "__main__":
    main()