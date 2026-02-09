# train_model.py
import os
import argparse
from rail_system import RailMonitorSystemWindow
from rail_system_rocket import RailMonitorSystemRocket
from rail_system_encoder import RailMonitorSystemEncoder

def main():
    # 定义命令行参数
    parser = argparse.ArgumentParser(description="轨道振动监测模型训练工具")
    parser.add_argument('--type', type=str, default='rf', choices=['rf', 'rocket', 'encoder'], 
                        help="选择模型类型: 'rf' (随机森林), 'rocket' (MiniRocket), 'encoder' (Transformer)")
    parser.add_argument('--data_dir', type=str, default='./data/train_data', 
                        help="训练数据集路径")
    parser.add_argument('--save_path', type=str, default=None, 
                        help="模型保存路径 (如果不填，会根据模型类型自动生成默认文件名)")
    
    # 高级参数 (可选)
    parser.add_argument('--window', type=int, default=None, help="窗口大小 (帧数)")
    parser.add_argument('--step', type=int, default=None, help="滑动步长 (帧数)")

    args = parser.parse_args()

    print("\n" + "="*60)
    print("🛠️   轨道振动监测模型训练程序 (Train Tool)")
    print("="*60)

    # 根据类型选择配置
    if args.type == 'rocket':
        # --- MiniRocket 配置 ---
        w_size = args.window if args.window else 36
        s_size = args.step if args.step else 2
        save_file = args.save_path if args.save_path else './data/rail_model_rocket.pkl'
        
        system = RailMonitorSystemRocket(window_size=w_size, step_size=s_size)

    elif args.type == 'encoder':
        # --- Transformer Encoder 配置 ---
        w_size = args.window if args.window else 5
        s_size = args.step if args.step else 1
        save_file = args.save_path if args.save_path else './data/rail_model_encoder.pkl'
        
        system = RailMonitorSystemEncoder(window_size=w_size, step_size=s_size)
    
    else:
        # --- 随机森林 (RF) 配置 ---
        w_size = args.window if args.window else 30
        s_size = args.step if args.step else 2
        save_file = args.save_path if args.save_path else './data/rail_model_window.pkl'
        
        system = RailMonitorSystemWindow(window_size=w_size, step_size=s_size)

    # 检查数据路径
    if not os.path.exists(args.data_dir):
        print(f"\n❌ [错误] 找不到数据目录 '{args.data_dir}'，请检查路径。")
        return

    # 执行训练
    try:
        print("-" * 60)
        system.train(args.data_dir, save_path=save_file)
        
    except Exception as e:
        print(f"\n❌ [异常] 训练被中断: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()