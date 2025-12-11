import pandas as pd
import os

def clean_csv(file_path, output_path=None):
    # 1. 读取 CSV 文件
    try:
        # index_col=False 防止某些格式错误的CSV把第一列当索引
        df = pd.read_csv(file_path, index_col=False) 
    except Exception as e:
        print(f"❌ 读取文件失败: {e}")
        return

    # 2. 清洗列名（去除前后空格，防止 ' 加速度X(g)' 这种带空格的情况匹配不上）
    df.columns = [c.strip() for c in df.columns]

    # 3. 定义需要检查的“全0”列
    # 注意：我修正了你描述中的 "速度X(°/s)" 为 "角速度X(°/s)" 以匹配常见的表头
    check_columns = [
        '角速度X(°/s)', '角速度Y(°/s)', '角速度Z(°/s)',
        'X速度幅值(mm/s)', 'Y速度幅值(mm/s)', 'Z速度幅值(mm/s)',
        'X轴振动角度(°)', 'Y轴振动角度(°)', 'Z轴振动角度(°)',
        'X位移幅值(um)', 'Y位移幅值(um)', 'Z位移幅值(um)',
        'X振动频率(Hz/s)', 'Y振动频率(Hz/s)', 'Z振动频率(Hz/s)'
    ]

    # 验证这些列是否真的存在于CSV中，防止报错
    existing_cols = [c for c in check_columns if c in df.columns]
    
    if len(existing_cols) < len(check_columns):
        missing = set(check_columns) - set(existing_cols)
        print(f"⚠️ 警告: 以下列在文件中未找到，将被跳过检查: {missing}")

    print(f"📊 原始数据行数: {len(df)}")

    # 4. 核心逻辑：筛选数据
    # df[existing_cols] == 0 : 检查这些列是否为0 (Pandas会自动处理 0, 0.0, 0.000 的比较)
    # .all(axis=1) : 只有当这一行的所有指定列 *都* 是 True (即都为0) 时，结果才为 True
    # ~ : 取反，即保留那些 "不全是0" 的行
    condition = (df[existing_cols] == 0).all(axis=1)
    df_cleaned = df[~condition]

    # 5. 保存结果
    if output_path is None:
        # 默认在原文件名后加 _cleaned
        base, ext = os.path.splitext(file_path)
        output_path = f"{base}_cleaned{ext}"

    df_cleaned.to_csv(output_path, index=False, encoding='utf-8-sig') # utf-8-sig 防止中文乱码
    
    print(f"✅ 清洗完成！")
    print(f"   - 删除行数: {len(df) - len(df_cleaned)}")
    print(f"   - 剩余行数: {len(df_cleaned)}")
    print(f"   - 保存路径: {output_path}")

# --- 使用示例 ---
if __name__ == "__main__":
    # 替换成你的文件路径
    target_file = "./train_data/1_person/data_20251203_105626.csv" 
    
    if os.path.exists(target_file):
        clean_csv(target_file)
    else:
        print(f"未找到文件: {target_file}，请修改脚本中的路径。")