import cv2
import os

# ================= 配置区域 =================
VIDEO_PATH = "19c0ecc0c003532db80565c6f4e33d37.mp4"       # 你的视频文件路径
OUTPUT_FOLDER = "output_frames_2"      # 输出图片的文件夹名称
IMAGE_FORMAT = "jpg"                 # 图片格式 (jpg/png)
START_INDEX = 1                      # 起始编号 (比如从 001 开始)

# ================= 脚本逻辑 =================

# 1. 创建输出文件夹 (如果不存在)
if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)
    print(f"已创建文件夹: {OUTPUT_FOLDER}")
else:
    print(f"文件夹已存在: {OUTPUT_FOLDER}")

# 2. 打开视频
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print(f"错误: 无法打开视频 {VIDEO_PATH}")
    exit()

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"视频总帧数: {total_frames}")

# 3. 逐帧读取并保存
count = START_INDEX

print("开始导出...")

while True:
    ret, frame = cap.read()
    
    # 读不到帧说明视频结束了
    if not ret:
        break
    
    # 构造文件名: 001.jpg, 002.jpg ...
    # {:03d} 表示数字不足3位时，左边补0
    file_name = f"{count:03d}.{IMAGE_FORMAT}"
    save_path = os.path.join(OUTPUT_FOLDER, file_name)
    
    # 保存图片
    # quality 参数可选，用于控制 jpg 质量 (0-100)，默认95
    cv2.imwrite(save_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 100])
    
    # 打印进度 (每100帧显示一次，避免刷屏)
    if count % 50 == 0:
        print(f"已保存: {file_name}", end='\r')
        
    count += 1

# 4. 清理
cap.release()
print(f"\n导出完成！共生成 {count - START_INDEX} 张图片。")
print(f"图片保存在: ./{OUTPUT_FOLDER}/")