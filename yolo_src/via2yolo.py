import json
import os
from PIL import Image

print("当前工作目录:", os.getcwd())


def convert_via_to_yolo(json_path, image_dir, output_dir, class_id=0):
    """
    将 VIA JSON 标注转换为 YOLO 格式的标签文件。

    参数:
        json_path (str): VIA JSON 文件路径。
        image_dir (str): 图像所在的目录（与 JSON 同一级）。
        output_dir (str): 输出标签文件的目录。
        class_id (int): 类别 ID。
    """
    os.makedirs(output_dir, exist_ok=True)

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    for img_id, ann in data.items():
        filename = ann['filename']
        img_path = os.path.join(image_dir, filename)
        if not os.path.exists(img_path):
            print(f"警告: 图像不存在，跳过: {img_path}")
            continue

        try:
            with Image.open(img_path) as img:
                w, h = img.size
        except Exception as e:
            print(f"无法读取图像 {img_path}: {e}")
            continue

        txt_lines = []
        for region in ann['regions']:
            shape = region['shape_attributes']
            shape_name = shape.get('name')

            if shape_name == 'polygon':
                xs = shape['all_points_x']
                ys = shape['all_points_y']
                xmin, xmax = min(xs), max(xs)
                ymin, ymax = min(ys), max(ys)

            elif shape_name == 'ellipse':
                cx = shape['cx']
                cy = shape['cy']
                rx = shape['rx']
                ry = shape['ry']
                xmin, xmax = cx - rx, cx + rx
                ymin, ymax = cy - ry, cy + ry

            elif shape_name == 'circle':
                cx = shape['cx']
                cy = shape['cy']
                r = shape['r']
                xmin, xmax = cx - r, cx + r
                ymin, ymax = cy - r, cy + r

            else:
                print(f"警告: 未知形状 '{shape_name}' 在 {filename} 中，跳过")
                continue

            # 归一化坐标
            center_x = (xmin + xmax) / 2.0 / w
            center_y = (ymin + ymax) / 2.0 / h
            box_w = (xmax - xmin) / w
            box_h = (ymax - ymin) / h

            # 截断到 [0,1]
            center_x = max(0.0, min(1.0, center_x))
            center_y = max(0.0, min(1.0, center_y))
            box_w = max(0.0, min(1.0, box_w))
            box_h = max(0.0, min(1.0, box_h))

            txt_lines.append(f"{class_id} {center_x:.6f} {center_y:.6f} {box_w:.6f} {box_h:.6f}")

        if txt_lines:
            txt_filename = os.path.splitext(filename)[0] + '.txt'
            txt_path = os.path.join(output_dir, txt_filename)
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(txt_lines))
            print(f"已生成: {txt_path}")
        else:
            print(f"图像 {filename} 没有有效标注，跳过")


if __name__ == "__main__":
    # 请根据您的实际路径修改
    base_dir = "datasets\\Br35H"   # Br35H 数据集根目录

    # 定义三个子目录
    subsets = [
        ("TRAIN", "annotations_train.json", "labels/train"),
        ("VAL",   "annotations_val.json",   "labels/val"),
        ("TEST",  "annotations_test.json",  "labels/test"),
    ]

    for img_subdir, json_name, label_subdir in subsets:
        image_dir = os.path.join(base_dir, img_subdir)       # 图像目录
        json_path = os.path.join(image_dir, json_name)       # JSON 文件路径
        output_dir = os.path.join(base_dir, label_subdir)    # 输出标签目录

        if not os.path.exists(json_path):
            print(f"警告: JSON 文件不存在，跳过: {json_path}")
            continue

        print(f"\n处理 {img_subdir} 集...")
        convert_via_to_yolo(json_path, image_dir, output_dir)

    print("\n所有转换完成！")