import os
import pandas as pd
import glob


def rename_csv_columns(input_file, output_file):
    """重命名 CSV 文件的列"""
    try:
        # 读取 CSV 文件
        df = pd.read_csv(input_file)

        # 原列名到目标列名的映射
        column_mapping = {
            "时间": "timestamp",
            "加速度X(g)": "ax",
            "加速度Y(g)": "ay",
            "加速度Z(g)": "az",
            "角速度X(°/s)": "gx",
            "角速度Y(°/s)": "gy",
            "角速度Z(°/s)": "gz",
            "gesture": "label"
        }

        # 检查必要列是否存在
        missing_columns = [col for col in column_mapping if col not in df.columns]
        if missing_columns:
            print(f"警告: {os.path.basename(input_file)} 缺少以下列: {missing_columns}")
            return False

        # 只保留需要的列
        df = df[list(column_mapping.keys())].copy()

        # 重命名列
        df.rename(columns=column_mapping, inplace=True)

        # 保存结果
        df.to_csv(output_file, index=False, encoding="utf-8-sig")

        print(f"✓ {os.path.basename(input_file)} -> {os.path.basename(output_file)}")
        return True

    except Exception as e:
        print(f"✗ 处理 {os.path.basename(input_file)} 时出错: {e}")
        return False


def process_all_files(input_dir="raw", output_dir="文件夹1"):
    """处理输入目录中的所有 CSV 文件"""

    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 获取所有 CSV 文件
    input_files = glob.glob(os.path.join(input_dir, "*.csv"))

    if not input_files:
        print(f"在 {input_dir} 目录中没有找到 CSV 文件")
        return

    print(f"找到 {len(input_files)} 个 CSV 文件需要处理")
    print("-" * 50)

    success_count = 0
    failed_count = 0

    # 处理每个文件
    for input_file in input_files:
        # 生成输出文件名（保持原文件名）
        filename = os.path.basename(input_file)
        output_file = os.path.join(output_dir, filename)

        # 处理文件
        if rename_csv_columns(input_file, output_file):
            success_count += 1
        else:
            failed_count += 1

    print("-" * 50)
    print(f"处理完成: {success_count} 个成功, {failed_count} 个失败")
    print(f"结果保存在: {output_dir}")


if __name__ == "__main__":
    process_all_files("raw", "1")