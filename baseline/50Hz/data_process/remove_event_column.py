#!/usr/bin/env python3
import pandas as pd
import sys

def remove_event_column(input_file, output_file=None):
    """
    删除CSV文件中的event列

    Args:
        input_file: 输入CSV文件路径
        output_file: 输出CSV文件路径，如果为None则覆盖原文件
    """
    if output_file is None:
        output_file = input_file

    print(f"读取文件: {input_file}")

    # 读取CSV文件
    df = pd.read_csv(input_file)

    print(f"原始数据形状: {df.shape}")
    print(f"原始列名: {list(df.columns)}")

    # 检查event列是否存在
    if 'event' in df.columns:
        # 删除event列
        df = df.drop(columns=['event'])
        print(f"已删除 'event' 列")
    else:
        print(f"警告: 'event' 列不存在于文件中")
        print(f"可用列: {list(df.columns)}")
        return

    print(f"新数据形状: {df.shape}")
    print(f"新列名: {list(df.columns)}")

    # 保存到新文件
    df.to_csv(output_file, index=False)
    print(f"文件已保存到: {output_file}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python remove_event_column.py <input_csv> [output_csv]")
        print("如果未指定output_csv，将覆盖原文件")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None

    remove_event_column(input_file, output_file)