#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从CSV文件计算Usui磨损
使用示例数据计算刀具节点磨损量
"""

import numpy as np
import sys
from usui_wear_model import UsuiWearModel, AbaqusWearCalculator


def read_csv_data(filename):
    """
    读取CSV格式的刀具数据

    参数:
        filename (str): CSV文件路径

    返回:
        dict: 包含节点编号及其对应数据的字典
    """
    try:
        # 读取CSV文件
        data = np.genfromtxt(filename, delimiter=',', names=True,
                            dtype=None, encoding='utf-8')

        # 按节点组织数据
        node_data = {}

        for row in data:
            node_id = int(row['Node'])

            if node_id not in node_data:
                node_data[node_id] = {
                    'pressure': [],
                    'temperature': [],
                    'time': []
                }

            node_data[node_id]['pressure'].append(float(row['Pressure']))
            node_data[node_id]['temperature'].append(float(row['Temperature']))
            node_data[node_id]['time'].append(float(row['Time']))

        # 转换为numpy数组
        for node_id in node_data:
            node_data[node_id]['pressure'] = np.array(node_data[node_id]['pressure'])
            node_data[node_id]['temperature'] = np.array(node_data[node_id]['temperature'])
            node_data[node_id]['time'] = np.array(node_data[node_id]['time'])

        return node_data

    except Exception as e:
        print(f"读取CSV文件错误: {e}")
        return None


def main():
    """主函数"""
    print("="*70)
    print("Usui磨损模型计算 - 从CSV文件读取数据")
    print("="*70)

    # CSV文件路径（可以从命令行参数获取）
    if len(sys.argv) > 1:
        csv_file = sys.argv[1]
    else:
        csv_file = 'example_tool_data.csv'

    print(f"\n读取文件: {csv_file}")

    # 读取CSV数据
    node_data = read_csv_data(csv_file)

    if node_data is None:
        print("错误: 无法读取CSV文件")
        return

    print(f"成功读取数据，共 {len(node_data)} 个节点")

    # 初始化Usui磨损模型
    # 这里使用典型的硬质合金刀具切削钢材的参数
    print("\n" + "-"*70)
    wear_model = UsuiWearModel(
        A=1.0e-5,              # 材料常数 (MPa^-1)
        B=3000.0,              # 温度常数 (K)
        cutting_velocity=2000.0,  # 切削速度 (mm/s)
        initial_temp=293.0     # 初始温度 (K)
    )
    print("-"*70)

    # 创建磨损计算器
    calculator = AbaqusWearCalculator(wear_model)

    # 计算每个节点的磨损
    print("\n" + "="*70)
    print("节点磨损计算结果")
    print("="*70)

    results = []

    for node_id in sorted(node_data.keys()):
        data = node_data[node_id]

        result = calculator.calculate_nodal_wear(
            node_id=node_id,
            pressure_data=data['pressure'],
            temperature_data=data['temperature'],
            time_data=data['time']
        )

        results.append(result)

        print(f"\n节点 {result['node_id']}:")
        print(f"  {'='*66}")
        print(f"  累积磨损深度:    {result['total_wear']:.6e} mm")
        print(f"  最大接触压力:    {result['max_pressure']:.2f} MPa")
        print(f"  最大接触温度:    {result['max_temperature']:.2f} K ({result['max_temperature']-273.15:.2f} °C)")
        print(f"  平均接触压力:    {result['avg_pressure']:.2f} MPa")
        print(f"  平均接触温度:    {result['avg_temperature']:.2f} K ({result['avg_temperature']-273.15:.2f} °C)")
        print(f"  数据点数:        {len(data['time'])}")
        print(f"  时间范围:        {data['time'][0]:.6f} ~ {data['time'][-1]:.6f} s")

    # 汇总统计
    print("\n" + "="*70)
    print("汇总统计")
    print("="*70)

    total_wear_values = [r['total_wear'] for r in results]
    max_wear_idx = np.argmax(total_wear_values)
    min_wear_idx = np.argmin(total_wear_values)

    print(f"\n总节点数:          {len(results)}")
    print(f"平均磨损深度:      {np.mean(total_wear_values):.6e} mm")
    print(f"最大磨损深度:      {total_wear_values[max_wear_idx]:.6e} mm (节点 {results[max_wear_idx]['node_id']})")
    print(f"最小磨损深度:      {total_wear_values[min_wear_idx]:.6e} mm (节点 {results[min_wear_idx]['node_id']})")
    print(f"磨损深度标准差:    {np.std(total_wear_values):.6e} mm")

    # 保存结果到文件
    output_file = csv_file.replace('.csv', '_wear_results.csv')

    try:
        with open(output_file, 'w') as f:
            f.write("Node,Total_Wear_mm,Max_Pressure_MPa,Max_Temperature_K,Avg_Pressure_MPa,Avg_Temperature_K\n")
            for r in results:
                f.write(f"{r['node_id']},{r['total_wear']:.6e},{r['max_pressure']:.2f},"
                       f"{r['max_temperature']:.2f},{r['avg_pressure']:.2f},{r['avg_temperature']:.2f}\n")

        print(f"\n结果已保存到: {output_file}")

    except Exception as e:
        print(f"\n警告: 无法保存结果文件: {e}")

    print("\n" + "="*70)
    print("计算完成!")
    print("="*70)


if __name__ == "__main__":
    main()
