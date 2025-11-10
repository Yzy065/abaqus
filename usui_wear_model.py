#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Usui Wear Model for Abaqus 2D Cutting Simulation
计算基于Usui磨损模型的刀具节点磨损量

Usui磨损模型公式:
    dw/dt = A * P * V * exp(-B/T)

其中:
    dw/dt - 磨损率 (mm/s)
    A - 材料常数 (MPa^-1)
    B - 温度常数 (K)
    P - 接触压力 (MPa)
    V - 滑动速度 (mm/s)
    T - 接触温度 (K)
"""

import numpy as np
import sys
import os

class UsuiWearModel:
    """Usui磨损模型类"""

    def __init__(self, A=1.0e-5, B=3000.0, cutting_velocity=2000.0, initial_temp=293.0):
        """
        初始化Usui磨损模型

        参数:
            A (float): Usui模型材料常数 (MPa^-1), 默认 1.0e-5
            B (float): Usui模型温度常数 (K), 默认 3000.0
            cutting_velocity (float): 切削速度 (mm/s), 默认 2000.0
            initial_temp (float): 初始温度 (K), 默认 293.0

        常用材料参数参考:
            - 碳化物刀具切削钢材: A=1.0e-5 to 1.0e-4, B=2500-3500
            - 陶瓷刀具: A=1.0e-6 to 1.0e-5, B=3000-4000
        """
        self.A = A
        self.B = B
        self.cutting_velocity = cutting_velocity
        self.initial_temp = initial_temp

        print(f"Usui磨损模型初始化:")
        print(f"  材料常数 A = {self.A:.2e} MPa^-1")
        print(f"  温度常数 B = {self.B:.1f} K")
        print(f"  切削速度 V = {self.cutting_velocity:.1f} mm/s")
        print(f"  初始温度 T0 = {self.initial_temp:.1f} K")

    def calculate_wear_rate(self, pressure, temperature, velocity=None):
        """
        计算磨损率

        参数:
            pressure (float or array): 接触压力 (MPa)
            temperature (float or array): 接触温度 (K)
            velocity (float or array, optional): 滑动速度 (mm/s), 如果为None则使用切削速度

        返回:
            float or array: 磨损率 dw/dt (mm/s)
        """
        if velocity is None:
            velocity = self.cutting_velocity

        # 确保温度不为零，避免除零错误
        temperature = np.maximum(temperature, 1.0)

        # Usui模型: dw/dt = A * P * V * exp(-B/T)
        wear_rate = self.A * pressure * velocity * np.exp(-self.B / temperature)

        return wear_rate

    def calculate_wear_depth(self, pressure, temperature, time_step, velocity=None):
        """
        计算磨损深度

        参数:
            pressure (float or array): 接触压力 (MPa)
            temperature (float or array): 接触温度 (K)
            time_step (float): 时间步长 (s)
            velocity (float or array, optional): 滑动速度 (mm/s)

        返回:
            float or array: 磨损深度 dw (mm)
        """
        wear_rate = self.calculate_wear_rate(pressure, temperature, velocity)
        wear_depth = wear_rate * time_step

        return wear_depth

    def calculate_cumulative_wear(self, pressure_history, temperature_history,
                                   time_steps, velocity_history=None):
        """
        计算累积磨损量

        参数:
            pressure_history (array): 压力历史 (MPa), shape: (n_steps,) or (n_steps, n_nodes)
            temperature_history (array): 温度历史 (K), shape: (n_steps,) or (n_steps, n_nodes)
            time_steps (array): 时间步长数组 (s), shape: (n_steps,)
            velocity_history (array, optional): 速度历史 (mm/s)

        返回:
            array: 累积磨损深度 (mm)
        """
        pressure_history = np.array(pressure_history)
        temperature_history = np.array(temperature_history)
        time_steps = np.array(time_steps)

        if velocity_history is not None:
            velocity_history = np.array(velocity_history)

        cumulative_wear = np.zeros_like(pressure_history[0])

        for i, dt in enumerate(time_steps):
            P = pressure_history[i]
            T = temperature_history[i]
            V = velocity_history[i] if velocity_history is not None else None

            wear_increment = self.calculate_wear_depth(P, T, dt, V)
            cumulative_wear += wear_increment

        return cumulative_wear


class AbaqusWearCalculator:
    """Abaqus刀具磨损计算器"""

    def __init__(self, wear_model):
        """
        初始化Abaqus磨损计算器

        参数:
            wear_model (UsuiWearModel): Usui磨损模型实例
        """
        self.wear_model = wear_model
        self.node_data = {}

    def read_abaqus_output(self, filename):
        """
        读取Abaqus输出文件（CSV或文本格式）

        文件格式应包含列: Node, Pressure(MPa), Temperature(K), Time(s)

        参数:
            filename (str): 输出文件路径
        """
        try:
            # 尝试读取CSV文件
            data = np.genfromtxt(filename, delimiter=',', names=True,
                                dtype=None, encoding='utf-8')

            print(f"\n成功读取文件: {filename}")
            print(f"数据行数: {len(data)}")

            return data

        except Exception as e:
            print(f"读取文件错误: {e}")
            return None

    def read_from_odb(self, odb_path, instance_name='TOOL', step_name=None):
        """
        从Abaqus ODB文件读取数据

        参数:
            odb_path (str): ODB文件路径
            instance_name (str): 刀具实例名称
            step_name (str): 分析步名称，如果为None则使用最后一步

        返回:
            dict: 包含节点编号、压力、温度和时间的字典
        """
        try:
            from odbAccess import openOdb
            import abaqusConstants

            print(f"\n正在打开ODB文件: {odb_path}")
            odb = openOdb(odb_path, readOnly=True)

            # 获取分析步
            if step_name is None:
                step = odb.steps[odb.steps.keys()[-1]]
                step_name = odb.steps.keys()[-1]
            else:
                step = odb.steps[step_name]

            print(f"使用分析步: {step_name}")

            # 获取实例
            instance = odb.rootAssembly.instances[instance_name]

            # 提取数据
            node_data = {
                'nodes': [],
                'pressure': [],
                'temperature': [],
                'time': []
            }

            # 遍历所有帧
            for frame in step.frames:
                time = frame.frameValue

                # 提取压力（接触压力CPRESS或应力）
                if 'CPRESS' in frame.fieldOutputs:
                    pressure_field = frame.fieldOutputs['CPRESS']
                elif 'S' in frame.fieldOutputs:
                    # 使用Mises应力作为等效压力
                    stress_field = frame.fieldOutputs['S']
                    pressure_field = stress_field.getSubset(
                        position=abaqusConstants.INTEGRATION_POINT).getScalarField(
                        invariant=abaqusConstants.MISES)
                else:
                    print("警告: 未找到压力数据")
                    continue

                # 提取温度
                if 'NT11' in frame.fieldOutputs:
                    temp_field = frame.fieldOutputs['NT11']
                elif 'TEMP' in frame.fieldOutputs:
                    temp_field = frame.fieldOutputs['TEMP']
                else:
                    print("警告: 未找到温度数据")
                    continue

                # 提取节点值
                pressure_subset = pressure_field.getSubset(region=instance)
                temp_subset = temp_field.getSubset(region=instance)

                for value in pressure_subset.values:
                    node_label = value.nodeLabel
                    if node_label not in node_data['nodes']:
                        node_data['nodes'].append(node_label)

            odb.close()
            print(f"成功从ODB文件提取 {len(node_data['nodes'])} 个节点的数据")

            return node_data

        except ImportError:
            print("错误: 无法导入Abaqus odbAccess模块")
            print("请在Abaqus Python环境中运行此脚本，或使用CSV格式的输出文件")
            return None
        except Exception as e:
            print(f"读取ODB文件错误: {e}")
            return None

    def calculate_nodal_wear(self, node_id, pressure_data, temperature_data,
                            time_data, velocity_data=None):
        """
        计算单个节点的磨损

        参数:
            node_id (int): 节点编号
            pressure_data (array): 压力数据 (MPa)
            temperature_data (array): 温度数据 (K)
            time_data (array): 时间数据 (s)
            velocity_data (array, optional): 速度数据 (mm/s)

        返回:
            dict: 包含磨损信息的字典
        """
        # 计算时间步长
        time_steps = np.diff(time_data)
        if len(time_steps) == 0:
            time_steps = np.array([0.0])

        # 对于累积磨损，需要对齐数组长度
        if len(pressure_data) > len(time_steps):
            pressure_data = pressure_data[1:]
            temperature_data = temperature_data[1:]
            if velocity_data is not None:
                velocity_data = velocity_data[1:]

        # 计算累积磨损
        cumulative_wear = self.wear_model.calculate_cumulative_wear(
            pressure_data, temperature_data, time_steps, velocity_data
        )

        # 提取标量值
        if np.ndim(cumulative_wear) == 0:
            total_wear = float(cumulative_wear)
        elif np.isscalar(cumulative_wear):
            total_wear = cumulative_wear
        else:
            total_wear = cumulative_wear[-1]

        result = {
            'node_id': node_id,
            'total_wear': total_wear,
            'max_pressure': np.max(pressure_data),
            'max_temperature': np.max(temperature_data),
            'avg_pressure': np.mean(pressure_data),
            'avg_temperature': np.mean(temperature_data)
        }

        return result


def example_single_point_calculation():
    """示例：单点磨损计算"""
    print("\n" + "="*60)
    print("示例 1: 单点磨损计算")
    print("="*60)

    # 初始化Usui模型
    wear_model = UsuiWearModel(
        A=1.0e-5,           # 材料常数
        B=3000.0,           # 温度常数
        cutting_velocity=2000.0,  # 切削速度 mm/s
        initial_temp=293.0  # 初始温度 K
    )

    # 单点数据
    pressure = 500.0      # MPa
    temperature = 600.0   # K
    time_step = 0.001     # s

    # 计算磨损率和磨损深度
    wear_rate = wear_model.calculate_wear_rate(pressure, temperature)
    wear_depth = wear_model.calculate_wear_depth(pressure, temperature, time_step)

    print(f"\n单点计算结果:")
    print(f"  接触压力: {pressure:.1f} MPa")
    print(f"  接触温度: {temperature:.1f} K")
    print(f"  时间步长: {time_step:.4f} s")
    print(f"  磨损率: {wear_rate:.6e} mm/s")
    print(f"  磨损深度: {wear_depth:.6e} mm")


def example_nodal_wear_calculation():
    """示例：节点磨损历程计算"""
    print("\n" + "="*60)
    print("示例 2: 节点磨损历程计算")
    print("="*60)

    # 初始化Usui模型
    wear_model = UsuiWearModel(
        A=5.0e-6,
        B=2800.0,
        cutting_velocity=2000.0,
        initial_temp=293.0
    )

    # 模拟节点的压力和温度历程
    n_steps = 100
    time = np.linspace(0, 0.1, n_steps)  # 0.1秒

    # 模拟压力和温度随时间变化
    pressure_history = 300 + 200 * np.sin(2 * np.pi * 10 * time)  # MPa
    temperature_history = 400 + 300 * (1 - np.exp(-20 * time))    # K

    # 计算时间步长
    time_steps = np.diff(time)

    # 计算累积磨损
    cumulative_wear = wear_model.calculate_cumulative_wear(
        pressure_history[1:],
        temperature_history[1:],
        time_steps
    )

    total_wear = cumulative_wear if np.isscalar(cumulative_wear) else cumulative_wear

    print(f"\n节点磨损计算结果:")
    print(f"  模拟时间: {time[-1]:.3f} s")
    print(f"  时间步数: {n_steps}")
    print(f"  最大压力: {np.max(pressure_history):.1f} MPa")
    print(f"  最大温度: {np.max(temperature_history):.1f} K")
    print(f"  累积磨损: {total_wear:.6e} mm")


def example_multiple_nodes():
    """示例：多节点磨损计算"""
    print("\n" + "="*60)
    print("示例 3: 多节点磨损计算")
    print("="*60)

    # 初始化Usui模型和计算器
    wear_model = UsuiWearModel(
        A=1.0e-5,
        B=3000.0,
        cutting_velocity=2000.0,
        initial_temp=293.0
    )

    calculator = AbaqusWearCalculator(wear_model)

    # 模拟多个节点的数据
    n_nodes = 5
    n_steps = 50
    time = np.linspace(0, 0.05, n_steps)

    print(f"\n计算 {n_nodes} 个节点的磨损:")
    results = []

    for node_id in range(1, n_nodes + 1):
        # 每个节点不同的载荷条件
        pressure_data = 200 + node_id * 100 + 50 * np.sin(2 * np.pi * 5 * time)
        temperature_data = 350 + node_id * 50 + 100 * (1 - np.exp(-10 * time))

        result = calculator.calculate_nodal_wear(
            node_id,
            pressure_data,
            temperature_data,
            time
        )

        results.append(result)

        print(f"\n  节点 {result['node_id']}:")
        print(f"    累积磨损: {result['total_wear']:.6e} mm")
        print(f"    最大压力: {result['max_pressure']:.1f} MPa")
        print(f"    最大温度: {result['max_temperature']:.1f} K")
        print(f"    平均压力: {result['avg_pressure']:.1f} MPa")
        print(f"    平均温度: {result['avg_temperature']:.1f} K")


if __name__ == "__main__":
    print("Usui磨损模型 - Abaqus刀具磨损计算")
    print("="*60)

    # 运行示例
    example_single_point_calculation()
    example_nodal_wear_calculation()
    example_multiple_nodes()

    print("\n" + "="*60)
    print("所有示例计算完成!")
    print("="*60)
