# Usui磨损模型 - Abaqus刀具磨损计算

基于Usui磨损模型计算Abaqus二维切削仿真中的刀具节点磨损量。

## 磨损模型公式

Usui磨损模型是切削仿真中广泛使用的刀具磨损预测模型：

```
dw/dt = A × P × V × exp(-B/T)
```

其中：
- `dw/dt` - 磨损率 (mm/s)
- `A` - 材料常数 (MPa⁻¹)
- `B` - 温度常数 (K)
- `P` - 接触压力 (MPa)
- `V` - 滑动速度 (mm/s)
- `T` - 接触温度 (K)

## 功能特点

- ✅ 实现完整的Usui磨损模型计算
- ✅ 支持单点瞬时磨损计算
- ✅ 支持节点历程累积磨损计算
- ✅ 支持多节点批量计算
- ✅ 可读取Abaqus ODB文件（需要Abaqus Python环境）
- ✅ 可读取CSV格式的导出数据
- ✅ 提供详细的计算示例

## 使用方法

### 1. 基本使用示例

#### 单点磨损计算

```python
from usui_wear_model import UsuiWearModel

# 初始化磨损模型
wear_model = UsuiWearModel(
    A=1.0e-5,              # 材料常数
    B=3000.0,              # 温度常数
    cutting_velocity=2000.0,  # 切削速度 mm/s
    initial_temp=293.0     # 初始温度 K
)

# 计算单点磨损
pressure = 500.0      # MPa
temperature = 600.0   # K
time_step = 0.001     # s

wear_rate = wear_model.calculate_wear_rate(pressure, temperature)
wear_depth = wear_model.calculate_wear_depth(pressure, temperature, time_step)

print(f"磨损率: {wear_rate:.6e} mm/s")
print(f"磨损深度: {wear_depth:.6e} mm")
```

#### 节点历程磨损计算

```python
import numpy as np

# 节点的压力和温度历程数据
n_steps = 100
time = np.linspace(0, 0.1, n_steps)
pressure_history = np.array([...])     # MPa
temperature_history = np.array([...])  # K

# 计算累积磨损
time_steps = np.diff(time)
cumulative_wear = wear_model.calculate_cumulative_wear(
    pressure_history[1:],
    temperature_history[1:],
    time_steps
)

print(f"累积磨损: {cumulative_wear:.6e} mm")
```

### 2. 使用Abaqus输出数据

#### 方法A: 从CSV文件读取

从Abaqus中导出刀具节点的压力、温度和时间数据为CSV格式：

```python
from usui_wear_model import UsuiWearModel, AbaqusWearCalculator

# 初始化
wear_model = UsuiWearModel(A=1.0e-5, B=3000.0, cutting_velocity=2000.0)
calculator = AbaqusWearCalculator(wear_model)

# 读取CSV文件（格式: Node, Pressure, Temperature, Time）
data = calculator.read_abaqus_output('tool_output.csv')

# 计算节点磨损
result = calculator.calculate_nodal_wear(
    node_id=1,
    pressure_data=data['Pressure'],
    temperature_data=data['Temperature'],
    time_data=data['Time']
)

print(f"节点 {result['node_id']} 累积磨损: {result['total_wear']:.6e} mm")
```

#### 方法B: 从ODB文件直接读取

需要在Abaqus Python环境中运行：

```bash
abaqus python usui_wear_model.py
```

或在脚本中：

```python
# 从ODB文件读取
node_data = calculator.read_from_odb(
    odb_path='cutting_simulation.odb',
    instance_name='TOOL',
    step_name='Step-1'
)
```

### 3. 运行内置示例

```bash
python usui_wear_model.py
```

这将运行三个示例：
1. 单点磨损计算
2. 节点磨损历程计算
3. 多节点磨损计算

## 参数设置指南

### Usui模型参数 (A, B)

不同刀具-工件材料组合的推荐参数：

| 刀具材料 | 工件材料 | A (MPa⁻¹) | B (K) |
|---------|---------|-----------|-------|
| 硬质合金 | 碳钢 | 1.0e-5 ~ 5.0e-5 | 2500 ~ 3000 |
| 硬质合金 | 不锈钢 | 5.0e-6 ~ 2.0e-5 | 2800 ~ 3200 |
| 陶瓷 | 钢材 | 1.0e-6 ~ 5.0e-6 | 3000 ~ 4000 |
| 涂层刀具 | 钢材 | 5.0e-7 ~ 5.0e-6 | 3500 ~ 4500 |

**注意**: 这些参数需要通过实验或文献数据来校准以获得准确结果。

### 切削条件

- **切削速度 (V)**: 根据实际切削条件设置，示例使用 2000 mm/s
- **初始温度 (T₀)**: 通常设为室温 293 K (20°C)

## 输出结果说明

计算结果包含以下信息：

```python
{
    'node_id': 节点编号,
    'total_wear': 累积磨损深度 (mm),
    'max_pressure': 最大接触压力 (MPa),
    'max_temperature': 最大接触温度 (K),
    'avg_pressure': 平均接触压力 (MPa),
    'avg_temperature': 平均接触温度 (K)
}
```

## CSV文件格式要求

如果使用CSV文件输入，文件格式应为：

```csv
Node,Pressure,Temperature,Time
1,450.5,580.3,0.001
1,460.2,595.1,0.002
1,455.8,600.5,0.003
...
```

列说明：
- `Node`: 节点编号
- `Pressure`: 接触压力 (MPa)
- `Temperature`: 接触温度 (K)
- `Time`: 时间 (s)

## 依赖要求

```
numpy >= 1.18.0
```

可选（用于ODB文件读取）：
- Abaqus Python环境 (包含 odbAccess 模块)

## 注意事项

1. **单位一致性**: 确保输入数据单位正确
   - 压力: MPa
   - 温度: K
   - 速度: mm/s
   - 时间: s

2. **参数校准**: Usui模型参数需要根据具体材料进行校准

3. **温度限制**: 模型会自动处理温度最小值（≥1K）以避免数值错误

4. **ODB文件读取**: 需要在Abaqus Python环境中运行

## 进阶使用

### 自定义速度场

如果节点的滑动速度随时间变化：

```python
velocity_history = np.array([...])  # mm/s

cumulative_wear = wear_model.calculate_cumulative_wear(
    pressure_history,
    temperature_history,
    time_steps,
    velocity_history=velocity_history
)
```

### 批量处理多个节点

```python
for node_id in tool_node_list:
    # 提取该节点的数据
    node_pressure = extract_node_data(pressure_data, node_id)
    node_temperature = extract_node_data(temperature_data, node_id)

    # 计算磨损
    result = calculator.calculate_nodal_wear(
        node_id, node_pressure, node_temperature, time_data
    )

    # 保存结果
    save_result(result)
```

## 参考文献

1. Usui, E., Shirakashi, T., & Kitagawa, T. (1984). Analytical prediction of cutting tool wear. Wear, 100(1-3), 129-151.

2. Yen, Y. C., Söhner, J., Lilly, B., & Altan, T. (2004). Estimation of tool wear in orthogonal cutting using the finite element analysis. Journal of Materials Processing Technology, 146(1), 82-91.

## 许可

MIT License

## 作者

Created for Abaqus cutting simulation tool wear analysis
