# MLP 项目

本项目使用 PyTorch 实现了多层感知机（MLP）神经网络，包括标准 MLP 和带有 Dropout 正则化的 MLP。

## 项目结构

- `mlp/`：包含 MLP 实现
  - `mlp.py`：标准 MLP 实现
  - `mlp_dropout.py`：带 Dropout 层的 MLP 实现
- `common/`：工具类和函数
  - `accumulator.py`：用于累加指标的 Accumulator 类
  - `animator.py`：用于绘制训练进度的 Animator 类
  - `timer.py`：用于测量执行时间的 Timer 类
- `test_mlp.py`：标准 MLP 的训练和测试代码
- `test_mlp_dropout.py`：带 Dropout 的 MLP 的训练和测试代码

## 模型

### SimpleMLP
一个具有一个隐藏层的标准多层感知机。

- 输入层：展平输入数据
- 隐藏层：线性变换 + ReLU 激活函数
- 输出层：线性变换

### SimpleMLPDropout
一个具有两个隐藏层和 Dropout 正则化的 MLP。

- 输入层：展平输入数据
- 第一个隐藏层：线性变换 + ReLU 激活函数 + Dropout
- 第二个隐藏层：线性变换 + ReLU 激活函数 + Dropout
- 输出层：线性变换

## 使用方法

要训练和测试模型，请运行相应的测试文件：

```bash
python test_mlp.py
python test_mlp_dropout.py
```

## 依赖项

- Python 3.x
- PyTorch
- Matplotlib
- d2l（Dive into Deep Learning 库）