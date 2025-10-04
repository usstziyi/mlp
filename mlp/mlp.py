import torch
from torch import nn

# 标准 MLP 中的隐藏层 = 线性变换 + 非线性激活 → 整体是非线性的。

class SimpleMLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size,**kwargs):
        # 初始化父类 nn.Module
        super().__init__(**kwargs) # python 3 中，必须显式调用父类的 __init__ 方法
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # 定义隐藏层
        self.hidden = nn.Linear(self.input_size, self.hidden_size)
        # 定义输出层
        self.output = nn.Linear(self.hidden_size, self.output_size)
        # 定义激活函数
        self.activation = nn.ReLU()
    
    # X(B,G) -> hidden(B,H) -> output(B,O)
    def forward(self, x):
        # 前向传播
        # 1. 隐藏层
        # X(B,G) -> hidden(B,H)
        hidden = self.activation(self.hidden(x))
        # 2. 输出层
        # hidden(B,H) -> output(B,O)
        output = self.output(hidden)
        return output