import torch
from torch import nn

# 标准 MLP 中的隐藏层 = 线性变换 + 非线性激活 → 整体是非线性的。

class SimpleMLPDropout(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, dropout_prob1=0.5, dropout_prob2=0.5, **kwargs):
        # 初始化父类 nn.Module
        super().__init__(**kwargs) # python 3 中，必须显式调用父类的 __init__ 方法
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # 定义展平层
        self.flatten = nn.Flatten()
        # 定义第一层隐藏层
        self.hidden1 = nn.Linear(self.input_size, self.hidden_size)
        self.activation1 = nn.ReLU() # 第一层隐藏层使用 ReLU 激活函数
        self.dropout1 = nn.Dropout(dropout_prob1)  # 第一层隐藏层后添加 dropout 层
        # 定义第二层隐藏层
        self.hidden2 = nn.Linear(self.hidden_size, self.hidden_size)
        self.activation2 = nn.ReLU() # 第二层隐藏层使用 ReLU 激活函数
        self.dropout2 = nn.Dropout(dropout_prob2)  # 第二层隐藏层后添加 dropout 层
        # 定义输出层
        self.output = nn.Linear(self.hidden_size, self.output_size)
        
    
    # X(B,G) -> hidden1(B,H) -> hidden2(B,H) -> output(B,O)
    def forward(self, x):
        # 前向传播
        # 1. 展平层
        # X(B,C,H,W) -> X(B,G)
        x = self.flatten(x)
        # 2. 第一层隐藏层
        # X(B,G) -> hidden1(B,H)
        x = self.activation1(self.hidden1(x))
        x = self.dropout1(x)
        # 3. 第二层隐藏层
        # hidden1(B,H) -> hidden2(B,H)
        x = self.activation2(self.hidden2(x))
        x = self.dropout2(x)
        # 4. 输出层
        # hidden2(B,H) -> output(B,O)
        output = self.output(x)
        return output