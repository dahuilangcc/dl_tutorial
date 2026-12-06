import torch
import torch.nn as nn
#1.定义数据
x = torch.randn(10,3)

#2. 构建模型
model = nn.Sequential(
    nn.Linear(3, 4),
    nn.Tanh(),
    nn.Linear(4, 4),
    nn.ReLU(),
    nn.Linear(4, 2),
    nn.Softmax(dim=1),
)
#3.参数初始化
def init_params(layer):
    #判断如果是线性层，就执行初始化
    if isinstance(layer, nn.Linear):
        nn.init.xavier_uniform(layer.weight)
        nn.init.constant_(layer.bias, 0.01)
model.apply()

# 4. 前向传播
output = model(x)
print(output)