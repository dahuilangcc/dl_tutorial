import torch
from torch import nn,optim

# 自定义简单神经网络类：一层Linear
class MyModel(nn.Module):
    #初始化
    def __init__(self):
        super(MyModel, self).__init__()
        #全连接层
        self.fc1 = nn.Linear(5,3)
        #参数初始化
        self.fc1.weight.data = torch.tensor(
            [
                [0.1,0.2,0.3],
                [0.4,0.5,0.6],
                [0.7,0.8,0.9],
                [1.0,1.1,1.2],
                [1.3,1.4,1.5]
            ]
        ).T
        self.fc1.bias.data = torch.tensor([1.0,2.0,3.0])
    #前向传播
    def forward(self,x):
        x = self.fc1(x)
        return x
#测试主流程
#1. 准备数据
X = torch.tensor([[1.0,2,3,4,5],[6,7,8,9,10]])
target = torch.zeros(2,3)
#2. 构造模型
model = MyModel()

#3. 定义损失函数和优化器
loss = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

#4.前向传播，计算输出预测值
output = model(X)
print(output)

#5.计算损失
loss_value = loss(output, target)
print(loss_value)

#6.反向传播
loss_value.backward()

#打印参数和梯度
for name, param in model.named_parameters():
    print(name)
    print(param)
    print(param.grad)