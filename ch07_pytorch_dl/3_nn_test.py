import torch
import torch.nn as nn

# 自定义神经网络类
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        #定义各层
        self.linear1=nn.Linear(3,4)
        self.linear2=nn.Linear(4,4)
        self.out = nn.Linear(4,2)
        # 参数初始化
        nn.init.xavier_normal_(self.linear1.weight)
        nn.init.kaiming_normal_(self.linear2.weight)
    def forward(self, x):
        #第一层传播
        x = self.linear1(x)
        x = torch.tanh(x)
        #第二层传播
        x = self.linear2(x)
        x = torch.relu(x)
        #输出层
        x = self.out(x)
        x = torch.softmax(x,dim=1)
        return x
if __name__ == '__main__':
    # 1.定义数据
    x = torch.randn(10,3)
    #2.定义模型
    model = Model()
    #3.前向传播
    output=model(x)
    print(output)
    print(output.shape)

    #4.查看模型参数
    #4.1逐层查看
    # print(model.linear1.weight)
    # print(model.linear1.bias)
    # print()
    #4.2 调用方法遍历所有参数
    for param in model.parameters():
        print(param)
        print()
    for name,param in model.named_parameters():
        print(name,param)
        print()
    #4.3调用state_dict查看状态字典
    print("模型参数字典：\n",model.state_dict())

    from torchsummary import summary
    summary(model,input_size=(3,),batch_size=10,device='cpu')