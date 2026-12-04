import torch
import matplotlib.pyplot as plt
from torch import nn,optim      #引入模型，损失函数以及优化器
from torch.utils.data import TensorDataset, DataLoader # 数据集和数据加载器
# 1. 准备数据
# 1.1 定义一组样本点（x,y）,x形状(N,1)
x = torch.randn(100,1)
# 预设真实的w和b
w = torch.tensor(2.5)
b = torch.tensor(5.2)
noise = torch.randn(100,1)*0.1
y = w * x+ b + noise

#1.2 构建数据集
dataset = TensorDataset(x,y)
#print(dataset)

#1.3 数据加载器
dataloader = DataLoader(dataset=dataset, batch_size=10,shuffle=True)

#2构建模型
model = nn.Linear(in_features=1,out_features=1)
#3.损失函数和优化器
loss_fn = nn.MSELoss()
optimizer = optim.SGD(params = model.parameters(), lr=0.01)
#4.模型训练
#用列表保存每个epoch的平均训练损失
loss_list = []
epochs = 100
for epoch in range(epochs):
    total_loss = 0 #本轮迭代总损失
    for x_train, y_train in dataloader:
        #4.1 前向传播
        y_pred= model.forward(x_train)
        #4.2计算损失
        loss = loss_fn(y_pred, y_train)
        #4.3 反向传播
        loss.backward()
        #4.4更新参数
        optimizer.step()
        #4.5 梯度清理
        optimizer.zero_grad()

        #累加损失
        total_loss += loss.item()

    #本轮平均损失，保存到列表
    loss_list.append(total_loss/len(dataloader))
    #打印参数
    print("斜率为",model.weight)
    print("截距为",model.bias)
#画图
fig, ax = plt.subplots(1,2,figsize=(12,5))
ax[0].plot(loss_list)
ax[0].set_title('loss')
ax[0].set_xlabel('epoch')
ax[0].set_ylabel('loss')
#2.绘制拟合曲线
ax[1].scatter(x,y)

y_pred = model.forward(x).detach().squeeze().numpy()
ax[1].plot(x,y_pred,color='red')
plt.show()