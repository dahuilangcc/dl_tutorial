import torch
import torch.optim as optim #导入pytorch优化器模块
import matplotlib.pyplot as plt
import numpy as np
from gradient_descent import f
from torch.optim.lr_scheduler import StepLR # 学习率衰减调度器
from torch.optim.lr_scheduler import MultiStepLR

plt.rcParams['font.sans-serif'] = ['KaiTi']
plt.rcParams['axes.unicode_minus'] = False
# 定义梯度下降函数：传入初始点、优化器、迭代次数、返回更新轨迹
#测试流程
#1. 初始化参数 x
x = torch.tensor([-7.0,2.0],requires_grad = True)

#2.定义超参数
lr = 0.9
n_iters = 500

#3.定义优化器SGD
optimizer = optim.SGD([x],lr=lr)

#4.定义学习率调度器
scheduler = MultiStepLR(optimizer,milestones=[10,50,200],gamma=0.7)

# 用列表保存更新点坐标
x0_list = []
x1_list = []
lr_list = []
# 循环迭代，用梯度下降的方式更新参数
for i in range(n_iters):
    # 先保存当前点坐标
    x0_list.append(x[0].detach().numpy().copy())
    x1_list.append(x[1].detach().numpy().copy())
    # 保存学习率
    lr_list.append(optimizer.param_groups[0]['lr'])
    # 1. 前向传播（并计算损失）
    y = f(x)
    # 2.反向传播
    y.backward()
    # 3.更新参数
    optimizer.step()
    # 4.梯度清零
    optimizer.zero_grad()

    #5.更新学习率
    scheduler.step()

x0_list.append(x[0].detach().numpy().copy())
x1_list.append(x[1].detach().numpy().copy())
#画图
fig,ax = plt.subplots(1,2,figsize=(12,4))

#1. 画出梯度下降轨迹
ax[0].plot(x0_list,x1_list,label="red")
#画出等高线
x0,x1 = np.meshgrid(np.linspace(-7,7,100),np.linspace(-2,2,100))
y = 0.05 * x0**2 + x1**2
ax[0].contour(x0,x1,y,colors="gray",levels=30)
ax[0].set_title(["梯度下降过程"])

#2.画出学习率衰减曲线
ax[1].plot(lr_list,color = "k")
ax[1].set_title("学习率衰减")
plt.show()
