import torch
import torch.optim as optim #导入pytorch优化器模块
import matplotlib.pyplot as plt
import numpy as np

from gradient_descent import gradient_descent
# 定义梯度下降函数：传入初始点、优化器、迭代次数、返回更新轨迹
#测试流程
#1. 初始化参数 x
x = torch.tensor([-7.0,2.0],requires_grad = True)

#2.定义超参数
lr = 0.1
n_iters = 500

#3.对比两种优化器
#3.1SGD
x_clone = x.clone().detach().requires_grad_(True)
optimizer = optim.SGD([x_clone],lr=lr)
x0_list,x1_list = gradient_descent(x_clone,optimizer,n_iters)
#画图
plt.plot(x0_list,x1_list,color='red')

    #3.2 Adam
x_clone = x.clone().detach().requires_grad_(True)
optimizer = optim.Adam([x_clone],lr=lr,betas=(0.9,0.999))
x0_list,x1_list = gradient_descent(x_clone,optimizer,n_iters)
#画图
plt.plot(x0_list,x1_list,color='blue')

#画出等高线
x0,x1 = np.meshgrid(np.linspace(-7,7,100),np.linspace(-2,2,100))
y = 0.05 * x0**2 + x1**2
plt.contour(x0,x1,y,colors="gray",levels=30)
plt.legend(['SGD','Adam  '])
plt.show()
