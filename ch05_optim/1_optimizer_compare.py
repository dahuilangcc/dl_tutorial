from collections import OrderedDict

import numpy as np
import matplotlib.pyplot as plt
from common.optimizers import *
# 定义目标函数f(x,y) = x^2 / 20  + y^2
def f(x,y):
    return x**2/20 + y**2
# 求梯度函数，返回梯度向量
def grad_f(x,y):
    return x/10 , 2*y
#定义初始参数（点坐标）
init_p = (-7.0,2.0)

# 定义参数和梯度字典
params,grads = {},{}
params['x'],params['y'] = init_p

#定义优化器列表（有序字典）
optimizers = OrderedDict()
optimizers['SGD'] = SGD(lr=0.9)
optimizers['Momentum'] = Momentum(lr=0.085)
optimizers['AdaGrad'] = AdaGrad(lr=1.5)
optimizers['Adam'] = Adam(lr=0.5,alpha1=0.5)

idx = 1
iterations = 30
#遍历优化器，执行相同的梯度下降流程
for key in optimizers:
    optimizer = optimizers[key]
    #定义保存点轨迹的列表
    x_history, y_history = [], []

    #1. 定义初始点
    params['x'],params['y'] = init_p

    #循环迭代
    for i in range(iterations):
        x_history.append(params['x'])
        y_history.append(params['y'])
        #2.计算梯度
        grads['x'],grads['y'] = grad_f(params['x'],params['y'])
        #3.更新参数
        optimizer.update(params,grads)

    #画图
    x = np.arange(-10,10,0.01)
    y = np.arange(-5,5,0.01)
    X,Y = np.meshgrid(x,y)
    Z = f(X,Y)
    plt.subplot(2,2,idx)
    idx += 1
    plt.contour(X,Y,Z)
    plt.plot(0,0,'+')
    plt.plot(x_history,y_history,'o-',color='r',markersize=2,label=key)
    plt.legend(loc='best')
plt.show()