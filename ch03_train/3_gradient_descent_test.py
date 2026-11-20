import numpy as np
import matplotlib.pyplot as plt
from common.gradient import gradient_descent

#定义目标函数（二元）
def f(x):
    return x[0] ** 2 + x[1] ** 2

#测试主流程
#1.定义初始参数x
init_x = np.array([-3.0, 4.0])

#2.定义超参数
lr = 0.1
iterations = 200

#3.梯度下降，计算最小值点
x,x_history = gradient_descent(f, init_x, lr, iterations)
print(x_history)
print("最小值点为：",x)

# 画图
plt.plot([-5,5],[0,0],"--b")
plt.plot([0,0],[-5,5],"--b")
plt.scatter(x_history[:,0],x_history[:,1])
plt.xlabel("x1")
plt.ylabel("x2")
plt.show()
