import numpy as np
from common.functions import softmax,cross_entropy_error # 多分类任务的激活函数和损失函数
from common.gradient import numercial_gradient #利用数值微分计算梯度

#定义神经网络类
class SimpleNet:
    # 初始化
    def __init__(self):
        self.W = np.random.randn(2, 3)

    # 前向传播,传入X（特征为2）
    def forward(self, X):
        a = X @ self.W
        y = softmax(a)
        return y
    # 计算损失：传入x和t（正确解标签）
    def loss(self, X, t):
        y = self.forward(X)
        loss_value = cross_entropy_error(y, t)
        return loss_value

if __name__ == '__main__':
    # 1.定义数据（特征和标签）
    x = np.array([0.6,0.9])
    t = np.array([0,0,1])

    # 2.创建模型
    model = SimpleNet()
    # 单独定义函数，自变量是参数W
    loss_f = lambda W: model.loss(x, t)

    # 3. 计算损失函数对参数W的梯度
    grad_W = numercial_gradient(loss_f, model.W)
    print(grad_W)