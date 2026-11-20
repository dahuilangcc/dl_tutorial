from common.functions import sigmoid
import numpy as np
# 激活函数
class Relu:
    def __init__(self):
        #用属性记录哪些下x<=0
        self.mask = None
    # 前向传播
    def forward(self, x):
        self.mask = (x <=0)
        y = x.copy()
        y[self.mask] = 0
        return y
    #前向传播
    def backward(self, dy):
        dx = dy.copy()
        dx[self.mask] = 0
        return dx
class Sigmoid:
    #初始化
    def __init__(self):
        self.y = None
    #前向传播
    def forward(self, x):
        y = sigmoid(x)
        self.y = y
        return y
    # 反向传播
    def backward(self, dy):
        dx = dy * self.y * (1 - self.y)
        return dx
class Affine:
    def __init__(self,W,b):
        self.W = W
        self.b = b
        # 保存参数的梯度
        self.dW = None
        self.db = None
        #保存本层的输入X
        self.X = None
        self.x_shape = None
    #前向传播
    def forward(self, x):
        self.X_shape = x.shape
        self.X = x.reshape(x.shape[0],-1) #转换为二维形式
        y = self.X @ self.W + self.b
        return y
    # 反向传播
    def backward(self, dy):
        # 计算输入X的梯度（为向下一层传递）
        dX = dy @ self.W.T
        #计算参数的梯度
        self.dW = self.X.T @ dy
        self.db = np.sum(dy, axis=0)
        return dX.reshape(*self.x_shape)