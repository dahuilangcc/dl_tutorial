import numpy as np
#阶跃函数
def step_function1(x):
    if x > 0:
        return 1
    else:
        return 0

def step_function2(x):
    return np.array(x >0,dtype = int)

# Sigmoid函数
def sigmoid(x):
    return 1/(1+np.exp(-x))
def relu(x):
    return np.maximum(0,x)
def softmax(x):
    x = x.T
    x = x - np.max(x, axis = 0)
    y = np.exp(x) / np.sum(np.exp(x), axis = 0)
    return y.T
def identity(x):
    return x
if __name__ == '__main__':
    x1 = np.array([1,2000,3,4,5,-1,-2,-3,-4,-5])
    x2 = np.array([[1,-2,3,],[-5,8,4]])
    print(step_function2(x2))
    print(sigmoid(x1))
    print(relu(x2))
    print(softmax(x1))