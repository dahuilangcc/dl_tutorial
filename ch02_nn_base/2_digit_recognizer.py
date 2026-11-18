import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split #切分数据集
from sklearn.preprocessing import MinMaxScaler #归一化
from common.functions import sigmoid,softmax #激活函数

#获取数据
    #1.加载数据集
def get_data():
    dataset=pd.read_csv("../data/train.csv")
    #2.划分数据集
    X = dataset.drop("label",axis=1)
    y = dataset["label"]
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    #3. 特征工程（归一化）
    scaler = MinMaxScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)
    return x_test, y_test
# 初始化神经网络模型
def init_network():
    # 从文件中加载模型参数
    network = joblib.load("../data/nn_sample")
    return network
# 前向传播
def forward(network,x):
    W1,W2,W3 = network['W1'],network['W2'],network['W3']
    b1,b2,b3 = network['b1'],network['b2'],network['b3']
    print(W1.shape)
    print(W2.shape)
    print(W3.shape)
    print(b1.shape)
    print(b2.shape)
    print(b3.shape)
    #按层依次传递
    #第一层
    a1 = x @ W1 + b1
    z1 = sigmoid(a1)
    #第二层
    a2 = z1 @ W2 + b2
    z2 = sigmoid(a2)
    #输出层
    a3 = z2 @ W3 + b3
    y = softmax(a3)
    return y

#主流程
#1.获取测试数据
x,y = get_data()

#2.加载模型
network = init_network()

#3.预测（前向传播，推理）
y_prob = forward(network,x)
print(y_prob.shape)

#4. 将分类概率转换为分类标签
y_pred = np.argmax(y_prob,axis=1)
print(y_pred.shape)

#5 评估，计算准确率
acc_cnt = np.sum(y == y_pred)
accuracy = acc_cnt/len(y)
print(accuracy)