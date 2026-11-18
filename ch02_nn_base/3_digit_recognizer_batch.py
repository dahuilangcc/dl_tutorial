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

# 定义变量
n = x.shape[0]
batch_size = 100
acc_cnt = 0

# 3.分批次前向传播（预测推理）
for i in range(0,n,batch_size):
    #3.1 从测试集中取出当前批次数据
    x_batch= x[i:i+batch_size]
    y_batch = y[i:i+batch_size]
    #3.2 前向传播
    y_proba= forward(network,x_batch)
    #3.3 将概率分布转换为分类标签
    y_pred = np.argmax(y_proba,axis=1)
    #3.4 跟正确标签对比，得到预测准确个数
    acc_cnt += np.sum(y_pred == y_batch)
# 4. 计算准确率
accuracy = acc_cnt / n
print(accuracy)