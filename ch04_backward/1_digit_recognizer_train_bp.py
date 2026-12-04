import numpy as np
import matplotlib.pyplot as plt
from common.load_data import get_data
from two_layer_net import TwoLayerNet

#1.载数据
x_train, x_test, y_train, y_test = get_data()
print(x_train.shape, x_test.shape, y_train.shape, y_test.shape)

# 2.创建模型
model = TwoLayerNet(input_size=x_train.shape[1], hidden_size=50,output_size=10)

# 3. 设置超参数
lr = 0.1
batch_size = 100
num_epochs = 10 #迭代轮次

n = x_train.shape[0] #训练样本总数
iter_per_epoch = np.ceil(n / batch_size) #每个轮次中的迭代次数
iterations = int(num_epochs * iter_per_epoch)

#用列表保存训练过程中的损失值，以及训练和测试准确率
train_loss_list = []
test_acc_list = []
train_acc_list = []

# 4. 梯度下降法：循环迭代，更新参数（训练模型）
for i in range(iterations):
    # 4.1随机选取一小批样本
    batch_index = np.random.choice(n, batch_size)
    x_batch = x_train[batch_index]
    t_batch = y_train[batch_index]
    #4.2计算梯度
    #grads = model.gradient_numerical(x_batch, t_batch)
    grads = model.gradient(x_batch, t_batch)
    #4.3 更新参数
    for key in model.params.keys():
        model.params[key] -= lr * grads[key]

    #4.4计算当前训练损失
    this_loss = model.loss(x_batch, t_batch)
    train_loss_list.append(this_loss)
    #print(f"loss:{this_loss}")

    #4.5 每个轮次训练完成，计算准确率
    if i % iter_per_epoch == 0:
        train_acc = model.accuracy(x_train, y_train)
        test_acc = model.accuracy(x_test, y_test)
        train_acc_list.append(train_acc)
        test_acc_list.append(test_acc)
        print(f"train_acc:{train_acc}, test_acc:{test_acc}")
#5.画图
x = np.arange(len(train_acc_list))
plt.plot(x, train_acc_list, label='train_acc')
plt.plot(x, test_acc_list, label='test_acc')
plt.legend()
plt.show()
