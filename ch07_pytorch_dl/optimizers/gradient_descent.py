
#定义目标函数：f（x1,x2）=0.05 x1^2 + x2^2
def f(x):
    return 0.05 * x[0]**2 + x[1]**2
def gradient_descent(x,optimizer,n_iters):
    # 用列表保存更新点坐标
    x0_list = []
    x1_list = []
    # 循环迭代，用梯度下降的方式更新参数
    for i in range(n_iters):
        # 先保存当前点坐标
        x0_list.append(x[0].detach().numpy().copy())
        x1_list.append(x[1].detach().numpy().copy())
        # 1. 前向传播（并计算损失）
        y = f(x)
        # 2.反向传播
        y.backward()
        # 3.更新参数
        optimizer.step()
        #4.梯度清零
        optimizer.zero_grad()
    return x0_list,x1_list