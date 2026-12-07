import torch
from torch import nn,optim
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer #缺失值处理
from sklearn.pipeline import Pipeline #管道处理
from sklearn.compose import ColumnTransformer # 列转换器

from torch.utils.data import TensorDataset, DataLoader

#定义函数：构造数据集
def create_dataset():
    #1.读取数据
    data = pd.read_csv("../data/house_prices.csv")

    #2. 数据清洗
    data.drop(["Id"],axis=1,inplace=True)
    #print(data.head())

    #3.划分特征和目标
    X = data.drop("SalePrice",axis=1)
    y = data["SalePrice"]

    #4. 划分数据集
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    #print(x_train.shape,x_test.shape,y_train.shape,y_test.shape)

    #5.特征工程（特征转换）
    #数值型特征
    numerical_features = X.select_dtypes(exclude="object").columns #pandas中数值类型叫object
    #类别行特征
    categorical_features = X.select_dtypes(include="object").columns
    # print(numerical_features)
    # print(categorical_features)

    # 针对不同类型特征，定义不同的Pipeline（steps=[(名字，转换器),...]）转换操作
    numerical_transform = Pipeline(steps=[
        ('fillna', SimpleImputer(strategy='mean')),
        ('std', StandardScaler())
    ])
    categorical_transform = Pipeline(steps=[
        ('fillna',SimpleImputer(strategy='constant',fill_value='NaN')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    # 创建列转换器.`transformers` 里面每一项格式：`(名称, 流水线, 作用的列列表)`
    column_transformer = ColumnTransformer(transformers=[
        ('num', numerical_transform, numerical_features),
        ('cat', categorical_transform, categorical_features)
    ])
    #执行列转换器
    x_train = column_transformer.fit_transform(x_train)
    x_train =x_train.toarray()#转为普通的Numpy二维数组

    x_test = column_transformer.transform(x_test)
    x_test = x_test.toarray()
    #6.构建数据集
    train_dataset = TensorDataset(torch.tensor(x_train).float(),torch.tensor(y_train.values).float())
    test_dataset = TensorDataset(torch.tensor(x_test).float(),torch.tensor(y_test.values).float())

    return train_dataset, test_dataset,x_train.shape[1]

#1.构建数据集
train_dataset,test_dataset,input_features = create_dataset()

#2.定义模型
model = nn.Sequential(
    nn.Linear(input_features,128),
    nn.BatchNorm1d(128),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(128,1),
)
#3。初始化相关
#参数初始化
def init_weights(layer):
    if isinstance(layer, nn.Linear):
        nn.init.kaiming_normal_(layer.weight)
model.apply(init_weights)

#
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

#定义超参数
lr = 0.01
batch_size = 64
epochs = 200

#创建数据加载器
train_loader = DataLoader(dataset=train_dataset,batch_size=batch_size,shuffle=True)
test_loader = DataLoader(dataset=test_dataset,batch_size=batch_size,shuffle=False)

#4.定义优化器
optimizer = optim.Adam(model.parameters(),lr=lr)

#5.定义损失函数
def log_rmse(input,target):
    #对于神经网络的预测值，范围限制在[1,+∞）
    input = torch.clamp(input,1,float("inf"))
    mse = nn.MSELoss()
    return torch.sqrt(mse(torch.log(input),torch.log(target)))
#6. 模型训练
#用列表保存损失值（训练损失和验证损失）
train_loss_list=[]
val_loss_list= []

#按轮次迭代
for epoch in range(epochs):
    # 定义当前epoch训练总损失
    train_loss_total=0

    #在当前epoch中，按小批次进行迭代
    for batch_count,(X,target) in enumerate(train_loader):
        X,target = X.to(device),target.to(device)
        #1.前向传播
        output = model(X)
        #2.计算损失
        loss = log_rmse(output.squeeze(),target)
        #3.反向传播
        loss.backward()
        #4.更新参数
        optimizer.step()
        #5.梯度清理
        optimizer.zero_grad()

        #累加训练损失
        train_loss_total += loss.item() * X.shape[0]
    #计算当前epoch平均损失
    this_train_loss = train_loss_total/len(train_dataset)
    train_loss_list.append(this_train_loss)

    #模型验证
    model.eval()
    val_loss_total = 0
    #关掉梯度计算
    with torch.no_grad():
        for X,y in test_loader:
            X,y = X.to(device),y.to(device)
            #1.前向传播
            output = model(X)
            #2.计算损失
            loss = log_rmse(output.squeeze(),y)
            #累加损失
            val_loss_total += loss.item() * X.shape[0]

        this_val_loss = val_loss_total / len(test_dataset)
        val_loss_list.append(this_val_loss)


    print(f"Epoch {epoch+1} ,train loss: {this_train_loss:.4f},val loss: {this_val_loss:.4f}")
# 画图
plt.plot(train_loss_list,"r-",label='train loss',linewidth=2 )
plt.plot(val_loss_list,"k--",label='val loss',linewidth=3 )
plt.legend(loc="best")
plt.show()
