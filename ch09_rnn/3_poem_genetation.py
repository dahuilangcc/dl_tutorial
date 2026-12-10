import torch
from torch import nn,optim
from torch.utils.data import Dataset, DataLoader
import re
#1.数据预处理
def preprocess(file_path):
    char_set = set() #字集，用于去重
    poems = [] #按诗保存所有字的列表（清洗标点）
    poems_id = [] #按诗保存所有字ID的列表
    # 1.1 读取文件，逐行读取，按字切分，并保存到set以及按诗保存成列表
    with open(file_path, 'r', encoding='utf-8') as f:
        #逐行读取每首诗
        for line in f:
            #数据清洗，只保留诗中的字
            line = re.sub(r"[，。？！:、]",'',line).strip()
            # 按字切分并去重
            char_set.update(list(line))
            # 将整首诗以字的列表形式保存
            poems.append(list(line))
    #1.2构建词表
        id2word = list(char_set) + ["<UNK>"]
        word2id = {word:id for id,word in enumerate(id2word)}

    #1.3 语料ID化
    for poem in poems:
        #poem是字的列表，依次转换为ID
        poem_id = [word2id.get(word) for word in poem]
        poems_id.append(poem_id)
        # print(char_set)
        # print(poems)
        # print(id2word)
        # print(word2id)
    return poems_id, id2word,word2id
poems_id,id2word,word2id = preprocess("../data/poems.txt")
print(len(poems_id),len(id2word),len(word2id))

#2.创建（训练） 数据集
#自定义数据集类
class PoemDataset(Dataset):
    # 初始化，传入原语料id列表，以及序列长度
    def __init__(self,poems_id,seq_len):
        self.seq_len = seq_len
        self.dataset = []
        # 遍历每首诗（ID列表），按seq_len截取x和y
        for poem_id in poems_id:
            #从列表位置，截取x和y，并向后逐个推移
            for i in range(0,len(poem_id)-self.seq_len):
                x = poem_id[i : i+self.seq_len]
                y = poem_id[i+1 : i+self.seq_len+1]
                self.dataset.append((x,y))
    #获取数据集大小
    def __len__(self):
        return len(self.dataset)
    #根据索引号，获取数据集中的元素，转换成Tensor
    def __getitem__(self, index):
        x = torch.tensor(self.dataset[index][0])
        y = torch.tensor(self.dataset[index][1])
        return x,y

dataset = PoemDataset(poems_id,seq_len=24)
print(len(dataset))
print(dataset[0][0].shape)
#3.搭建模型
#自定义RNNLM模型
class PoetryRNNLM(nn.Module):
    # 初始化
    def __init__(self, vocab_size, embedding_dim, hidden_size, num_layers=1):
        super(PoetryRNNLM, self).__init__()
        #词嵌入层、
        self.embed = nn.Embedding(vocab_size, embedding_dim)
        #RNN
        self.rnn = nn.RNN(input_size=embedding_dim, hidden_size=hidden_size, num_layers=num_layers,batch_first=True)
        #全连接层
        self.fc = nn.Linear(hidden_size, vocab_size)
    #前向传播，输入input形状（N,L）
    def forward(self, input,hx=None):
        embed = self.embed(input) #(N,L,embedding_dim)
        output,hn = self.rnn(embed, hx)#output形状（N,L,hidden——size）
        output = self.fc(output) #(N,L,vacab_size)
        return output

model = PoetryRNNLM(vocab_size=len(id2word),embedding_dim=256,hidden_size=512,num_layers=2)
# input = dataset[0][0].unsqueeze(0)
# output = model(input)
# # print(output.shape)

#4.初始化相关操作
#4.1定义设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
#4.2定义超参数
lr = 1e-3
batch_size = 32
epochs = 20
#4.3定义优化器
optimizer = optim.Adam(model.parameters(), lr=lr)
#4.4 定义损失函数
loss_fn = nn.CrossEntropyLoss()
#4.5定义数据加载器
dataloader = DataLoader(dataset,batch_size=batch_size,shuffle=True)

#5.模型训练
model.train()
for epoch in range(epochs):
    loss_total = 0
    for i,(x,y) in enumerate(dataloader):
        #x,y形状（N，L）=（32，24）
        x,y = x.to(device),y.to(device)
        #前向传播
        output = model(x)
        #计算损失
        loss = loss_fn(output.transpose(1,2),y)
        #反向传播 m
        loss.backward()
        #更新参数
        optimizer.step()
        #梯度清理
        optimizer.zero_grad()
        #累加损失
        loss_total += loss.item()* x.shape[0]
        #进度条
        print(f"\rEpoch:{epoch + 1:0>3} [{'=' * int((i + 1) / len(dataloader) * 50):<50}]", end="")
    #计算本轮训练平均损失
    this_loss = loss_total / len(dataset)
    print(f'Loss: {this_loss:.6f}')

#6.生成新诗（预测推理）
def generate_poem(model,start_token,line_num=4,len=7):
    model.eval()
    #用列表保存生成的诗
    poem = []
    #定义当前句诗的剩余字数
    current_len = len

    #6.1准备输入数据
    start_id = word2id.get(start_token,word2id["<UNK>"])
    if start_id != word2id["<UNK>"]:
        current_len -= 1
        poem.append(start_token)

    #转换为二维张量（N，L）
    input = torch.tensor([[start_id]]).to(device)

    #6.2 循环生成诗中的每一个字
    with torch.no_grad():
        #遍历每一行
        for l in range(line_num):
            # 遍历当前行的两句
            for i in ["，","。\n"]:
                #遍历当前句，生成每个字
                while current_len > 0:
                    #前向传播
                    output = model(input)
                    #转换成概率
                    proba = torch.softmax(output[0,0],dim=-1)
                    #按概率选取下一个字的id,得到长度为一的列表
                    next_id = torch.multinomial(proba,1)
                    # 得到对应字，加入到列表
                    poem.append(id2word[next_id.item()])
                    # 为下次循环做准备
                    current_len -= 1
                    input= next_id.unsqueeze(0)
                #本句完成，加上标点
                poem.append(i)
                current_len = len
    return "".join(poem)

for i in range(10):
    poem = generate_poem(model,"——")
    print(poem)