手撕代码

#### 如果各位uu们觉得有帮助，辛苦在小红书给个好评，谢谢啦~~~🌹🌹🌹

# 该部分内容可以复制到编辑器

# 刷题思路

## 时间紧张版

- 直接开刷HOT100，第一遍刷的时候，五分钟没有思路，立马看答案，然后把答案背下来。第二遍再刷，还没记住的题目记录下来，之后再刷。反复刷2-3遍，基本上就没问题了。多注意简单和中等题目。
- 将一些经典的手撕题目记录下来：手撕多头注意力，AUC等
- 看别人面经分享的手撕代码题目

## 时间充足版

- 先看代码随想录，跟着里面理解刷题
- 刷完HOT100，再刷面试150，之后也可以刷其他的。注意简单和中等题目的同时也要有适当的难度题
- 刷题的时候需要充分思考理解，看解析的时候需要分析时间和空间复杂度，并想想有没有更好的方法
- 此外，HOT100也要多刷几遍，需要达到看到题目就会写的状态。面试的时候看到刷过的题目，也不用太激动太开心，假装思考1-2两分钟。
- 仍然需要记忆一些经典题目

# 被考过的Leetcode原题

并不代表其他不重要，只是供大家参考

- [128. 最长连续序列](https://leetcode.cn/problems/longest-consecutive-sequence/)
- [15. 三数之和](https://leetcode.cn/problems/3sum/)
- [42. 接雨水](https://leetcode.cn/problems/trapping-rain-water/)
- [560. 和为 K 的子数组](https://leetcode.cn/problems/subarray-sum-equals-k/)
- [53. 最大子数组和](https://leetcode.cn/problems/maximum-subarray/)
- [73. 矩阵置零](https://leetcode.cn/problems/set-matrix-zeroes/)
- [160. 相交链表](https://leetcode.cn/problems/intersection-of-two-linked-lists/)
- [206. 反转链表](https://leetcode.cn/problems/reverse-linked-list/)
- [234. 回文链表](https://leetcode.cn/problems/palindrome-linked-list/)
- [142. 环形链表 II](https://leetcode.cn/problems/linked-list-cycle-ii/)
- [21. 合并两个有序链表](https://leetcode.cn/problems/merge-two-sorted-lists/)
- [2. 两数相加](https://leetcode.cn/problems/add-two-numbers/)
- [24. 两两交换链表中的节点](https://leetcode.cn/problems/swap-nodes-in-pairs/)
- [25. K 个一组翻转链表](https://leetcode.cn/problems/reverse-nodes-in-k-group/)
- [226. 翻转二叉树](https://leetcode.cn/problems/invert-binary-tree/)
- [236. 二叉树的最近公共祖先](https://leetcode.cn/problems/lowest-common-ancestor-of-a-binary-tree/)
- [200. 岛屿数量](https://leetcode.cn/problems/number-of-islands/)
- [994. 腐烂的橘子](https://leetcode.cn/problems/rotting-oranges/)
- [78. 子集](https://leetcode.cn/problems/subsets/)
- [39. 组合总和](https://leetcode.cn/problems/combination-sum/)
- [34. 在排序数组中查找元素的第一个和最后一个位置](https://leetcode.cn/problems/find-first-and-last-position-of-element-in-sorted-array/)
- [33. 搜索旋转排序数组](https://leetcode.cn/problems/search-in-rotated-sorted-array/)
- [4. 寻找两个正序数组的中位数](https://leetcode.cn/problems/median-of-two-sorted-arrays/)
- [20. 有效的括号](https://leetcode.cn/problems/valid-parentheses/)
- [739. 每日温度](https://leetcode.cn/problems/daily-temperatures/)
- [215. 数组中的第K个最大元素](https://leetcode.cn/problems/kth-largest-element-in-an-array/)
- [121. 买卖股票的最佳时机](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock/)
- [322. 零钱兑换](https://leetcode.cn/problems/coin-change/)
- [300. 最长递增子序列](https://leetcode.cn/problems/longest-increasing-subsequence/)
- [152. 乘积最大子数组](https://leetcode.cn/problems/maximum-product-subarray/)
- [1143. 最长公共子序列](https://leetcode.cn/problems/longest-common-subsequence/)
- [31. 下一个排列](https://leetcode.cn/problems/next-permutation/)
- [172. 阶乘后的零](https://leetcode.cn/problems/factorial-trailing-zeroes/)
- [470. 用 Rand7() 实现 Rand10()](https://leetcode.cn/problems/implement-rand10-using-rand7/)
- [1262. 可被三整除的最大和](https://leetcode.cn/problems/greatest-sum-divisible-by-three/)


# 补充手撕

这类手撕一般不需要运行，只需要写出来讲清楚就可以~

没时间全看的话，就看标🔥的

## 手撕多头注意力TSFM（🔥🔥🔥）

```Python
class MultiHeadAttention(nn.Module):
    def __init__(self,dim,n_head,dropout=0.1):
        super(MultiHeadAttention,self).__init__()
        self.dim = dim
        self.head_dim = dim//n_head
        self.n_head = n_head
        assert self.dim == self.head_dim*n_head
        self.linear_q = nn.Linear(dim,dim)
        self.linear_k = nn.Linear(dim,dim)
        self.linear_v = nn.Linear(dim,dim)
        self.dropout=nn.Dropout(dropout)
        self.fc_out = nn.Linear(dim,dim)

    def forward(self, x, mask = None):
        b,t,d = x.size()
        Q = self.linear_q(x)
        K = self.linear_k(x)
        V = self.linear_v(x)

        Q = Q.view(b,t,self.n_head,self.head_dim).transpose(1,2)
        K = K.view(b,t,self.n_head,self.head_dim).transpose(1,2)
        V = V.view(b,t,self.n_head,self.head_dim).transpose(1,2)

        score = torch.matmul(Q,K.transpose(2,3))/torch.sqrt(torch.tensor(self.head_dim),dtype = torch.float32)

        if mask is not None:
            mask = mask.unsqueeze(1)
            score = score.masked_fill(mask == 0, -1e9)
        score = F.softmax(score,dim=-1)
        if self.dropout is not None:
            score = self.dropout(score)

        output = torch.matmul(score,V).transpose(1,2).contiguous().view(b,t,d)
        output = self.fc_out(output)
        return output
##### 对于decoder部分，生成下三角矩阵
def generate_mask(len_seq):
    mask = torch.tril(torch.ones(len_seq, len_seq))
    # 将1转换为True，0转换为False
    # mask = mask.bool()
    return mask

embed_dim = 512
num_heads = 8
model = MultiHeadAttention(embed_dim, num_heads)
x = torch.randn(16, 10, 512)  # 批量大小为16，序列长度为10，特征维度为512
# 生成对角掩码
mask = generate_mask(10).unsqueeze(0).expand(16, 10, 10)
output = model(x, mask)
print(output.shape)  # 输出维度应为[16, 10, 512]
```

## 手撕AUC（🔥🔥🔥）

```Python
############1############
import itertools
def my_auc(labels,preds):
    n_pos = sum(labels)#预估样本中的正样本数量
    n_neg = len(labels)-n_pos#预估样本中的负样本数量
    lst = sorted(zip(labels,preds),key = lambda x: x[1])#组合打包，按照预估分进行排序
    acc_neg = 0#统计累计负样本
    res = 0
    for preds, pairs in itertools.groupby(lst,key = lambda x:x[1]):#遍历每种预估分
        pair_cnt = 0
        pos_cnt = 0
        for label,pred in pairs:
            pair_cnt += 1
            if label == 1:
                pos_cnt += 1
        #记录当前情况对于Auc结果的样本包含当前正样本大于之前负样本数量+当前正样本和当前负样本情况
        #后半部分除以2，是因为相同预估分情况下，无法判断正负样本的排序关系
        #有很多同学问我这里的含义，我在评论区放了一张图片进行解释，希望能有帮助
        res += pos_cnt * acc_neg + pos_cnt*(pair_cnt-pos_cnt)/2.0
        acc_neg += (pair_cnt - pos_cnt)
    return res*1.0/(n_neg*n_pos)
labels = [1,0,1,1,1,1,0,0,1]
preds = [0.1,0.4,0.9,0.4,0.4,0.5,0.1,0.8,0.2]
result = my_auc(labels,preds)
print(result)



############2############
def my_auc(labels,preds,n_bins=100000):
    neg_his = [0]*n_bins
    pos_his = [0]*n_bins
    n_pos = 0
    n_neg = 0
    for i in range(len(labels)):
        cur = int(preds[i]*n_bins)
        if labels[i] == 0:
            neg_his[cur] += 1
            n_neg += 1
        else:
            pos_his[cur] += 1
            n_pos += 1
    total = n_neg * n_pos
    sum_neg = 0
    sum_auc = 0
    for i in range(n_bins):
        sum_auc += (sum_neg*pos_his[i]+pos_his[i]*neg_his[i]*0.5)
        sum_neg += neg_his[i]
    return sum_auc/total
labels = [1,0,1,1,1,1,0,0,1]
preds = [0.1,0.4,0.9,0.4,0.4,0.5,0.1,0.8,0.2]
result = my_auc(labels,preds)
print(result)



############3############
def my_auc(labels, preds):
    ranks = enumerate(sorted(zip(labels, preds), key=lambda x:x[-1]), start=1)
    pos_ranks = [x[0] for x in ranks if x[1][0]==1]
    M = sum(labels)
    N = len(labels)-M
    auc = (sum(pos_ranks)-M*(M+1)/2)/(M*N)
    return auc

labels = [1,0,1,1,1,1,0,0,1]
preds = [0.1,0.4,0.9,0.4,0.4,0.5,0.1,0.8,0.2]
result = my_auc(labels,preds)
print(result)
```

## 手撕NDCG

```Python
import math

def dcgatK(rel_scores,k):
    dcg = 0.0
    for i in range(k):
        rel = rel_scores[i]
        dcg += (2**rel-1)/(math.log2(i+2))
    return dcg

def ndcgatK(rel_scores,k):
    dcg = dcgatK(rel_scores,k)
    rel_scores = sorted(rel_scores, reverse = True)
    idcg = dcgatK(rel_scores,k)
    if idcg == 0.0:
        return 0.0
    ndcg = dcg / idcg
    return ndcg

relevance_scores = [3, 2, 3, 0, 1, 2]
k = 5
res = ndcgatK(relevance_scores,k)
print(res)
```

## 手撕快排（🔥🔥）

```Python
lst = [1,3,2,5,3,6,2,7]

def quicksort(nums,l,r):
    if l>=r:
        return
    idx = partition(nums,l,r)
    quicksort(nums,l,idx-1)
    quicksort(nums,idx+1,r)

def partition(nums,l,r):
    pivot = nums[r]
    j = l
    for i in range(l,r):
        if nums[i]>pivot:
            nums[j],nums[i] = nums[i],nums[j]
            j += 1
    nums[r],nums[j] = nums[j],nums[r]
    return j

quicksort(lst,0,len(lst)-1)
print(lst)
```

## 手撕堆排序

```Python
def heapify(arr, n, i):

    largest = i  # 初始化最大值为根节点
    left = 2 * i + 1  # 左子节点索引
    right = 2 * i + 2  # 右子节点索引

    # 如果左子节点存在且比根节点大
    if left < n and arr[left] > arr[largest]:
        largest = left

    # 如果右子节点存在且比当前最大值大
    if right < n and arr[right] > arr[largest]:
        largest = right

    # 如果最大值不是根节点，交换并继续调整
    if largest != i:
        arr[i], arr[largest] = arr[largest], arr[i]  # 交换
        heapify(arr, n, largest)  # 递归调整子树


def heap_sort(arr):
    n = len(arr)
    for i in range(n // 2 - 1, -1, -1):  # 从最后一个非叶子节点开始调整
        heapify(arr, n, i)

    # 2. 依次取出堆顶元素，放到数组末尾
    for i in range(n - 1, 0, -1):
        arr[0], arr[i] = arr[i], arr[0]  # 将堆顶元素与最后一个元素交换
        heapify(arr, i, 0)  # 重新调整堆，排除最后一个元素

    return arr


# 测试代码
if __name__ == "__main__":
    arr = [4, 10, 3, 5, 1]
    print("原始数组:", arr)
    sorted_arr = heap_sort(arr)
    print("排序后数组:", sorted_arr)
```

## 手撕交叉熵损失（🔥）

```Python
import numpy as np

def cross_entropy_loss(y_true, y_pred):
    # 避免 log(0) 的数值问题，添加一个很小的值 epsilon
    epsilon = 1e-12
    y_pred = np.clip(y_pred, epsilon, - epsilon)
    # 计算交叉熵损失
    loss = -np.sum(y_true * np.log(y_pred), axis=1)  # 按类别求和
    return np.mean(loss)  # 对 batch 求均值
```

## 手撕Softmax

```Python
import numpy as np

def softmax(logits):
    # 减去每行的最大值，防止指数爆炸，提高数值稳定性
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    # 归一化：每个值除以所在行的指数和
    softmax_probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    return softmax_probs
```

## 手撕开根号（🔥）

### 牛顿迭代法

- 数学原理：假设需要计算数 C 的平方根 $$\sqrt{C}$$，即求解方程: $$f(x) = x^2 - C = 0$$;该方程的正根即为 $$\sqrt{C}$$。牛顿迭代法通过迭代逼近这个根，核心思想是用切线近似曲线，逐步缩小误差。

![img](https://my.feishu.cn/space/api/box/stream/download/asynccode/?code=NDc0ZjBjN2JkMDAxYzU4MjI3NTk1ODViNjhjZjk3MWZfRWQwT3laMGdZelRYVXpHakRjTXJiNTBmeGh3MUt6Um5fVG9rZW46TTF0cGIyc3pZbzJnRlV4dk00RmNTUUdNbkxoXzE3OTc2Mjg3ODQ6MTc5NzYzMjM4NF9WNA&add_watermark=true&scene_type=CCM)

任选一个初始值 $$x_n$$( $$x_n>0$$)，在点 $$(x_n,f(x_n))$$处，根据 $$f(x)$$的切线方程推导 $$x_{n+1}$$和 $$x_n$$之间的关系：

 $$f'(x)=\frac{f(x_n)-0}{x_n-x_{n+1}},\\ 得到2x_n=\frac{x_n^2-C}{x_n-x_{n+1}},\\得到x_{n+1}=x_n-\frac{x_n^2-C}{2x_n}=\frac{1}{2}(x_n+\frac{C}{x_n})$$

```Python
def kaigenhao(x):
    if x < 0:
        return False
    if x == 1:
        return 1
    guess = x/2
    while True:
        newguess = (guess+x/guess)/2
        if abs(newguess-guess) < 1e-9:
            return newguess
        guess = newguess

print(kaigenhao(3))
```

## 手撕对比学习

```Python
import torch.nn.functional as F
import torch
import torch.nn

def calCL(Emb1,Emb2,idx,tau):
    emb1 = F.embedding(idx,Emb1)
    emb2 = F.embedding(idx,Emb2)
    norm_emb1 = F.normalize(emb1,p=2,dim=-1)
    norm_emb2 = F.normalize(emb2,p=2,dim=-1)
    pos_s = torch.sum(torch.multiply(norm_emb1,norm_emb2.T),dim=-1)
    pos_s = torch.exp(pos_s/tau)
    neg_s = torch.matmul(norm_emb1,norm_emb2)
    neg_s = torch.sum(torch.exp(neg_s/tau),dim=-1)
    loss = -torch.sum(torch.log(pos_s/neg_s))
    return loss / len(emb1)
```

## 手撕逻辑回归前向及反向传播

```Python
class LogisticRegression:
    def __init__(self, learning_rate=0.01, num_iterations=1000):
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        num_samples, num_features = X.shape

        # 初始化权重和偏置
        self.weights = np.zeros(num_features)
        self.bias = 0

        # 梯度下降
        for _ in range(self.num_iterations):
            linear_model = np.dot(X, self.weights) + self.bias
            y_pred = sigmoid(linear_model)

            dw = (1 / num_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / num_samples) * np.sum(y_pred - y)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict_prob(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        y_pred = sigmoid(linear_model)
        return y_pred

    def predict(self, X, threshold=0.5):
        y_pred_prob = self.predict_prob(X)
        y_pred = np.zeros_like(y_pred_prob)
        y_pred[y_pred_prob >= threshold] = 1
        return y_pred
```

## RAND7实现RAND10（🔥）

https://leetcode.cn/problems/implement-rand10-using-rand7/solutions/139870/xiang-xi-si-lu-ji-you-hua-si-lu-fen-xi-zhu-xing-ji

```Python
def rand10(self):
    cur = (rand7()-1)*7 + rand7()-1
    while cur >= 40:
        cur = (rand7()-1)*7 + rand7()-1
    return cur%10 + 1
```

## 手撕Kmeans

```Python
import numpy as np
def kmeans(X, K, thresh = 1,max_iterations = 100):
    # 随机选择K个初始化簇中心
    centers = X[np.random.choice(X.shape[0], K, replace=False)]

    for i in range(max_iterations):
        # 计算每个数据点到每个簇中心点的欧氏距离
        distances = np.linalg.norm(X[:, None] - centers, axis=2)

        # 分配每个数据点到最近的簇
        labels = np.argmin(distances, axis=1)

        # 更新簇中心点为每个簇的平均值
        new_centers = np.array([X[labels == k].mean(axis=0) for k in range(K)])

        # 如果簇中心点不再改变，结束迭代
        if np.all(centers == new_centers):
            break

        centers = new_centers
    return labels, centers
X = np.random.rand(100,2)
k = 3
labels, centers = kmeans(X, k)
print("簇标签", labels)
print("聚类中心点", centers)
```

## 手撕KNN

```python
import numpy as np
from collections import Counter

def knn_predict(X_train, y_train, X_test, k=3):
    predictions = []
    for x in X_test:
        # 计算欧氏距离 (向量化计算提升效率)
        distances = np.linalg.norm(X_train - x, axis=1)
        
        # 获取最近的k个样本的索引
        k_indices = np.argsort(distances)[:k]
        
        # 获取最近的k个标签并进行投票
        k_labels = y_train[k_indices]
        most_common = Counter(k_labels).most_common(1)[0][0]
        
        predictions.append(most_common)
    return np.array(predictions)

# 测试示例
if __name__ == "__main__":
    # 训练数据
    X_train = np.array([[1, 1], [2, 2], [3, 3]])
    y_train = np.array([0, 0, 1])
    
    # 测试数据
    X_test = np.array([[1.5, 1.5], [2.5, 2.5]])
    
    # 预测并打印结果
    preds = knn_predict(X_train, y_train, X_test, k=2)
    print("预测结果:", preds)  # 输出: [0 0]（注意平局情况可能与实际预期不同）
```

## 手撕BN

```python
def batch_norm_forward(x, gamma, beta, eps=1e-5):

    # 计算均值和方差
    axis = tuple([0] + list(range(2, x.ndim)))

    mean = np.mean(x, axis=axis, keepdims=True)
    var = np.var(x, axis=axis, keepdims=True)

    # 归一化处理
    x_normalized = (x - mean) / np.sqrt(var + eps)

    # 调整gamma和beta的形状以便广播
    reshape_shape = (1, gamma.size) + (1,) * (x.ndim - 2)
    gamma = gamma.reshape(reshape_shape)
    beta = beta.reshape(reshape_shape)

    # 应用缩放和平移
    output = gamma * x_normalized + beta

    return output
# 模拟输入数据
x = np.random.randn(2, 3)
gamma = np.ones(3)  # 初始缩放参数为1
beta = np.zeros(3)   # 初始平移参数为0

# 前向传播
output = batch_norm_forward(x, gamma, beta)
print(output.shape)
```

## 手撕FM

```python
# 1 + w*x_i +<v_i,v_j>*x_i*x_j
import torch
import torch.nn as nn
class FM(nn.Module):
    def __init__(self,field_nums,emb_dims=16):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros((1,)))
        self.linear = nn.Linear(field_nums,1)
        self.embedding = nn.Embedding(field_nums,emb_dims)
     def forward(self,x):
     # x: [bacth_size, n_fields]
     # embedding(x): [batch_size, n_fields, emb_dim]
     # 下面计算的的方法使用的是FM降低复杂度的方式
     square_of_sum = self.embedding(x).sum(dim=1).pow(2).sum(dim=1)
     sum_of_square = self.embedding(x).pow(2).sum(dim=1).sum(dim=1)
     output = self.bias + self.linear(x).squeeze(-1) + (square_of_sum - sum_of_square)/2
     
     return torch.sigmoid(output).unsqueeze(-1)
```

## 手撕DCN

```python
import torch
import torch.nn as nn


# 交叉网络层
class CrossLayer(nn.Module):
    def __init__(self, input_dim):
        super(CrossLayer, self).__init__()
        self.weight = nn.Parameter(torch.randn(input_dim))
        self.bias = nn.Parameter(torch.zeros(input_dim))

    def forward(self, x0, x):
        # 执行交叉操作,这部分的输出维度和输入维度相同
        cross = torch.mul(torch.outer(x.squeeze(), self.weight), x0)
        return cross + self.bias + x


# 深度交叉网络模型
class DCN(nn.Module):
    def __init__(self, input_dim,hidden_dim,output_dim, num_cross_layers ):
        super(DCN, self).__init__()
        self.cross_layers = nn.ModuleList([CrossLayer(input_dim) for _ in range(num_cross_layers)])
        self.deep_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        self.final_layer = nn.Linear(input_dim + output_dim, 1)

    def forward(self, x):
        x0 = x
        for layer in self.cross_layers:
            x = layer(x0, x)
        deep_output = self.deep_layer(x)
        concat_output = torch.cat([x, deep_output], dim=1)
        final_output = self.final_layer(concat_output)
        return final_output
```

## 手撕MMOE

```python
import torch
import torch.nn as nn

class MMoE(nn.Module):
    def __init__(self, input_dim, num_experts=3, num_tasks=2, expert_hidden_units=(64, 32), tower_hidden_units=(32,),
                 gate_hidden_units=(16,)):
        super(MMoE, self).__init__()

        self.num_experts = num_experts
        self.num_tasks = num_tasks

        # 定义专家网络
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, expert_hidden_units[0]),
                nn.ReLU(),
                nn.Linear(expert_hidden_units[0], expert_hidden_units[1]),
                nn.ReLU()
            ) for _ in range(num_experts)
        ])

        # 定义任务的门控网络
        self.gates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, gate_hidden_units[0]),
                nn.ReLU(),
                nn.Linear(gate_hidden_units[0], num_experts),
                nn.Softmax(dim=-1)
            ) for _ in range(num_tasks)
        ])

        # 定义任务特定的塔网络
        self.towers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(expert_hidden_units[1], tower_hidden_units[0]),
                nn.ReLU(),
                nn.Linear(tower_hidden_units[0], 1)  # 输出一个结果
            ) for _ in range(num_tasks)
        ])

    def forward(self, x):
        # 计算所有专家的输出
        expert_outputs = torch.stack([expert(x) for expert in self.experts],
                                     dim=1)  # (batch_size, num_experts, expert_hidden_units[-1])

        # 存储每个任务的输出
        task_outputs = []
        for i in range(self.num_tasks):
            # 门控网络计算当前任务的专家权重
            gate_output = self.gates[i](x)  # (batch_size, num_experts)
            gate_output = gate_output.unsqueeze(1)  # (batch_size, 1, num_experts)

            # 根据门控网络的权重，选择对应的专家输出
            weighted_expert_output = torch.matmul(gate_output,
                                                  expert_outputs)  # (batch_size, 1, expert_hidden_units[-1])
            weighted_expert_output = weighted_expert_output.squeeze(1)  # (batch_size, expert_hidden_units[-1])

            # 通过任务特定的塔网络输出最终结果
            task_output = self.towers[i](weighted_expert_output)  # (batch_size, 1)
            task_outputs.append(task_output)

        # 返回每个任务的输出
        return torch.cat(task_outputs, dim=1)  # (batch_size, num_tasks)
```

## DIN

```Python
import torch
import torch.nn as nn
import torch.nn.functional as F

class DIN(nn.Module):
    def __init__(self, emb_dim, hidden_dim=32, dropout=0.1):
        super().__init__()
        self.emb_dim = emb_dim
        
        self.score_net = nn.Sequential(
            nn.Linear(4 * emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, query, key, value, mask=None):
 
        batch_size, seq_len, _ = key.size()
        query = query.expand(-1, seq_len, -1)
        
        interaction = torch.cat([query, key, query-key, query*key], dim=-1)
        # 这里也可以使用TSFM的乘法
        att_scores = self.score_net(interaction)  # [batch_size, seq_len, 1]

        if mask is not None:
            att_scores = att_scores.masked_fill(mask.unsqueeze(-1) == 0, -1e9)
        
        # 4. 计算注意力权重 (softmax归一化)，DIN给出的代码里没有SOFTMAX，但理论上是需要的
        att_weights = F.softmax(att_scores, dim=1) 
        att_weights = self.dropout(att_weights)
        output = torch.sum(att_weights * value, dim=1)  # [batch_size, emb_dim]
        return output, att_weights

if __name__ == "__main__":
    emb_dim = 64
    seq_len = 10
    batch_size = 16
    
    attention = DIN(emb_dim)
    
    # 构造输入 (符合QKV结构)
    query = torch.randn(batch_size, 1, emb_dim)  
    key = torch.randn(batch_size, seq_len, emb_dim) 
    value = key
    
    mask = torch.cat([torch.ones(batch_size, 6), torch.zeros(batch_size, 4)], dim=1)
    
    # 前向传播
    output, att_weights = attention(query, key, value, mask)
    
```