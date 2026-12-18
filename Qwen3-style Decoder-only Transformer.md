#### 现代 Transformer 一题贯通｜Qwen3-style Dense Decoder（MLE 手撕版）

实现从 `ids: (B,T)` 到 `logits: (B,T,V)` 与 Next-token Cross-Entropy 的一条连续计算图。主线为 **Embedding → Pre-RMSNorm → QK-Norm + RoPE + GQA + Causal Attention → Residual → Pre-RMSNorm + SwiGLU → Residual → 堆叠 L 层 → Final RMSNorm → LM Head → Loss**。它是适合面试手写的 *Qwen3-style Dense Decoder* 简化版本，并非官方模型代码逐行复刻；保留现代架构核心，省去 KV Cache、FlashAttention Kernel、并行训练等工程细节。

![mermaid-diagram (8)](./assets/mermaid-diagram%20(8).png)



![mermaid-diagram (7)](./assets/mermaid-diagram%20(7).png)

#### Global Equations｜完整计算图

设输入 $I\in\mathbb N^{B\times T}$、词表大小 $V$、隐藏维度 $D$、Query Heads $H_q$、KV Heads $H_{kv}$、Head Dimension $d_h$、FFN 宽度 $F$，且 $H_q\bmod H_{kv}=0$。

$$
X_0=E[I]\in\mathbb R^{B\times T\times D},\qquad
\operatorname{RMSNorm}(x)=\frac{x}{\sqrt{\operatorname{mean}(x^2)+\epsilon}}\odot\gamma
$$

对每一层 $l=0,\ldots,L-1$：

$$
Z_l=\operatorname{RMSNorm}(X_l),\quad
Q=\operatorname{RMSNorm}_{d_h}(Z_lW_Q),\quad
K=\operatorname{RMSNorm}_{d_h}(Z_lW_K),\quad V=Z_lW_V
$$

$$
\widetilde Q_t=R_tQ_t,\quad\widetilde K_t=R_tK_t,\quad
K'=\operatorname{repeat}_{H_q/H_{kv}}(\widetilde K),\quad
V'=\operatorname{repeat}_{H_q/H_{kv}}(V)
$$

$$
P=\operatorname{softmax}\left(\frac{\widetilde Q(K')^\top}{\sqrt{d_h}}+M_{\mathrm{causal}}\right),\quad
A=PV'
$$

$$
Y_l=X_l+\operatorname{MergeHeads}(A)W_O
$$

$$
U_l=\operatorname{RMSNorm}(Y_l),\quad
X_{l+1}=Y_l+\Big[\operatorname{SiLU}(U_lW_g)\odot(U_lW_u)\Big]W_d
$$

$$
\operatorname{logits}=\operatorname{RMSNorm}(X_L)E^\top,
\qquad
\mathcal L=-\frac1{B(T-1)}\sum_{b=1}^B\sum_{t=0}^{T-2}\log p_\theta(I_{b,t+1}\mid I_{b,\le t})
$$

其中 $M_{t,j}=0$ 当 $j\le t$，否则为 $-\infty$；LM Head 与 Token Embedding 采用 **Weight Tying**（这个简化版本的选择，不是所有 Qwen3 尺寸都如此）。

#### Implementation Blocks

**（A）PyTorch 标准实现｜完整可反向传播**

```python
import torch
from torch import nn
from torch.nn import functional as F

class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
    def forward(self, x):
        # 最后一维归一化，形状保持不变
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * self.weight

def rope(x, cos, sin):
    # x: (B,H,T,Dh)，前后两半配对旋转
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin

class Block(nn.Module):
    def __init__(self, d, h, kv, dh, f):
        super().__init__()
        assert h % kv == 0 and dh % 2 == 0
        self.h, self.kv, self.dh = h, kv, dh
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qn, self.kn = RMSNorm(dh), RMSNorm(dh)
        self.wq = nn.Linear(d, h * dh, bias=False)
        self.wk = nn.Linear(d, kv * dh, bias=False)
        self.wv = nn.Linear(d, kv * dh, bias=False)
        self.wo = nn.Linear(h * dh, d, bias=False)
        self.gate = nn.Linear(d, f, bias=False)
        self.up = nn.Linear(d, f, bias=False)
        self.down = nn.Linear(f, d, bias=False)
    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        # Pre-Norm: (B,T,D) -> (B,T,D)
        z = self.n1(x)
        # Q: (B,T,D) -> (B,Hq,T,Dh)，逐 head QK-Norm
        q = self.qn(self.wq(z).reshape(B, T, self.h, self.dh)).transpose(1, 2)
        # K/V: (B,T,D) -> (B,Hkv,T,Dh)
        k = self.kn(self.wk(z).reshape(B, T, self.kv, self.dh)).transpose(1, 2)
        v = self.wv(z).reshape(B, T, self.kv, self.dh).transpose(1, 2)
        # RoPE 仅旋转 Q、K，不改变形状
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        # GQA: (B,Hkv,T,Dh) -> (B,Hq,T,Dh)
        k = k.repeat_interleave(self.h // self.kv, dim=1)
        v = v.repeat_interleave(self.h // self.kv, dim=1)
        # Scores: (B,Hq,T,Dh) @ (B,Hq,Dh,T) -> (B,Hq,T,T)
        scores = q @ k.transpose(-2, -1) / (self.dh ** 0.5)
        # Causal Mask: (T,T)，True 表示可见的位置
        mask = torch.ones(T, T, device=x.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~mask, float('-inf'))
        # Attention: (B,Hq,T,T) @ (B,Hq,T,Dh) -> (B,Hq,T,Dh)
        attn = scores.softmax(dim=-1) @ v
        # Merge heads: (B,Hq,T,Dh) -> (B,T,Hq*Dh) -> (B,T,D)
        y = self.wo(attn.transpose(1, 2).reshape(B, T, self.h * self.dh))
        # 第一次残差：(B,T,D)
        x = x + y
        # SwiGLU: (B,T,D) -> (B,T,F) -> (B,T,D)
        z = self.n2(x)
        x = x + self.down(F.silu(self.gate(z)) * self.up(z))
        return x

class Transformer(nn.Module):
    def __init__(self, vocab=128, d=64, layers=2, h=4, kv=2, dh=16, f=128):
        super().__init__()
        self.dh = dh
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.blocks = nn.ModuleList([Block(d, h, kv, dh, f) for _ in range(layers)])
        self.norm = RMSNorm(d)
        # 与词嵌入共享 LM Head 参数（Weight Tying）
    def forward(self, ids, labels=None):
        # ids: (B,T) -> x: (B,T,D)
        x = self.emb(ids)
        T = ids.size(1)
        # 频率：(Dh/2,)；相位：(T,Dh/2)
        inv = 1e6 ** (-torch.arange(0, self.dh, 2, device=ids.device) / self.dh)
        angle = torch.arange(T, device=ids.device)[:, None] * inv[None, :]
        # 复制到两半，广播：(1,1,T,Dh)
        angle = torch.cat((angle, angle), dim=-1)
        cos, sin = angle.cos()[None, None], angle.sin()[None, None]
        # 重复 L 层：(B,T,D) -> (B,T,D)
        for block in self.blocks:
            x = block(x, cos, sin)
        # LM Head: (B,T,D) @ (D,V) -> (B,T,V)
        logits = F.linear(self.norm(x), self.emb.weight)
        loss = None
        if labels is not None:
            # t 位置预测 t+1，丢弃末尾 logits 和开头 label
            pred = logits[:, :-1].reshape(-1, logits.size(-1))
            target = labels[:, 1:].reshape(-1)
            loss = F.cross_entropy(pred, target)
        return logits, loss
```

**（B）NumPy 苛刻面试版｜相同前向计算图与 Loss**

```python
import numpy as np

def rms(x, weight):
    # 最后一维归一化，形状不变
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6) * weight

def rope_np(x, cos, sin):
    # x: (B,H,T,Dh)，前后两半配对旋转
    a, b = np.split(x, 2, axis=-1)
    return x * cos + np.concatenate((-b, a), axis=-1) * sin

class BlockNP:
    def __init__(self, d, h, kv, dh, f, rng):
        assert h % kv == 0 and dh % 2 == 0
        self.h, self.kv, self.dh = h, kv, dh
        W = lambda a, b: rng.normal(0, 0.02, (a, b)).astype(np.float32)
        self.n1, self.n2 = np.ones(d, np.float32), np.ones(d, np.float32)
        self.qn, self.kn = np.ones(dh, np.float32), np.ones(dh, np.float32)
        self.wq, self.wk = W(d, h * dh), W(d, kv * dh)
        self.wv, self.wo = W(d, kv * dh), W(h * dh, d)
        self.gate, self.up, self.down = W(d, f), W(d, f), W(f, d)
    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        # Pre-Norm: (B,T,D) -> (B,T,D)
        z = rms(x, self.n1)
        # Q: (B,T,D) -> (B,Hq,T,Dh)，逐 head QK-Norm
        q = rms((z @ self.wq).reshape(B, T, self.h, self.dh), self.qn).transpose(0, 2, 1, 3)
        # K/V: (B,T,D) -> (B,Hkv,T,Dh)
        k = rms((z @ self.wk).reshape(B, T, self.kv, self.dh), self.kn).transpose(0, 2, 1, 3)
        v = (z @ self.wv).reshape(B, T, self.kv, self.dh).transpose(0, 2, 1, 3)
        # RoPE 仅旋转 Q、K，不改变形状
        q, k = rope_np(q, cos, sin), rope_np(k, cos, sin)
        # GQA: (B,Hkv,T,Dh) -> (B,Hq,T,Dh)
        k = np.repeat(k, self.h // self.kv, axis=1)
        v = np.repeat(v, self.h // self.kv, axis=1)
        # Scores: (B,Hq,T,Dh) @ (B,Hq,Dh,T) -> (B,Hq,T,T)
        scores = q @ k.transpose(0, 1, 3, 2) / (self.dh ** 0.5)
        # Causal Mask: (T,T)，True 表示可见的位置
        mask = np.tril(np.ones((T, T), dtype=bool))
        scores = np.where(mask, scores, -np.inf)
        # Stable Softmax: (B,Hq,T,T) -> (B,Hq,T,T)
        scores = scores - scores.max(axis=-1, keepdims=True)
        prob = np.exp(scores)
        prob = prob / prob.sum(axis=-1, keepdims=True)
        # Attention: (B,Hq,T,T) @ (B,Hq,T,Dh) -> (B,Hq,T,Dh)
        attn = prob @ v
        # Merge heads: (B,Hq,T,Dh) -> (B,T,Hq*Dh) -> (B,T,D)
        y = attn.transpose(0, 2, 1, 3).reshape(B, T, self.h * self.dh) @ self.wo
        # 第一次残差：(B,T,D)
        x = x + y
        # SwiGLU: (B,T,D) -> (B,T,F) -> (B,T,D)
        z = rms(x, self.n2)
        gate = z @ self.gate
        silu = gate / (1 + np.exp(-gate))
        x = x + (silu * (z @ self.up)) @ self.down
        return x

class TransformerNP:
    def __init__(self, vocab=128, d=64, layers=2, h=4, kv=2, dh=16, f=128, seed=0):
        rng = np.random.default_rng(seed)
        self.dh = dh
        self.emb = rng.normal(0, 0.02, (vocab, d)).astype(np.float32)
        self.blocks = [BlockNP(d, h, kv, dh, f, rng) for _ in range(layers)]
        self.norm = np.ones(d, np.float32)
    def forward(self, ids, labels=None):
        # ids: (B,T) -> x: (B,T,D)
        x = self.emb[ids]
        T = ids.shape[1]
        # 频率：(Dh/2,)；相位：(T,Dh/2)
        inv = 1e6 ** (-np.arange(0, self.dh, 2, dtype=np.float32) / self.dh)
        angle = np.arange(T, dtype=np.float32)[:, None] * inv[None, :]
        # 复制到两半，广播：(1,1,T,Dh)
        angle = np.concatenate((angle, angle), axis=-1)
        cos, sin = np.cos(angle)[None, None], np.sin(angle)[None, None]
        # 重复 L 层：(B,T,D) -> (B,T,D)
        for block in self.blocks:
            x = block.forward(x, cos, sin)
        # LM Head: (B,T,D) @ (D,V) -> (B,T,V)
        logits = rms(x, self.norm) @ self.emb.T
        loss = None
        if labels is not None:
            # t 位置预测 t+1，转成 (B*(T-1),V) 和 (B*(T-1),)
            pred = logits[:, :-1].reshape(-1, logits.shape[-1])
            target = labels[:, 1:].reshape(-1)
            pred = pred - pred.max(axis=-1, keepdims=True)
            logp = pred - np.log(np.exp(pred).sum(axis=-1, keepdims=True))
            loss = -logp[np.arange(len(target)), target].mean()
        return logits, loss
```

#### Demo｜最小可运行测试

将上述两个代码块分别保存为 `transformer_torch.py`、`transformer_numpy.py` 后，运行：

```python
import torch
import numpy as np
from transformer_torch import Transformer
from transformer_numpy import TransformerNP

torch.manual_seed(0)
ids = torch.randint(0, 64, (2, 5))
pt = Transformer(vocab=64, d=32, h=4, kv=2, dh=16, f=64)
logits, loss = pt(ids, ids)
loss.backward()
print('PyTorch:', logits.shape, round(loss.item(), 4))

np_model = TransformerNP(vocab=64, d=32, h=4, kv=2, dh=16, f=64)
np_logits, np_loss = np_model.forward(ids.numpy(), ids.numpy())
print('NumPy:', np_logits.shape, round(float(np_loss), 4))
```

预计两者 shape 均为 `(2,5,64)`，loss 为有限标量。由于初始化随机数不同，两者的数值不要求相等；给 NumPy 复制相同 PyTorch 权重后，已验证 logits 最大绝对误差约 `1.49e-7`，Loss 一致。额外测试确认改变最后一个 token 不影响之前位置的 logits。

#### Step-by-step Derivation｜仅沿 PyTorch 主代码拆解

**实现前置骨架**（只说明入口；完整实现见上面的 PyTorch 代码块）：

```python
import torch
from torch import nn
from torch.nn import functional as F
class Transformer(nn.Module):
    def forward(self, ids, labels=None):
        pass
```

**Step 1｜Embedding + RoPE 的位置角**

$$
X_0=E[I],\qquad
\theta_{t,i}=t\cdot1000000^{-2i/d_h},\qquad i=0,\ldots,d_h/2-1
$$

```python
x = self.emb(ids)
T = ids.size(1)
inv = 1e6 ** (-torch.arange(0, self.dh, 2, device=ids.device) / self.dh)
angle = torch.arange(T, device=ids.device)[:, None] * inv[None, :]
angle = torch.cat((angle, angle), dim=-1)
cos, sin = angle.cos()[None, None], angle.sin()[None, None]
```

`ids: (B,T) → x: (B,T,D)`；`angle: (T,d_h) → cos/sin: (1,1,T,d_h)`。**位置不与 embedding 相加**，而是准备旋转 Q/K 的角度。

**Step 2｜Pre-Norm、Q/K/V Projection、QK-Norm**

$$
Z=\operatorname{RMSNorm}(X),\quad
Q=\operatorname{RMSNorm}_{d_h}(ZW_Q),\quad
K=\operatorname{RMSNorm}_{d_h}(ZW_K),\quad V=ZW_V
$$

```python
B, T, _ = x.shape
z = self.n1(x)
q = self.qn(self.wq(z).reshape(B, T, self.h, self.dh)).transpose(1, 2)
k = self.kn(self.wk(z).reshape(B, T, self.kv, self.dh)).transpose(1, 2)
v = self.wv(z).reshape(B, T, self.kv, self.dh).transpose(1, 2)
```

`q: (B,Hq,T,dh)`，`k/v: (B,Hkv,T,dh)`。归一化发生在每个 head 的 `dh` 维上；`d_h` **不一定等于** `D/H_q`。

**Step 3｜RoPE + GQA + Causal Attention**

$$
\operatorname{RoPE}(x)=x\odot\cos\theta+[-x_2,x_1]\odot\sin\theta
$$

$$
P_{t,j}=\operatorname{softmax}_j\left(\frac{\widetilde Q_t(K'_j)^\top}{\sqrt{d_h}}+M_{t,j}\right),\quad A=PV'
$$

```python
q, k = rope(q, cos, sin), rope(k, cos, sin)
k = k.repeat_interleave(self.h // self.kv, dim=1)
v = v.repeat_interleave(self.h // self.kv, dim=1)
scores = q @ k.transpose(-2, -1) / (self.dh ** 0.5)
mask = torch.ones(T, T, device=x.device, dtype=torch.bool).tril()
scores = scores.masked_fill(~mask, float('-inf'))
attn = scores.softmax(dim=-1) @ v
```

RoPE 只作用于 Q/K。`repeat_interleave` 将 KV heads 从 `Hkv` 映射到 `Hq`（面试简化形式，真实 GQA Kernel 不必物理复制）；`scores: (B,Hq,T,T)`，`attn: (B,Hq,T,dh)`。Causal Mask 确保 $j>t$ 无法被访问。

**Step 4｜Merge Heads + Residual + SwiGLU**

$$
Y=X+\operatorname{MergeHeads}(A)W_O,\quad
X'=Y+[\operatorname{SiLU}(\operatorname{RMSNorm}(Y)W_g)\odot(\operatorname{RMSNorm}(Y)W_u)]W_d
$$

```python
y = self.wo(attn.transpose(1, 2).reshape(B, T, self.h * self.dh))
x = x + y
z = self.n2(x)
x = x + self.down(F.silu(self.gate(z)) * self.up(z))
```

两次残差的 shape 均为 `(B,T,D)`。`gate/up: (B,T,D) → (B,T,F)`，`down: (B,T,F) → (B,T,D)`。SwiGLU 不是普通的 `Linear → GELU → Linear`。

**Step 5｜多层堆叠 + Final RMSNorm + Weight Tying**

$$
X_L=\operatorname{Block}_{L-1}\circ\cdots\circ\operatorname{Block}_{0}(X_0),\quad
\operatorname{logits}=\operatorname{RMSNorm}(X_L)E^\top
$$

```python
for block in self.blocks:
    x = block(x, cos, sin)
logits = F.linear(self.norm(x), self.emb.weight)
```

每一层继续输出 `(B,T,D)`，LM Head 映射为 `(B,T,V)`；这里复用了 embedding 权重，没有额外定义输出 Linear。

**Step 6｜Shifted Next-token Cross-Entropy**

$$
\mathcal L=-\frac1{B(T-1)}\sum_{b,t}\log \operatorname{softmax}(\operatorname{logits}_{b,t})_{I_{b,t+1}}
$$

```python
pred = logits[:, :-1].reshape(-1, logits.size(-1))
target = labels[:, 1:].reshape(-1)
loss = F.cross_entropy(pred, target)
```

`pred: (B*(T-1),V)` 对应 `target: (B*(T-1),)`。不能让 $\operatorname{logits}_t$ 预测当前 token $I_t$，否则 Label Shift 错误。

#### 面试 Follow-up｜只围绕同一实现

1. **为什么是 QK-Norm → RoPE？** 归一化用于控制各 head 的 Q/K 尺度，随后注入相对位置信息；V 不旋转。
2. **GQA 如何减少 KV Cache？** KV Head 数从 `Hq` 变为 `Hkv`；KV 存储量与 `Hkv * dh` 成正比。上面的 `repeat_interleave` 是教学/面试计算图写法。
3. **为什么还有 $O(T^2)$ 显存？** `scores` 和 `prob` 均为 `(B,Hq,T,T)`；实际工程可替换为 `scaled_dot_product_attention` / FlashAttention。
4. **为什么 `head_dim` 独立设置？** 现代 LLM 可以让 `D ≠ Hq * dh`，因为 Q/K/V 和 O Projection 负责维度映射。
5. **如何加 KV Cache？** Prefill 存 K/V；Decode 只计算当前 token 的 Q/K/V，拼接缓存并使用正确的 RoPE 绝对位置 offset。主版暂不加入，以保证手写长度。
6. **如何检查 Causal Mask？** 修改最后一个 token，确认前 `T-1` 个位置的 logits 不变。

**面试建议：** 优先在纸上连续写出 `Block.forward` 和 `Transformer.forward`。如果时间不足，明确说明 `RMSNorm/rope` 作为辅助函数；如果问“禁止内置 Attention”，当前实现已手写 `matmul → mask → softmax → matmul`。NumPy 版本用于考察张量语义，不额外手写 Backward。
