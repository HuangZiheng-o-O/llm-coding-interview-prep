#### LLaMA-style Transformer 核心公式（原始 Markdown，行间公式统一 $$...$$）

（1）Token Embedding

$$
X_0=E[\mathrm{input\_ids}]\in\mathbb R^{B\times T\times D}
$$

（2）RMSNorm

$$
\mathrm{RMSNorm}(x)=\gamma\odot\frac{x}{\sqrt{\frac{1}{D}\sum_{j=1}^{D}x_j^2+\epsilon}}
$$

（3）RoPE

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
$$

$$
\widetilde Q_p=R_pQ_p,\quad\widetilde K_p=R_pK_p
$$

（4）Grouped-Query Attention

$$
r=H_q/H_{kv},\quad K'=\mathrm{repeat\_heads}(\widetilde K,r),\quad V'=\mathrm{repeat\_heads}(V,r)
$$

$$
A=\mathrm{softmax}\left(\frac{\widetilde Q(K')^\top}{\sqrt{d}}+M\right),\quad \mathrm{GQA}(X)=\mathrm{Merge}(AV')W_O
$$

（5）SwiGLU + Pre-Norm Residual

$$
\mathrm{SwiGLU}(X)=\left[\mathrm{SiLU}(XW_g)\odot(XW_u)\right]W_d
$$

$$
U_l=X_l+\mathrm{GQA}(\mathrm{RMSNorm}_1(X_l)),\quad X_{l+1}=U_l+\mathrm{SwiGLU}(\mathrm{RMSNorm}_2(U_l))
$$

（6）LM Head 与 Next-Token CE

$$
Z=\mathrm{RMSNorm}(X_L)W_{\mathrm{vocab}}
$$

$$
\mathcal L=-\frac{1}{B(T-1)}\sum_{b=1}^{B}\sum_{t=0}^{T-2}\log p_\theta(x_{b,t+1}\mid x_{b,\le t})
$$
