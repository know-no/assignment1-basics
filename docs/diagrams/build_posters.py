"""Build source-derived SVG teaching plates and a self-contained reading page."""
from pathlib import Path
from html import escape

ROOT = Path(__file__).resolve().parent
INK = '#1f2933'
GREEN = '#e2f0dc'
TEAL = '#dff1ec'
BLUE = '#e5eefb'
ORANGE = '#fff0da'

class Plate:
    def __init__(self, width, height, title, desc):
        self.width, self.height = width, height
        self.parts = [f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc"><title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc><defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="{INK}"/></marker></defs><style>text{{font-family:'PingFang SC','Microsoft YaHei','Noto Sans CJK SC',Arial,sans-serif;fill:{INK}}}.small{{fill:#526171}}.mono{{font-family:'SFMono-Regular',Consolas,monospace}}</style><rect width="100%" height="100%" fill="#fff"/>''']
    def rect(self,x,y,w,h,fill='#fff',stroke=INK,r=18,sw=2.5):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
    def text(self,x,y,value,size=25,weight=400,anchor='middle',fill=None,cls=''):
        style=f' style="fill:{fill}"' if fill else ''
        self.parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" class="{cls}"{style}>{escape(value)}</text>')
    def box(self,x,y,w,h,label,sub='',fill='#fff',size=25):
        self.rect(x,y,w,h,fill)
        self.text(x+w/2,y+(h/2+9 if not sub else h/2-4),label,size,600)
        if sub:self.text(x+w/2,y+h/2+25,sub,20,cls='small')
    def line(self,points,arrow=True,dash=False,width=3,color=INK):
        coords=' '.join(f'{x},{y}' for x,y in points)
        self.parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"'+(' marker-end="url(#arrow)"' if arrow else '')+(' stroke-dasharray="6 7"' if dash else '')+'/>')
    def dot(self,x,y):self.parts.append(f'<circle cx="{x}" cy="{y}" r="4.5" fill="{INK}"/>')
    def op(self,x,y,symbol):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="25" fill="white" stroke="{INK}" stroke-width="3"/>')
        self.text(x,y+12,symbol,39,400)
    def finish(self):return ''.join(self.parts)+'</svg>'

p=Plate(1500,1610,'SimpleTransformer：LLM 模型结构','自下向上阅读：Token IDs，Embedding，六个独立的 PreNorm Transformer Block，Final RMSNorm，LM Head，logits。每个块包含因果多头注意力与 SwiGLU FFN，以及两条残差旁路。右侧展开 FFN。')
p.text(65,78,'你的 LLM · SimpleTransformer',51,750,'start',fill='#187642')
p.text(67,122,'CS336 Assignment 1  /  当前源码结构  /  自下向上阅读',23,anchor='start',cls='small')
p.rect(200,175,610,1285,'#f0f2f4',r=46)
p.rect(245,510,520,695,GREEN,r=40)
p.text(268,542,'PreNorm',21,600,'start',fill='#30612e')
p.text(268,571,'TransformerBlock',21,600,'start',fill='#30612e')
# Main tensor path, rendered behind the nodes.
for a,b in [((500,1490),(500,1350)),((500,1280),(500,1152)),((500,1090),(500,1031)),((500,955),(500,905)),((500,855),(500,817)),((500,755),(500,712)),((500,650),(500,595)),((500,545),(500,457)),((500,395),(500,362)),((500,300),(500,267))]:p.line([a,b])
# Residual input x bypasses ln1 and attention. h bypasses ln2 and FFN.
p.line([(500,1190),(708,1190),(708,880),(525,880)])
p.dot(500,1190)
p.text(732,1080,'x',26,600)
p.line([(500,840),(708,840),(708,570),(525,570)])
p.dot(500,840)
p.text(732,735,'h',26,600)
p.box(345,1490,310,64,'Token IDs','',BLUE)
p.text(675,1530,'[B, T]',23,anchor='start',cls='small')
p.box(340,1280,320,70,'Token Embedding','[B, T, D]',BLUE)
p.box(335,1090,330,62,'RMSNorm 1')
p.box(330,955,340,76,'Causal Multi-Head','Self-Attention + RoPE',TEAL)
p.op(500,880,'+')
p.box(335,755,330,62,'RMSNorm 2')
p.box(340,650,320,62,'FFN · SwiGLU',fill=ORANGE)
p.op(500,570,'+')
p.box(335,395,330,62,'Final RMSNorm')
p.box(340,300,320,62,'Linear · LM Head',fill=BLUE)
p.box(345,205,310,62,'Logits [B, T, V]',fill=BLUE)
p.text(225,1395,'SimpleTransformer',20,600,'start',cls='small')
p.text(225,1423,'.forward',20,600,'start',cls='small')
p.text(225,790,'6×',45,750,'end',fill='#187642')
p.text(220,824,'独立层',23,600,'end',fill='#187642')
p.text(220,858,'权重各异',20,anchor='end',cls='small')
p.box(32,963,150,62,'RoPE',size=25)
p.line([(182,994),(330,994)],dash=True)
p.text(182,1053,'仅作用于 Q / K',19,anchor='middle',cls='small')
# Numeric configuration and interpretation.
p.rect(875,190,560,282,'#f7faf7',stroke='#b5cbb8',r=24,sw=2)
p.text(903,232,'train.py 默认配置示例',28,700,'start')
for y,s in [(277,'6 层 · D = 256 · 约 6.43M 参数'),(316,'Q / K / V 各 8 头 · 每头 d = 32'),(355,'FFN 中间维 F = 1024 · 词表 V = 256'),(394,'模型输入上限 256 tokens'),(433,'RoPE 表 1024 positions · θ = 10000')]:p.text(903,y,s,23,anchor='start')
# FFN inset, expanded with actual storage orientation.
p.rect(875,515,560,657,ORANGE,stroke='#be8b3e',r=28)
p.text(902,555,'FFN 展开 · 每个 token 独立变换',26,700,'start')
p.line([(660,681),(875,681)],arrow=False,dash=True,color='#9a7239')
p.text(790,663,'展开',20,cls='small')
# z branches to both projections; gate rises into product.
p.line([(1155,1100),(1155,1070),(1003,1070),(1003,1020)])
p.line([(1155,1070),(1290,1070),(1290,1020)])
p.dot(1155,1070)
p.line([(1003,958),(1003,908)])
p.line([(1003,846),(1003,789),(1130,789)])
p.line([(1290,958),(1290,789),(1180,789)])
p.line([(1155,764),(1155,717)])
p.line([(1155,655),(1155,618)])
p.box(1035,1100,240,48,'z = ln2(h)',size=23)
p.box(898,958,210,62,'z @ W1',size=25)
p.box(1185,958,210,62,'z @ W3',size=25)
p.text(990,938,'[B, T, F]',20,anchor='end',cls='small')
p.text(1310,928,'[B, T, F]',20,anchor='start',cls='small')
p.box(898,846,210,62,'SiLU / Swish',size=24)
p.op(1155,789,'×')
p.text(1250,749,'逐元素乘 ⊙',21)
p.box(1035,655,240,62,'@ W2',size=26)
p.text(1155,606,'输出 [B, T, D]',23,600)
p.text(1155,1136,'',1)
p.text(885,1224,'FFN(z) = [SiLU(zW1) ⊙ (zW3)] W2',23,600,'start')
p.text(885,1261,'W1 / W3: [D, F]      W2: [F, D]',22,anchor='start',cls='small')
p.text(885,1311,'Attention：在可见 token 之间汇总信息',23,anchor='start')
p.text(885,1350,'FFN：在每个 token 内变换特征',23,anchor='start')
p.text(885,1389,'两次相加均保持 [B, T, D]，继续送入下一层',23,anchor='start')
p.text(65,1580,'源码：full_llm.py:31–70 · ffn.py:19–28 · train.py:129–136  |  当前工作区 5fbddfd + 本地改动',19,anchor='start',cls='small')
llm=p.finish()
(ROOT/'llm-poster.svg').write_text(llm)

p=Plate(1500,1670,'RoPE Causal Multi-Head Self-Attention','从归一化输入生成 Q K V，全宽投影后拆为多个头；仅 Q K 做 RoPE。计算缩放点积、因果 mask 和 softmax，用权重汇总 V，合头后输出投影。旁边用四个 token 展示下三角因果 mask。')
p.text(65,77,'你的 Attention · Q / K / V 数据流',49,750,'start',fill='#187642')
p.text(67,119,'CasualMultiHeadSelfAttentionRoPE.forward  /  自上向下阅读',23,anchor='start',cls='small')
p.box(515,161,460,76,'u = RMSNorm 1(x)','[B, T, D] · 默认 D = 256',BLUE)
# Parallel full-width projections.
p.line([(745,237),(745,276),(300,276),(300,320)])
p.line([(745,276),(745,320)])
p.line([(745,276),(1200,276),(1200,320)])
p.dot(745,276)
for x,label in [(140,'Q = u @ Wqᵀ'),(585,'K = u @ Wkᵀ'),(1040,'V = u @ Wvᵀ')]:p.box(x,320,320,88,label,'投影后 [B, T, D]',BLUE,26)
for x in [300,745,1200]:p.line([(x,408),(x,454)])
for x in [140,585,1040]:p.box(x,454,320,79,'Split heads','[B, H, T, d] · H = 8, d = 32',TEAL,25)
for x in [300,745]:p.line([(x,533),(x,585)])
p.box(140,585,320,79,'RoPE(Q, positions)','Q′ · 形状保持不变',GREEN)
p.box(585,585,320,79,'RoPE(K, positions)','K′ · 形状保持不变',GREEN)
p.text(990,628,'位置',22,600)
p.line([(970,643),(905,643)],dash=True)
p.text(65,709,'相邻维度对旋转',20,anchor='start',cls='small')
p.text(65,740,'(0,1), (2,3), …',20,anchor='start',cls='small')
# Scores combine Q' and K'; V bypasses every score operation.
p.line([(300,664),(300,778),(485,778)])
p.line([(745,664),(745,737)])
p.box(485,737,460,82,'S = Q′ @ K′ᵀ / √d','[B, H, T, T] · 每行是一条 query',BLUE,28)
p.line([(715,819),(715,872)])
p.box(485,872,460,82,'Causal mask','未来位置填 −∞；包含当前位置',ORANGE,28)
p.line([(715,954),(715,1007)])
p.box(485,1007,460,82,'P = softmax(S_masked)','沿 keys 维归一化 · [B, H, T, T]',ORANGE,26)
p.line([(715,1089),(715,1142)])
p.box(485,1142,460,82,'C = P @ V','加权汇总 · [B, H, T, d]',TEAL,29)
p.line([(1200,533),(1200,1183),(945,1183)])
p.text(1225,794,'V 不经过 RoPE',23,600,'start')
p.text(1225,829,'保留内容向量',22,anchor='start',cls='small')
p.line([(715,1224),(715,1277)])
p.box(485,1277,460,82,'Merge heads','[B, H, T, d] → [B, T, D]',TEAL,28)
p.line([(715,1359),(715,1412)])
p.box(485,1412,460,82,'out = merge(C) @ Woᵀ','[B, T, D] · 返回块内，与原始 x 相加',BLUE,26)
# Boolean causal matrix: rows are queries, columns keys.
p.rect(55,857,365,439,'#f8fafc',stroke='#c5cdd6',r=22,sw=2)
p.text(237,898,'T = 4：允许看哪里？',25,700)
p.text(237,933,'列 = Key 的位置 j',20,cls='small')
for j in range(4):p.text(160+j*52,969,str(j),20)
for i in range(4):
    p.text(106,1015+i*52,str(i),20)
    for j in range(4):
        p.rect(135+j*52,986+i*52,48,48,GREEN if j<=i else '#e9edf1',stroke='#fff',r=5,sw=2)
        p.text(159+j*52,1017+i*52,'1' if j<=i else '0',21,600,fill='#236531' if j<=i else '#8a95a0')
p.text(235,1232,'行 = Query 位置 i；1 表示可见',19,cls='small')
p.text(235,1271,'位置 2 可看 0、1、2，不能看 3',20)
p.rect(1025,1277,415,217,'#f8fafc',stroke='#c5cdd6',r=22,sw=2)
p.text(1051,1321,'为什么合头后还要 Wo？',25,700,'start')
p.text(1051,1365,'Merge：把各头结果并排拼接',22,anchor='start')
p.text(1051,1407,'Wo：学习如何重新组合这些特征',22,anchor='start')
p.text(1051,1451,'跨 token 的汇总已经在 P @ V 完成',20,anchor='start',cls='small')
p.text(65,1553,'形状示例 B=2, T=4：输入 [2,4,256] → Q/K/V [2,8,4,32] → P [2,8,4,4] → 输出 [2,4,256]',23,600,'start')
p.text(65,1596,'这里是 MHA：Q / K / V 头数相同。当前 forward 显式计算完整 T×T 分数矩阵，没有 KV cache。',22,anchor='start',cls='small')
p.text(65,1640,'源码：casual_multi_head_self_attention.py:95–147 · rope.py:13–43  |  当前工作区默认调用路径',19,anchor='start',cls='small')
attn=p.finish()
(ROOT/'attention-poster.svg').write_text(attn)

# FFN explanation mirrors the source-grounded section in README.md.
ffn_explanation = '<section class="ffn-doc" id="ffn"><h2>FFN 的计算过程与原理</h2>\n<h3>先看它在 Block 里负责什么</h3>\n<p>Attention 已经把可见上下文的信息写入 <code>h</code>。接下来，FFN 对每个位置的向量做一次<strong>由输入决定门控强度的特征变换</strong>，产生这一层要加回主路的更新量。对 FFN 而言，不同位置分别计算，但所有位置共用同一组 <code>W1/W3/W2</code>；并不是每个 token 都有一套参数。</p>\n<p>调用入口在 <a href="../../cs336_basics/full_llm.py#L31">full_llm.py</a> 第 31–33 行：<code>h + self.ffn(self.ln2(h))</code>。下文把 FFN 输入记为 <code>U=ln2(h)</code>，对应 <a href="../../cs336_basics/ffn.py#L19">ffn.py</a> 中名为 <code>x</code> 的形参。输入和返回值都是 <code>[B,T,D]</code>，中间宽度为 <code>F</code>；FFN 持有三个可训练的权重矩阵，本次 forward 只读取它们，不更新参数。</p>\n<pre><code class="language-text">U = ln2(h) [B,T,D]\n      ├── @ W1 [D,F] ── a ── SiLU(a) ── gate ──┐\n      └── @ W3 [D,F] ──────────────────── up ────⊙\n                                                 │ [B,T,F]\n                                              @ W2 [F,D]\n                                                 ↓\n                                            Δh [B,T,D]\n                                                 ↓ 返回 Block\n                                            y = h + Δh\n</code></pre>\n<p>图中 <code>@</code> 是矩阵乘法，会对输入特征维求和；<code>⊙</code> 对应代码里的 <code>*</code>，只把同一位置、同一中间通道的两个数相乘。RMSNorm 和最后的残差相加在 Block 中执行，不在 <code>FFN.forward</code> 内。</p>\n<h3>逐行走一遍：从 D 维进入 F 维，再回到 D 维</h3>\n<p>完整计算公式是：<code>FFN(U) = [SiLU(UW1) ⊙ (UW3)] W2</code>。当前默认 <code>D=256,F=1024</code>，因此不是把原向量复制四份，而是通过学习到的矩阵生成 1024 个特征组合。</p>\n<pre><code class="language-python"># cs336_basics/ffn.py:19–28；这里的 x 就是 U=ln2(h)。\ngate_linear = x @ self.w1              # a: [B,T,D] @ [D,F] → [B,T,F]\ngate = standard_swish(gate_linear)     # SiLU(a) = a * sigmoid(a)，形状不变\nup = x @ self.w3                       # 同一个 x 的另一组投影 → [B,T,F]\nintermediate = gate * up               # 逐元素门控 → [B,T,F]\nreturn intermediate @ self.w2          # [B,T,F] @ [F,D] → [B,T,D]\n</code></pre>\n<ol>\n<li><strong><code>gate_linear = U @ W1</code>：生成门控分支的特征。</strong> 对一个位置的向量 <code>u</code>，第 <code>j</code> 个中间通道是 <code>a_j = Σ_i u_i W1[i,j]</code>。每个通道都能读取完整的 D 维输入，并非只读取某个 Attention head 的切片。<code>W1</code> 决定如何把当前表示投影为门控所需的特征。</li>\n<li><strong><code>gate = SiLU(a)</code>：引入平滑的非线性。</strong> <a href="../../cs336_basics/swish.py#L5">swish.py</a> 第 5–8 行实际计算 <code>a * torch.sigmoid(a)</code>，也就是 β=1 的 Swish/SiLU。<code>sigmoid(a)</code> 在 0～1 之间，但乘上 <code>a</code> 后，真正的 <code>gate</code> 不受这个区间限制：<code>SiLU(-1)≈-0.2689</code>、<code>SiLU(0)=0</code>、<code>SiLU(2)≈1.7616</code>。它不是 attention 概率，没有归一化和“加起来等于 1”的要求。</li>\n<li><strong><code>up = U @ W3</code>：生成将被门控调制的内容。</strong> <code>W3</code> 与 <code>W1</code> 是分别创建的参数矩阵；两条分支读取同一个 U，没有前后依赖。因此 <code>up</code> 不是 <code>gate @ W3</code>。将这一路称为“内容分支”是帮助读图的说法，具体通道表达什么由训练决定。</li>\n<li><strong><code>intermediate = gate * up</code>：让两种投影发生相互作用。</strong> 对每个通道，<code>c_j = SiLU(a_j) × up_j</code>。gate 为 0 时该通道结果为 0；绝对值小于 1 时缩小 up 的幅度；绝对值大于 1 时放大；gate 为负时还会翻转非零 up 的符号。两条分支都取决于当前 u，因此这是输入相关的调制。这里没有沿 token 维求和，也没有让不同通道互相相乘。</li>\n<li><strong><code>Δh = intermediate @ W2</code>：重新组合 F 个通道。</strong> 第 <code>k</code> 个输出特征是 <code>Δh_k = Σ_j c_j W2[j,k]</code>。它把门控后的中间表示组合为 D 维更新量，返回 Block 后才能与 D 维的 h 相加。相加的是 <code>h + Δh</code>，不是 <code>U + Δh</code>。</li>\n</ol>\n<h3>为什么要扩维、分两路，又投影回来？</h3>\n<p>扩维提供更宽的中间特征空间，让不同的投影组合经过非线性和门控，再被组合回主路。<strong>它不会凭空增加输入信息，也不保证 F 越大模型就越好</strong>；这里的设计收益是增加可学习的中间通道，相应代价是更多参数和计算。当前无 bias 的 FFN 有 <code>DF + DF + FD = 3DF</code> 个参数；默认每层为 <code>3×256×1024 = 786,432</code> 个。</p>\n<p>两条分支让“内容怎样投影”和“这些内容怎样被调制”由不同矩阵学习；逐元素乘法把它们联系起来。这是理解公式的方式，不意味着某一通道必然学成可命名的语义开关。<code>W2</code> 则负责把门控结果重新组合，并恢复残差主路的宽度：若直接返回 <code>[B,T,F]</code>，默认 F=1024 与 D=256 不同，后面的残差相加会发生形状错误。</p>\n<p>注意不要把“有两个投影”与“只是一个大线性层”混为一谈。普通的连续线性投影 <code>U @ A @ B</code> 可以合并为 <code>U @ (A @ B)</code>；这里存在 SiLU 和两路输出相乘，不能这样合并。即使只去掉 SiLU，<code>(UW1) ⊙ (UW3)</code> 仍含乘法交互，也不是关于 U 的单个线性变换。</p>\n<h3>手算一个 token：看见每一步到底改了什么</h3>\n<p>为便于计算，临时取 <code>D=2,F=3</code>，只看一个位置的 FFN 输入 <code>u=[1,-1]</code>，并人为指定下面的矩阵。<strong>这是手算示例，不是默认模型配置或训练得到的权重。</strong> <code>B=T=1</code> 时实际张量形状为 <code>[1,1,2]</code>。</p>\n<pre><code class="language-text">         ┌ 1  0  1 ┐           ┌ 2   1  0 ┐           ┌ 1   1 ┐\nW1 =     └ 0  1  1 ┘    W3 =   └ 1  -1  1 ┘    W2 =  │ 1  -1 │\n                                                      └ 2   1 ┘\n</code></pre>\n<div class="table-scroll"><table>\n<thead>\n<tr>\n<th>源码动作</th>\n<th>得到的向量（约值）</th>\n<th>怎样算出来</th>\n</tr>\n</thead>\n<tbody>\n<tr>\n<td><code>a = u @ W1</code></td>\n<td><code>[1, -1, 0]</code></td>\n<td>第三个通道是 <code>1×1 + (-1)×1 = 0</code></td>\n</tr>\n<tr>\n<td><code>gate = SiLU(a)</code></td>\n<td><code>[0.7311, -0.2689, 0]</code></td>\n<td>分别计算 <code>a_j × sigmoid(a_j)</code></td>\n</tr>\n<tr>\n<td><code>up = u @ W3</code></td>\n<td><code>[1, 2, -1]</code></td>\n<td>第二个通道是 <code>1×1 + (-1)×(-1) = 2</code></td>\n</tr>\n<tr>\n<td><code>c = gate * up</code></td>\n<td><code>[0.7311, -0.5379, 0]</code></td>\n<td>第二个通道变负；第三个通道被压到 0</td>\n</tr>\n<tr>\n<td><code>Δh = c @ W2</code></td>\n<td><code>[0.1932, 1.2689]</code></td>\n<td>两维分别是 <code>c₀+c₁+2c₂</code>、<code>c₀-c₁+c₂</code></td>\n</tr>\n</tbody>\n</table></div>\n<p>最后返回 <code>[0.1932,1.2689]</code>，由调用方加到原来的 h 上。不能直接把示例输入 <code>u=[1,-1]</code> 当成残差 h，因为这里的 u 对应归一化后的输入。这个数值过程已经用当前 <code>FFN.forward</code> 核对。</p>\n<p>再放回 <code>B=2,T=4</code> 的默认模型：两条分支都从 <code>[2,4,256]</code> 变成 <code>[2,4,1024]</code>，SiLU 和相乘保持 <code>[2,4,1024]</code>，W2 产生 <code>[2,4,256]</code>。这些矩阵乘法可以一次批量计算全部位置。保持其他位置的 U 不变、只修改 <code>U[0,2,:]</code> 时，FFN 只会改变对应的 <code>Δh[0,2,:]</code>。这不代表该位置的向量不含上下文——它在进入 FFN 之前已经过 Attention。</p>\n<h3>与当前实现对应的边界和自测</h3>\n<div class="table-scroll"><table>\n<thead>\n<tr>\n<th>参数</th>\n<th>当前存储形状</th>\n<th>当前乘法</th>\n</tr>\n</thead>\n<tbody>\n<tr>\n<td>FFN <code>w1/w3</code></td>\n<td><code>[D,F]</code></td>\n<td><code>U @ w1</code>、<code>U @ w3</code></td>\n</tr>\n<tr>\n<td>FFN <code>w2</code></td>\n<td><code>[F,D]</code></td>\n<td><code>intermediate @ w2</code></td>\n</tr>\n<tr>\n<td>Attention <code>wq/wk/wv/wo</code></td>\n<td><code>[D,D]</code></td>\n<td><code>x @ w.T</code></td>\n</tr>\n<tr>\n<td>LM head <code>weight</code></td>\n<td><code>[V,D]</code></td>\n<td><code>x @ weight.T</code></td>\n</tr>\n</tbody>\n</table></div>\n<p>来源：<a href="../../cs336_basics/ffn.py#L13">ffn.py</a> 第 13–28 行、<a href="../../cs336_basics/linear.py#L9">linear.py</a> 第 9–18 行。完整模型实际调用 <code>FFN</code> 类；「SwiGLU FFN」描述的是它的公式，并不表示调用 <code>swi_glu.py</code> 中的独立类。当前 FFN 没有 bias、dropout、head 划分或 token mask；它们都不是这段计算里的隐藏步骤。本文使用训练入口明确传入的 <code>d_ff=1024</code>；<code>ffn.py:11</code> 的省略值回退表达式使用 <code>/</code>，会产生 float，不能把该分支当作已经验证可用的自动维度选择。</p>\n<p>把这段源码压缩成一句话：<strong>W1/SiLU 生成门控，W3 生成内容，逐元素乘法调制每个通道，W2 组合成 D 维更新量，Block 再加回 h。</strong> 上面的逐行说明和手算表分别对应它的形状变化与具体数值变化。</p>\n<ol>\n<li>gate 为 <code>-0.2</code>、up 为 <code>3</code> 时，中间结果是什么？能否把 gate 当作概率？</li>\n<li>为什么 <code>up</code> 从 U 出发，而不是从 gate 出发？<code>*</code> 在这里是否对 token 维求和？</li>\n<li>为什么默认 FFN 不能直接返回 intermediate？最终残差加回的是 U 还是 h？</li>\n</ol>\n<details>\n<summary>展开 FFN 自测答案</summary>\n<ol>\n<li>结果为 <code>-0.6</code>；gate 是 SiLU 输出，可以为负或大于 1，不是概率。</li>\n<li>这是两个分别学习的投影分支，源码是 <code>up = x @ self.w3</code>。<code>*</code> 逐元素相乘，不对任何维度求和。</li>\n<li>intermediate 的宽度是 F=1024，h 的宽度是 D=256；需 W2 投影回 D 后才能相加。加回的是归一化之前的 h。</li>\n</ol>\n</details>\n</section>'

# A portable reading page, keeping both vector graphics inline.
html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CS336 · 我的 LLM 与 Attention 图解</title><link rel="icon" href="data:,"><style>
:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f1f4f0;color:#21302a;font:17px/1.85 -apple-system,BlinkMacSystemFont,'PingFang SC',sans-serif}main{max-width:1260px;margin:auto;padding:46px 28px 70px}header{padding:8px 8px 26px}h1{font-size:38px;line-height:1.35;margin:8px 0 18px}p{max-width:980px}a{color:#176e49;text-underline-offset:4px}nav{display:flex;gap:12px;flex-wrap:wrap}nav a,.tabs button{border:1px solid #c6d4c8;border-radius:9px;background:white;padding:9px 15px;text-decoration:none;color:#24563c;font:inherit}.tabs{display:flex;gap:10px;margin:25px 0 14px;flex-wrap:wrap}.tabs button{cursor:pointer}.tabs button[aria-selected=true]{background:#176e49;color:white;border-color:#176e49}.plate{background:white;border:1px solid #d4ded5;border-radius:18px;box-shadow:0 12px 36px #233c2010;overflow:visible}.plate svg{width:100%;height:auto;display:block}section[hidden]{display:none}.caption{padding:0 24px 24px;color:#4c5a50;font-size:15px}.notes{background:white;border-radius:16px;padding:25px 32px;margin-top:24px}h2{font-size:25px;margin:0 0 12px}h3{font-size:20px;margin:23px 0 8px}code{background:#eef3ed;border-radius:4px;padding:2px 5px}li{margin:5px 0}details{border-top:1px solid #dce5dc;margin-top:16px;padding-top:14px}summary{cursor:pointer;font-weight:600}.muted{font-size:14px;color:#6d7b71}.formula{font:19px/1.9 'SFMono-Regular',Consolas,monospace;overflow-wrap:anywhere}.ffn-doc{margin-top:32px;padding-top:26px;border-top:1px solid #dce5dc}.ffn-doc pre{font:14px/1.7 monospace;overflow-x:auto;background:#f2f6f0;padding:16px;border-radius:8px}.ffn-doc pre code{background:none;padding:0}.table-scroll{overflow-x:auto}.ffn-doc table{width:100%;border-collapse:collapse;font-size:15px;margin:16px 0}.ffn-doc th,.ffn-doc td{border:1px solid #d5dfd5;padding:9px 12px;text-align:left;vertical-align:top}.ffn-doc th{background:#eef4ea}.tip{border-left:3px solid #70a27a;padding-left:16px}@media(max-width:640px){main{padding:20px 12px}h1{font-size:28px}.notes{padding:20px}.plate{border-radius:9px}}@media print{body{background:white}main{padding:0;max-width:none}nav,.tabs,.muted{display:none}section[hidden]{display:block}.plate{box-shadow:none;break-after:page;border:0}.notes{break-before:page}}</style>
<main><header><div class="muted">CS336 ASSIGNMENT 1 · 源码图解</div><h1>一张图看模型，一张图拆 Attention</h1><p>你的 <strong>SimpleTransformer</strong> 把 token IDs 变成向量，依次送过多个 Transformer Block，再为每个位置输出词表 logits。每个 Block 先用 Attention 汇总可见上下文，再用 FFN 变换该位置的特征；两条残差路径把子层输入直接加回输出。</p><nav><a href="#ffn">FFN 计算过程 ↓</a><a href="llm-overview.html">模型交互图 ↗</a><a href="attention-detail.html">Attention 交互图 ↗</a><a href="README.md">源码逐步说明 ↗</a><a href="llm-poster.png" download>下载 LLM PNG</a><a href="attention-poster.png" download>下载 Attention PNG</a></nav></header>
<div class="tabs" role="tablist" aria-label="切换图解"><button id="tab-model" role="tab" aria-selected="true" aria-controls="model">01 · LLM 总览与 FFN</button><button id="tab-attn" role="tab" aria-selected="false" aria-controls="attn" tabindex="-1">02 · Attention 展开</button></div>
<section class="plate" id="model" role="tabpanel" aria-labelledby="tab-model">'''+llm+'''<div class="caption">自下向上阅读。绿色区域是一个完整 Block，重复 N 次；每层都有自己的参数。点击 <a href="llm-poster.svg">SVG 原图</a> 可放大查看。</div></section><section class="plate" id="attn" role="tabpanel" aria-labelledby="tab-attn" hidden>'''+attn+'''<div class="caption">自上向下阅读。Q/K 生成匹配权重，V 提供被汇总的内容；显式的绿色矩阵展示默认因果规则。打开 <a href="attention-poster.svg">SVG 原图</a> 可放大查看。</div></section>
<article class="notes"><h2>沿着一次 forward 理解图中的箭头</h2><p>设输入是两条、每条 4 个 token 的序列，即 <code>[B,T]=[2,4]</code>。Embedding 查表后得到 <code>[2,4,256]</code>。这个形状经过每个 Block 都保持不变：第一次相加的两项是原始输入 x 和 Attention 输出；第二次相加的两项是 h 和 FFN 输出。</p><div class="formula">h = x + Attention(ln1(x))<br>y = h + FFN(ln2(h))</div><p>进入 Attention 后，三个全宽投影分别生成 Q/K/V，再把 256 维重排为 8 个 32 维的头：<code>[2,8,4,32]</code>。只对 Q/K 做 RoPE，随后得到 <code>[2,8,4,4]</code> 的分数与概率矩阵。每个位置只看自己和之前的位置；例如位置 2 的权重只分配给位置 0、1、2。用这些权重汇总 V，再合头与投影，回到 <code>[2,4,256]</code>。</p><p>FFN 的两路投影把特征扩为 1024 维，一路经过 SiLU，再和另一路逐元素相乘，最后回到 256 维。它不会在不同 token 之间求和。6 个独立 Block 处理后，Final RMSNorm 与 LM Head 输出 <code>[2,4,256]</code> 的 logits。这里最后的 256 是词表大小 V，与隐藏宽度 D 恰好同值，含义不同。</p><div class="tip"><strong>图上数值来自 train.py 的 CLI 默认值。</strong>模型本身可配置；这里展示的不是某个已训练 checkpoint。默认输入上限为 256 tokens，而 RoPE 预计算 1024 个位置，两个数控制不同的边界。</div>
<h3>读图时容易混淆的三件事</h3><ul><li><strong>拆头发生在全宽投影之后。</strong>每一路先读入完整 D 维向量，再重排出 H 个头。</li><li><strong>⊕ 与 ⊙ 不同。</strong>Block 中是逐元素加法；FFN 内部是逐元素门控乘法。</li><li><strong>模型输出 logits。</strong>生成逻辑再取最后位置的 logits 并采样。当前实现每一步重新计算输入窗口，没有 KV cache。</li></ul>
<details><summary>源码入口与实现边界</summary><p><code>full_llm.py:31–33</code> 定义残差块，<code>:55–70</code> 定义整个模型前向；<code>casual_multi_head_self_attention.py:108–147</code> 定义 RoPE MHA，<code>rope.py:26–43</code> 定义相邻维度旋转；<code>ffn.py:19–28</code> 定义实际使用的 SwiGLU FFN。项目中的 <code>scale_dot_production_attention</code> 是独立教学函数，当前 MHA 在自己的 forward 内直接写了同样的核心运算。</p><p>完整模型先拒绝超过 context_length 的输入，因此 Attention 中要求 T&gt;context_length 的局部窗口分支不在这条默认主线上触发。显式传入 mask 的独立 Attention 调用以该 mask 为准；本图展示默认的下三角 mask。</p></details>
<details><summary>自测：不看图，你能还原这三个位置吗？</summary><ol><li>第一次残差相加，加回的是 x 还是 ln1(x)？</li><li>为什么 RoPE 之后 Q 的形状不变，但分数矩阵最后两维变成 T×T？</li><li>合头之后已经恢复 D 维，Wo 还承担什么工作？</li></ol><p>答案：① 加回 x。② RoPE 在每个向量内部旋转维度对；Q′K′ᵀ 才为每个 query 与每个 key 计算分数。③ 合头只拼接结果，Wo 学习如何重新组合各头的特征。</p></details>
<p class="muted">源码快照：当前工作区 HEAD 5fbddfd，包含已有 attention 本地改动；2026-09-10 核实。默认小实例 CPU forward 已验证 [2,4] → [2,4,256]。完整来源与测试边界见 README.md。</p></article></main><script>
const tabs=[...document.querySelectorAll('[role=tab]')];function select(i){tabs.forEach((b,j)=>{b.setAttribute('aria-selected',i===j?'true':'false');b.tabIndex=i===j?0:-1;document.getElementById(b.getAttribute('aria-controls')).hidden=i!==j;});}tabs.forEach((b,i)=>{b.addEventListener('click',()=>select(i));b.addEventListener('keydown',e=>{let j=i;if(e.key==='ArrowRight')j=(i+1)%tabs.length;else if(e.key==='ArrowLeft')j=(i+tabs.length-1)%tabs.length;else if(e.key==='Home')j=0;else if(e.key==='End')j=tabs.length-1;else return;e.preventDefault();select(j);tabs[j].focus();});});
</script></html>'''
html = html.replace('<h3>读图时容易混淆的三件事</h3>', ffn_explanation + '<h3>读图时容易混淆的三件事</h3>')

# SVGs are repeated inline; use unique accessible title/desc IDs per panel.
for prefix, svg in [('model',llm),('attn',attn)]:
    html=html.replace(svg,svg.replace('id="title"',f'id="{prefix}-title"').replace('id="desc"',f'id="{prefix}-desc"').replace('aria-labelledby="title desc"',f'aria-labelledby="{prefix}-title {prefix}-desc"').replace('id="arrow"',f'id="{prefix}-arrow"').replace('url(#arrow)',f'url(#{prefix}-arrow)'))
(ROOT/'index.html').write_text(html)
print('Created llm-poster.svg, attention-poster.svg, index.html')
