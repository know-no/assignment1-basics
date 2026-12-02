
import torch.nn as nn
import torch

from cs336_basics.swish import standard_swish 

class FFN(nn.Module):
    def __init__(self, d_model:int, dff:int | None):
        super().__init__()
        self.d_model = d_model
        self.dff = dff if dff else self.d_model / 3 * 8
        
        self.w1 = nn.Parameter(torch.randn(self.d_model, self.dff))
        self.w3 = nn.Parameter(torch.randn(self.d_model, self.dff))

        self.w2 = nn.Parameter(torch.randn(self.dff, self.d_model))

    def forward(self, x:torch.Tensor):
        # 先升维，扩充到更宽的中间维度； 这个让每个token内部的维度相互交流信息，而不是 token 之间交流信息，注意力是 token 之间交流
        gate_linear = x @ self.w1
        gate = standard_swish(gate_linear) # 非线性激活函数，上面的升维主要是为了激活值

        up = x @ self.w3 # 升维

        intermediate = gate * up 

        return intermediate @ self.w2 # 降维

    def merge_forward(self, x: torch.Tensor):
        w13 = torch.cat((self.w1, self.w3), dim=-1)
        gate_linear, up = (x @ w13).chunk(2, dim=-1)
        intermediate = standard_swish(gate_linear) * up
        return intermediate @ self.w2 # 降维
