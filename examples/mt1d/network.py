"""Self-contained affine-coupling INN; no optional remote packages required.

Same affine-coupling mechanism as the original GI-ION branch. The Gaussian
input density includes the model coordinates AND the observation-noise block.
"""
import torch
from torch import nn


class Coupling(nn.Module):
    def __init__(self, dim, width, seed):
        super().__init__()
        self.n = dim // 2
        g = torch.Generator().manual_seed(seed)
        p = torch.randperm(dim, generator=g)
        self.register_buffer('p', p)
        self.register_buffer('pinv', torch.argsort(p))
        self.net = nn.Sequential(nn.Linear(self.n,width), nn.SiLU(),
                                 nn.Linear(width,width), nn.SiLU(),
                                 nn.Linear(width,2*(dim-self.n)))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, reverse=False):
        if not reverse:
            x=x[:,self.p]
        a,b=x[:,:self.n],x[:,self.n:]
        s,t=self.net(a).chunk(2,1)
        s=.8*torch.tanh(s)
        if reverse:
            b=(b-t)*torch.exp(-s)
            return torch.cat((a,b),1)[:,self.pinv],-s.sum(1)
        return torch.cat((a,b*torch.exp(s)+t),1),s.sum(1)


class InvertibleBranch(nn.Module):
    def __init__(self, dim, width=128, blocks=8, seed=0):
        super().__init__()
        self.layers=nn.ModuleList([Coupling(dim,width,seed+i) for i in range(blocks)])

    def forward(self,x,reverse=False):
        jac=torch.zeros(x.shape[0],device=x.device,dtype=x.dtype)
        for layer in reversed(self.layers) if reverse else self.layers:
            x,j=layer(x,reverse)
            jac=jac+j
        return x,jac


def log_input_density(x, reverse_jacobian):
    return -.5*x.square().sum(1)+reverse_jacobian
