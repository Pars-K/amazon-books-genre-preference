from base import *
import torch, numpy as np, time, warnings
from torch import nn
from scipy.sparse import csr_matrix
torch.set_num_threads(4)
warnings.filterwarnings('ignore', message='Sparse CSR tensor support is in beta state.*')

def as_csr(x):
    return torch.sparse_csr_tensor(torch.from_numpy(x.indptr), torch.from_numpy(x.indices), torch.from_numpy(x.data), size=x.shape)

class SparseProjection(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, W):
        ctx.x = x
        return torch.sparse.mm(as_csr(x), W)

    @staticmethod
    def backward(ctx, grad):
        return (None, torch.sparse.mm(as_csr(ctx.x.T.tocsr()), grad.contiguous()))

class Net(nn.Module):

    def __init__(self, d=30000):
        super().__init__()
        self.W = nn.Parameter(torch.empty(d, 256))
        nn.init.xavier_uniform_(self.W)
        self.bias = nn.Parameter(torch.zeros(256))
        self.layers = nn.Sequential(nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 7))

    def forward(self, x):
        return self.layers(SparseProjection.apply(x, self.W) + self.bias)

def optimizer(net):
    return torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001, fused=True)
