import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input, adj):
        support = torch.mm(input, self.weight)
        if adj.is_sparse:
            output = torch.sparse.mm(adj, support)
        else:
            output = torch.mm(adj, support)
        if self.bias is not None:
            output += self.bias
        return output

class GCN(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout=0.5, num_layers=2):
        super(GCN, self).__init__()
        self.layers = nn.ModuleList()
        self.num_layers = num_layers
        self.dropout = dropout

        self.layers.append(GraphConvolution(nfeat, nhid))
        for _ in range(num_layers - 2):
            self.layers.append(GraphConvolution(nhid, nhid))
        self.layers.append(GraphConvolution(nhid, nclass))

    def forward(self, x, adj):
        for i, layer in enumerate(self.layers):
            x = layer(x, adj)
            if i < self.num_layers - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        feat = x
        output = F.log_softmax(x, dim=1)
        return feat, output
