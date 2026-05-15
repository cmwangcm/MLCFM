import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from utils import *


class NormalizationLayer(nn.Module):
    def __init__(self, feature_configs_dict, nm_cols, device='cpu', nm_method='meanstd'):
        super(NormalizationLayer, self).__init__()
        self.nm_method = nm_method
        self.device = device
        self.mean_ = torch.zeros(len(nm_cols), device=device)
        self.std_ = torch.ones(len(nm_cols), device=device)
        self.min_val = torch.zeros(len(nm_cols), device=device)
        self.max_val = torch.ones(len(nm_cols), device=device)

        for i, col in enumerate(nm_cols):
            if col not in feature_configs_dict:
                continue
            if nm_method == 'meanstd':
                self.mean_[i] = feature_configs_dict[col]['mean_']
                self.std_[i] = feature_configs_dict[col]['std_']
            elif nm_method == 'maxmin':
                self.max_val[i] = feature_configs_dict[col]['max_val']
                self.min_val[i] = feature_configs_dict[col]['min_val']
            elif nm_method == 'raw':
                pass
            else:
                raise Exception(f'No such nm_method {nm_method}')

    def forward(self, inputs):
        if self.nm_method == 'meanstd':
            return (inputs - self.mean_.to(inputs.device)) / self.std_.to(inputs.device)
        elif self.nm_method == 'maxmin':
            return (inputs - self.min_val.to(inputs.device)) / (self.max_val.to(inputs.device) - self.min_val.to(inputs.device))
        else:
            return inputs


class CategorizationLayer(nn.Module):
    def __init__(self, feature_configs_dict, ct_cols, device):
        super(CategorizationLayer, self).__init__()
        self.feature_configs_dict = feature_configs_dict
        self.device = device
        self.bins = []
        for col in ct_cols:
            self.bins.append(feature_configs_dict[col].get('bins', []))

    def forward(self, inputs):
        inputs_bin = []
        for i in range(inputs.shape[-1]):
            if len(self.bins[i]) > 0:
                bins = torch.tensor(self.bins[i], device=self.device)
                inputs_i_bin = torch.bucketize(inputs[..., i:i+1].contiguous(), bins)
            else:
                inputs_i_bin = inputs[..., i:i+1]
            inputs_bin.append(inputs_i_bin)
        inputs_bin = torch.concat(inputs_bin, dim=-1)
        return inputs_bin


class ResidualBlock(nn.Module):
    def __init__(self, hidden_size, activation=nn.Tanh, bias=True):
        super().__init__()
        self.linear1 = nn.Linear(hidden_size, hidden_size, bias)
        self.activation = activation()
        self.linear2 = nn.Linear(hidden_size, hidden_size, bias)

    def forward(self, x):
        identity = x
        out = self.linear1(x)
        out = self.activation(out)
        out = self.linear2(out)
        out += identity
        out = self.activation(out)
        return out