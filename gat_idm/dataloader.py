import torch
from torch.utils.data import Dataset
import numpy as np
from torch_geometric.data import Data, Batch
from torch_geometric.utils import add_self_loops

from utils import *

def collate_fn(batch):
    dec_base_list = torch.from_numpy(np.array([item[1] for item in batch]))
    dec_graph_list = [item[2] for item in batch]
    T = len(dec_graph_list[0])
    dec_graph_list_T = [Batch.from_data_list([g[t] for g in dec_graph_list]) for t in range(T)]
    return dec_base_list, dec_graph_list_T

class GraphDataset(Dataset):

    def __init__(self, data_dir, num=0, seed=10, tp='train'):
        self.X_dec_base = np.load(pathjoin(data_dir, 'X_dec_base_%s.npy' % tp))
        self.X_dec_graph = torch.load(pathjoin(data_dir, 'X_dec_graph_%s.pkl' % tp))
        total_len = len(self.X_dec_base)
        if num > 0:
            index_list = np.random.RandomState(seed).choice(np.arange(total_len), size=num)
            self.X_dec_base, self.X_dec_graph = self.X_dec_base[index_list], [self.X_dec_graph[i] for i in index_list]

    def __len__(self):
        return len(self.X_dec_base)

    def __getitem__(self, item):
        return (
                    item,
                    self.X_dec_base[item],
                    self.X_dec_graph[item],
        )