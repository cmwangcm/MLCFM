import torch
import torch.nn as nn
from torch_geometric.nn import GATConv, DenseGATConv
from torch_geometric.data import Data
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops
from torch_scatter import scatter_softmax, scatter_sum, scatter_mul
import numpy as np
import time, gc

from model_utils import *

def transform(x, min_, max_):
    return (max_ - min_) * torch.sigmoid(x) + min_

def inv_transform(x, min_, max_):
    y = (x - min_) / (max_ - min_)
    return torch.log(torch.clamp(y / (1 - y + 1e-5), min=1e-5))

def IDM(params, vsp_x, lv_vgap_x, lv_vrelsp_x):
    v0, T0, s0, amax, b = params
    vss_x = s0 + F.relu(vsp_x * T0 + vsp_x * lv_vrelsp_x / 2 / torch.sqrt(amax * b))
    vacc_x = amax * (1 - torch.pow(vsp_x / v0, 4) - torch.pow(vss_x / lv_vgap_x, 2))
    return vacc_x

class DnnNetwork(nn.Module):
    def __init__(self, feature_size, hidden_size, out_size, num_layers):
        super(DnnNetwork, self).__init__()
        if num_layers == 1:
            self.dnn_network = nn.Linear(feature_size, out_size)
        else:
            layers = []
            for i in range(num_layers):
                if i == 0:
                    layers.append(nn.Linear(feature_size, hidden_size))
                    layers.append(nn.Tanh())
                if i == num_layers - 1:
                    layers.append(nn.Linear(hidden_size, out_size))
                    break
                layers.append(ResidualBlock(hidden_size))
                layers.append(nn.Tanh())
            self.dnn_network = nn.Sequential(*layers)

    def forward(self, X):
        return self.dnn_network(X)

class GraphModel(nn.Module):

    def __init__(self, params_arr, feature_configs_dict, node_feat_cols, edge_feat_cols,
                 hidden_size=32, num_layers=5, Ts=0.1, device='cpu'):
        super(GraphModel, self).__init__()

        self.feature_configs_dict = feature_configs_dict
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.Ts = Ts
        self.device = device

        self.node_norm_layer = NormalizationLayer(feature_configs_dict, node_feat_cols, device, nm_method='meanstd')
        self.edge_norm_layer = NormalizationLayer(feature_configs_dict, edge_feat_cols, device, nm_method='meanstd')

        heads = 1
        feature_size = 9
        self.gat_network = GATConv(in_channels=feature_size, out_channels=hidden_size, heads=heads, edge_dim=2, add_self_loops=True)
        self.is_aware_network = DnnNetwork(hidden_size + feature_size, hidden_size, 1, num_layers)
        self.is_cutin_network = DnnNetwork(hidden_size + feature_size, hidden_size, 1, num_layers)
        self.is_cutout_network = DnnNetwork(hidden_size + feature_size, hidden_size, 1, num_layers)

        self.set_params_arr(params_arr)

        self.traj_id, self.frame_id, self.vlane_id = None, None, None
        self.vsp_x, self.vloc_x, self.vgap_x, self.vacc_x = None, None, None, None
        self.vgap_x_w, self.vrelsp_x_w = None, None

    def set_params_arr(self, params_arr):
        params_arr = torch.stack([
            inv_transform(torch.tensor(params_arr[:, 0]), 5, 40),
            inv_transform(torch.tensor(params_arr[:, 1]), 0.1, 5),
            inv_transform(torch.tensor(params_arr[:, 2]), 0.1, 10),
            inv_transform(torch.tensor(params_arr[:, 3]), 0.1, 5),
            inv_transform(torch.tensor(params_arr[:, 4]), 0.1, 5),
            inv_transform(torch.tensor(params_arr[:, 5]), 0., 2.),
        ], dim=-1).float()
        self.params_embed_layer = nn.Embedding.from_pretrained(params_arr[..., :5], freeze=False)
        self.sens_embed_layer = nn.Embedding.from_pretrained(params_arr[..., -1:], freeze=False)

    def update_params_arr(self, new_params_arr):
        self.set_params_arr(new_params_arr)

    def _rss_mib(self):
        import os, psutil
        p = psutil.Process(os.getpid())
        return p.memory_info().rss / (1024 ** 2)

    def forward(self, X_dec_base, X_dec_graph, mode='predict', use_profile=False):
        self.traj_id, self.frame_id, self.vlane_id = X_dec_base[0, :, 0].long(), X_dec_base[..., 1:2], X_dec_base[..., 2:3]
        dec_len, batch_size, _ = X_dec_base.shape

        X_dec_graph_t = X_dec_graph[0].to(self.device)
        v_state_t = X_dec_graph_t.x[X_dec_graph_t.v_index]
        vlen_t, vsp_x_t, vloc_x_t = v_state_t[:, 1:2], v_state_t[:, 8:9], v_state_t[:, 9:10]
        all_vgap_x_t = X_dec_graph_t.x[:, 9:10] - X_dec_graph_t.x[:, 1:2] - vloc_x_t[X_dec_graph_t.batch]
        all_vrelsp_x_t = vsp_x_t[X_dec_graph_t.batch] - X_dec_graph_t.x[:, 8:9]

        self.sensitivity = torch.ones_like(self.traj_id).unsqueeze(-1)
        params = self.params_embed_layer(self.traj_id.long())
        self.v0, self.T0, self.s0 = transform(params[..., 0:1], 5, 40), transform(params[..., 1:2], 0.1, 5), transform(params[..., 2:3], 0.1, 10)
        self.amax, self.b = transform(params[..., 3:4], 0.1, 5), transform(params[..., 4:5], 0.1, 5)
        params = [self.v0, self.T0, self.s0, self.amax, self.b]

        step_profile = []

        zeros_like = lambda *shape: torch.zeros(*shape, dtype=X_dec_base.dtype)
        self.vsp_x, self.vloc_x, self.vgap_x = zeros_like(dec_len, batch_size, 1), zeros_like(dec_len, batch_size, 1), zeros_like(dec_len, batch_size, 1)
        self.vacc_x, self.vgap_x_w, self.vrelsp_x_w = zeros_like(dec_len, batch_size, 1), zeros_like(dec_len, batch_size, 1), zeros_like(dec_len, batch_size, 1)
        self.collision_mask = zeros_like(dec_len, batch_size, 1)
        self.X_dec_weights = []
        self.X_dec_is_aware, self.X_dec_is_cutin, self.X_dec_is_cutout = [], [], []
        self.seq_mask = torch.ones((dec_len, batch_size, 1))
        self.is_cutin_mask, self.is_cutout_mask = [], []
        collision_mask_t = torch.zeros((batch_size, 1), dtype=torch.float32)
        for t in range(dec_len):
            if use_profile:
                gc.collect()
                rss0 = self._rss_mib()
                t0 = time.perf_counter()

            all_lv_index_t, lv_index_t, llv_index_t, all_sv_index_t = X_dec_graph_t.all_lv_index, X_dec_graph_t.v_index+1, X_dec_graph_t.v_index+2, X_dec_graph_t.all_sv_index
            batch_index = X_dec_graph_t.batch
            X_dec_graph_t_norm = self.normalize(X_dec_graph_t)
            X_dec_node_feats_t = torch.concat([X_dec_graph_t_norm.x[:, [4, 6, 7, 8, 10, 11]], X_dec_graph_t.x[:, [12, 13, 14]]], dim=-1)
            X_dec_graph_outputs_t, (_, graph_att_weights) = self.gat_network(X_dec_node_feats_t, X_dec_graph_t_norm.edge_index, X_dec_graph_t_norm.edge_attr[..., [0, 2]], return_attention_weights=True)
            X_dec_graph_outputs_t = torch.concat([X_dec_graph_outputs_t, X_dec_node_feats_t], dim=-1)

            X_dec_is_aware_t = torch.sigmoid(self.sensitivity[batch_index] * self.is_aware_network(X_dec_graph_outputs_t))
            X_dec_is_cutin_t = torch.sigmoid(self.is_cutin_network(X_dec_graph_outputs_t))
            X_dec_is_cutout_t = torch.sigmoid(self.is_cutout_network(X_dec_graph_outputs_t))
            if len(all_sv_index_t) > 0:
                X_dec_is_cutin_t = self.index_fill(X_dec_is_cutin_t, lv_index_t, scatter_mul(1 - X_dec_is_cutin_t[all_sv_index_t], batch_index[all_sv_index_t], dim=0, dim_size=batch_size))
            else:
                X_dec_is_cutin_t = self.index_fill(X_dec_is_cutin_t, lv_index_t, 1.)
            X_dec_is_cutin_t = self.index_fill(X_dec_is_cutin_t, llv_index_t, X_dec_is_cutin_t[lv_index_t])
            X_dec_is_cutout_t = self.index_fill(X_dec_is_cutout_t, all_sv_index_t, 0.)
            X_dec_is_cutout_t = self.index_fill(X_dec_is_cutout_t, llv_index_t, 1 - X_dec_is_cutout_t[lv_index_t])
            X_dec_weights_t = X_dec_is_cutin_t * (1 - X_dec_is_cutout_t) * X_dec_is_aware_t

            X_dec_weights_t = self.index_fill(X_dec_weights_t, X_dec_graph_t.v_index, 0.)
            X_dec_weights_t = X_dec_weights_t / scatter_sum(X_dec_weights_t, batch_index, dim=0)[batch_index]

            lv_vgap_x_t_w = scatter_sum(all_vgap_x_t * X_dec_weights_t, batch_index, dim=0)
            lv_vrelsp_x_t_w = scatter_sum(all_vrelsp_x_t * X_dec_weights_t, batch_index, dim=0)
            # avoid negative gap
            lv_vgap_x_t_w = torch.where(collision_mask_t == torch.ones_like(collision_mask_t), torch.ones_like(lv_vgap_x_t_w), lv_vgap_x_t_w)

            vacc_x_t = IDM(params, vsp_x_t, lv_vgap_x_t_w, lv_vrelsp_x_t_w)
            self.vsp_x[t], self.vloc_x[t], self.vgap_x[t], self.vacc_x[t] = vsp_x_t, vloc_x_t, all_vgap_x_t[X_dec_graph_t.v_index+1], vacc_x_t
            self.vgap_x_w[t], self.vrelsp_x_w[t] = lv_vgap_x_t_w, lv_vrelsp_x_t_w
            self.collision_mask[t], self.seq_mask[t] = collision_mask_t, 1 - collision_mask_t
            self.X_dec_weights.append(X_dec_weights_t)
            if mode == 'predict':
                self.X_dec_is_aware.append(X_dec_is_aware_t)
                self.X_dec_is_cutin.append(X_dec_is_cutin_t)
                self.X_dec_is_cutout.append(X_dec_is_cutout_t)
            else:
                self.X_dec_is_aware.append(X_dec_is_aware_t)
                self.X_dec_is_cutin.append(X_dec_is_cutin_t[all_sv_index_t])
                self.X_dec_is_cutout.append(X_dec_is_cutout_t[lv_index_t])
            self.is_cutin_mask.append(1 - collision_mask_t[batch_index[all_sv_index_t]])
            self.is_cutout_mask.append(1 - collision_mask_t[batch_index[lv_index_t]])

            if use_profile:
                t1 = time.perf_counter()
                gc.collect()
                rss1 = self._rss_mib()
                num_nodes = int(X_dec_graph_t.x.size(0))
                num_edges = int(X_dec_graph_t.edge_index.size(1))
                n_sv = int(len(all_sv_index_t)) if all_sv_index_t is not None else 0
                step_profile.append({
                    "t": int(t),
                    "time_ms": float((t1 - t0) * 1000.0),
                    "rss_MiB": None if rss1 is None else float(rss1),
                    "rss_delta_MiB": None if (rss0 is None or rss1 is None) else float(rss1 - rss0),
                    "num_nodes": num_nodes,
                    "num_edges": num_edges,
                    "n_side_veh": n_sv,
                })

            if t >= dec_len - 1:
                break
            X_dec_graph_t_ = X_dec_graph[t+1]
            lvlen_x_t_, lvloc_x_t_ = X_dec_graph_t_.x[X_dec_graph_t_.v_index+1, 1:2], X_dec_graph_t_.x[X_dec_graph_t_.v_index+1, 9:10]
            vsp_x_t, vloc_x_t, all_vgap_x_t, all_vrelsp_x_t, all_vdist_0_x_t, all_vdist_1_x_t, collision_mask_t = self.step(X_dec_graph_t_.batch, vsp_x_t, vloc_x_t, vacc_x_t,
                                                X_dec_graph_t_.x[:, 1:2], X_dec_graph_t_.x[:, 8:9], X_dec_graph_t_.x[:, 9:10], lvloc_x_t_, lvlen_x_t_, collision_mask_t)
            X_dec_graph_t = self.update(X_dec_graph_t_, vsp_x_t, vloc_x_t, all_vdist_0_x_t, all_vdist_1_x_t)
        lv_weights = torch.concat([self.X_dec_weights[t][X_dec_graph[t].v_index+1] for t in range(dec_len)], dim=-1)
        penalty_1 = torch.mean(torch.square(torch.diff(lv_weights, dim=-1) * 10))
        lv_is_aware = torch.concat([self.X_dec_is_aware[t][X_dec_graph[t].v_index+1] for t in range(dec_len)], dim=-1)
        penalty_2 = torch.mean(torch.square(torch.diff(lv_is_aware, dim=-1) * 10))
        X_dec_is_cutin, X_dec_is_cutout = torch.concat(self.X_dec_is_cutin, dim=0), torch.concat(self.X_dec_is_cutout, dim=0)
        is_cutin_mask, is_cutout_mask = torch.concat(self.is_cutin_mask, dim=0), torch.concat(self.is_cutout_mask, dim=0)
        if use_profile:
            return step_profile
        return self.vloc_x, X_dec_is_cutin, X_dec_is_cutout, is_cutin_mask, is_cutout_mask, self.seq_mask, penalty_1, penalty_2

    def normalize(self, X_dec_graph_t):
        x_norm = self.node_norm_layer(X_dec_graph_t.x)
        edge_attr_norm = self.edge_norm_layer(X_dec_graph_t.edge_attr)
        return Data(x=x_norm, edge_index=X_dec_graph_t.edge_index, edge_attr=edge_attr_norm).to(self.device)

    @staticmethod
    def index_fill(X, index, values):
        mask = torch.zeros_like(X, dtype=torch.bool)
        mask[index] = True
        X_update = torch.zeros_like(X)
        X_update[index] = values
        return torch.where(mask, X_update, X)

    def step(self, batch_index_t_, vsp_x_t, vloc_x_t, vacc_x_t, all_vlen_t_, all_vsp_x_t_, all_vloc_x_t_, lvloc_x_t_, lvlen_x_t_, collision_mask_t):
        vsp_x_t_ = F.relu(vsp_x_t + vacc_x_t * self.Ts)
        vloc_x_t_ = vloc_x_t + self.Ts * (vsp_x_t_ + vsp_x_t) / 2
        all_vrelsp_x_t_ = vsp_x_t_[batch_index_t_] - all_vsp_x_t_
        all_vgap_x_t_ = all_vloc_x_t_ - vloc_x_t_[batch_index_t_] - all_vlen_t_
        all_vdist_0_x_t_ = all_vgap_x_t_
        all_vdist_1_x_t_ = lvloc_x_t_[batch_index_t_] - all_vloc_x_t_
        collision_mask_t_ = (collision_mask_t.bool() | (lvloc_x_t_ - lvlen_x_t_ - vloc_x_t_ <= 0)).float()
        return vsp_x_t_, vloc_x_t_, all_vgap_x_t_, all_vrelsp_x_t_, all_vdist_0_x_t_, all_vdist_1_x_t_, collision_mask_t_

    def update(self, X_dec_graph_t, vsp_x_t, vloc_x_t, all_vdist_0_x_t, all_vdist_1_x_t):
        # update node
        X_dec_graph_t.x[X_dec_graph_t.v_index, 8:10] = torch.concat([vsp_x_t, vloc_x_t], dim=-1)
        X_dec_graph_t.x[:, 10:12] = torch.concat([all_vdist_0_x_t, all_vdist_1_x_t], dim=-1)
        # update edge
        edge_index, edge_attr = X_dec_graph_t.edge_index, X_dec_graph_t.edge_attr
        src, dst = edge_index[0], edge_index[1]
        X_dec_graph_t.edge_attr[:, -2] = X_dec_graph_t.x[dst, 9] - X_dec_graph_t.x[src, 9]
        X_dec_graph_t.edge_attr[:, -1] = X_dec_graph_t.x[dst, 8] - X_dec_graph_t.x[src, 8]
        return X_dec_graph_t