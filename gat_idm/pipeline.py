import argparse
import sys
import os
import pickle
import numpy as np
import pandas as pd
from time import time
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, RandomSampler
from multiprocessing import Pool
from functools import partial

from model import *
from model_utils import *
from utils import *
from data_utils import DATASET_DICT
from dataloader import *

os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"


def train_epoch(model, data_loader, optimizer, loss_func, device):
    torch.autograd.set_detect_anomaly(True)
    model.train()

    epoch_loss, total_num = 0, 0
    for i, (X_dec_base, X_dec_graph) in enumerate(data_loader):
        optimizer.zero_grad()

        X_dec_base = X_dec_base.float().permute(1, 0, 2).to(device)
        y_dec = X_dec_base[..., -1:]
        is_cutin = torch.concat([X_dec_graph[t].x[X_dec_graph[t].all_sv_index, -2:-1] for t in range(len(X_dec_graph))], dim=0)
        is_cutout = torch.concat([X_dec_graph[t].x[X_dec_graph[t].v_index + 1, -1:] for t in range(len(X_dec_graph))], dim=0)

        y_pred, is_cutin_pred, is_cutout_pred, is_cutin_mask, is_cutout_mask, seq_mask, penalty_1, penalty_2 = model(X_dec_base, X_dec_graph, mode='train')
        loss = loss_func(y_pred, y_dec, is_cutin_pred, is_cutin, is_cutin_mask, is_cutout_pred, is_cutout, is_cutout_mask, seq_mask, penalty_1, penalty_2)
        cnt = y_pred.size(0)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item() * cnt
        total_num += cnt

    return epoch_loss / total_num

def val_epoch(model, data_loader, loss_func, device):
    model.eval()
    with torch.no_grad():
        epoch_loss, total_num = 0, 0
        for i, (X_dec_base, X_dec_graph) in enumerate(data_loader):
            X_dec_base = X_dec_base.float().permute(1, 0, 2).to(device)
            y_dec = X_dec_base[..., -1:]
            is_cutin = torch.concat([X_dec_graph[t].x[X_dec_graph[t].all_sv_index, -2:-1] for t in range(len(X_dec_graph))], dim=0)
            is_cutout = torch.concat([X_dec_graph[t].x[X_dec_graph[t].v_index + 1, -1:] for t in range(len(X_dec_graph))], dim=0)

            y_pred, is_cutin_pred, is_cutout_pred, is_cutin_mask, is_cutout_mask, seq_mask, penalty_1, penalty_2 = model(X_dec_base, X_dec_graph, mode='val')
            loss = loss_func(y_pred, y_dec, is_cutin_pred, is_cutin, is_cutin_mask, is_cutout_pred, is_cutout, is_cutout_mask, seq_mask, penalty_1, penalty_2, verbose=True)
            cnt = y_pred.size(0)
            epoch_loss += loss.item() * cnt
            total_num += cnt

    return epoch_loss / total_num

def loss(y_pred, y_true, is_cutin_pred, is_cutin, is_cutin_mask, is_cutout_pred, is_cutout, is_cutout_mask, seq_mask, penalty_1, penalty_2, verbose=False):
    loss_y = nn.MSELoss(reduction='sum')(y_pred * seq_mask, y_true * seq_mask) / torch.sum(seq_mask)
    # loss_is_cutin = BinaryFocalLoss(reduction='mean')(is_cutin_pred, is_cutin, is_cutin_mask)
    loss_is_cutin = BinaryCrossEntropy(reduction='mean')(is_cutin_pred, is_cutin, is_cutin_mask)
    loss_is_cutout = BinaryCrossEntropy(reduction='mean')(is_cutout_pred, is_cutout, is_cutout_mask)
    penalty_c = torch.mean(1 - seq_mask)
    if verbose:
        print('loss_y: %.3f, loss_is_cutin: %.3f, loss_is_cutout: %.3f, penalty_c: %s, penalty_1: %.3f, penalty_2: %.3f' % (loss_y, loss_is_cutin, loss_is_cutout, penalty_c, penalty_1, penalty_2))
    w_y, w_cutin, w_cutout, w_c, w_1, w_2 = LOSS_WEIGHTS
    return loss_y * w_y + loss_is_cutin * w_cutin + loss_is_cutout * w_cutout + penalty_c * w_c + penalty_1 * w_1 + penalty_2 * w_2

def train_val_pipeline(model):
    train_set = GraphDataset(DATA_DIR, tp='train', seed=SEED, num=NUM)
    val_set = GraphDataset(DATA_DIR, tp='val', seed=SEED, num=NUM)
    train_sampler = RandomSampler(train_set)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE if BATCH_SIZE > 0 else len(train_set),
                              sampler=train_sampler, num_workers=0, drop_last=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=len(val_set),
                            sampler=None, num_workers=0, drop_last=True, collate_fn=collate_fn)

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    min_val_loss = float('inf')
    loss_list, not_descending_cnt = [], 0
    for epoch in range(EPOCH_NUM):
        start_time = time()
        train_loss = train_epoch(model, train_loader, optimizer, loss, device)
        val_loss = val_epoch(model, val_loader, loss, device)
        train_loss, val_loss = round(train_loss, 3), round(val_loss, 3)
        end_time = time()
        epoch_mins, epoch_secs = epoch_time(start_time, end_time)
        print('Epoch: %s | Time: %sm %ss' % (str(epoch + 1).zfill(2), epoch_mins, epoch_secs))
        print('\tTrain Loss: %.3f | Val Loss: %.3f' % (train_loss, val_loss))
        loss_list.append(val_loss)

        if val_loss >= min_val_loss:
            not_descending_cnt += 1
            if not_descending_cnt >= STOP_NUM and epoch != EPOCH_NUM - 1:
                print('\nEarly Stopped ...')
                break
        else:
            not_descending_cnt = 0
            min_val_loss = val_loss
            torch.save(model.state_dict(), pathjoin(RESULT_DIR, '%s_%s.pt' % (MODEL, SEED)))
            print()
            print('model saved with validation loss', val_loss)
            print()



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='gat_idm')
    parser.add_argument('--dataset', type=str, default='ngsim_i80')
    parser.add_argument('--dec_len', type=str, default='100-2')
    parser.add_argument('--cut_win', type=int, default=20)
    parser.add_argument('--loss_weights', type=str, default='1,1,1,1000,0.1,0.1')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--num', type=int, default=30000)
    parser.add_argument('--stop_num', type=int, default=3)
    parser.add_argument('--seed', type=int, default=10)
    args = parser.parse_args()
    print(args)

    MODEL = args.model
    ABS_PATH = os.path.dirname(os.path.abspath(__file__))
    ORIGINAL_DATA_DIR = pathjoin(ABS_PATH, '../../data/')

    DATASET = args.dataset
    DEC_LEN = args.dec_len
    CUT_WIN = args.cut_win
    DATA_DIR = pathjoin(ABS_PATH, 'data', DATASET, DEC_LEN, str(CUT_WIN))
    RESULT_DIR = pathjoin(ABS_PATH, 'result', DATASET, DEC_LEN, str(CUT_WIN))
    BATCH_SIZE = args.batch_size
    EPOCH_NUM = 10000
    LEARNING_RATE = args.learning_rate
    SEED = args.seed
    NUM = args.num
    STOP_NUM = args.stop_num
    LOSS_WEIGHTS = list(map(float, args.loss_weights.split(',')))

    pathmake(RESULT_DIR)
    set_seed(SEED)

    device = torch.device('cpu')
    Ts = DATASET_DICT[DATASET]

    traj_params_df_init = pd.read_csv(pathjoin(ABS_PATH, '../physics/idm/result/%s/traj_params_df_%s.csv' % (DATASET, SEED)))
    traj_params_arr_init = np.array(traj_params_df_init.params.str.split(',').values.tolist()).astype(float)
    traj_params_arr_init = np.concatenate([traj_params_arr_init, np.ones_like(traj_params_arr_init[:, :1])], axis=1)

    feature_configs_dict = pickle.load(open(pathjoin(DATA_DIR, 'feature_configs.pkl'), 'rb'))
    node_feat_cols, edge_feat_cols = feature_configs_dict['node_feat_cols'], feature_configs_dict['edge_feat_cols']
    del feature_configs_dict['node_feat_cols'], feature_configs_dict['edge_feat_cols']

    model = GraphModel(traj_params_arr_init, feature_configs_dict, node_feat_cols, edge_feat_cols,
                       hidden_size=16, num_layers=3, Ts=DATASET_DICT[DATASET], device=device).to(device)

    printf('Train Start')
    train_val_pipeline(model)
    printf('Train Finish')