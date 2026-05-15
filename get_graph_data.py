import argparse
from functools import partial
import pandas as pd
from sklearn.model_selection import train_test_split
import gc
import torch
from torch_geometric.data import Data

from utils import *
from data_utils import *


def get_seq_data(df, cols, dec_len=1, skip=10):
    df = df.copy()
    X_dec_list, start_points_df = [], []
    for traj_id in sorted(df.traj_id.unique()):
        df_sub = df[df.traj_id == traj_id]
        sample_cnt = len(df_sub) - dec_len + 1
        if sample_cnt <= 0:
            raise Exception('sample_cnt must be greater than 0')
        start_points = list(range(0, sample_cnt, skip))
        dec_points = [list(range(start_point, start_point + dec_len)) for start_point in start_points]

        X = df_sub[cols].values
        n = len(start_points)
        X_dec = np.take(X, dec_points, axis=0)
        X_dec_list.append(X_dec)
        start_points_df.extend(list(zip([traj_id] * n, start_points, [dec_len] * n)))
    X_dec_seq = np.concatenate(X_dec_list)
    start_points_df = pd.DataFrame(start_points_df, columns=['traj_id', 'start_point', 'dec_len'])
    return start_points_df, X_dec_seq

def gen_df_ext(x, vcols, vcols_ext, cut_win=30):
    def calc_vdist_y(x):
        vloc_y = x.vloc_y_
        vloc_y_min, vloc_y_max = x.vloc_y_min, x.vloc_y_max
        loc_y_min, loc_y_max = x.loc_y_min, x.loc_y_max
        if vloc_y < vloc_y_min:
            vdist_0_y = vloc_y_min - vloc_y
            vdist_1_y = vloc_y - loc_y_min
        elif vloc_y > vloc_y_max:
            vdist_0_y = vloc_y - vloc_y_max
            vdist_1_y = loc_y_max - vloc_y
        else:
            vdist_0_y = max(vloc_y_min - vloc_y, vloc_y - vloc_y_max)
            vdist_1_y = min(vloc_y - loc_y_min, loc_y_max - vloc_y)
        return pd.Series([vdist_0_y, vdist_1_y], index=['vdist_0_y_', 'vdist_1_y_'])

    traj_id = x.traj_id.iloc[0]
    df = x.copy().reset_index(drop=True)
    frame_list = df.frame_id.tolist()
    df['all_v_list'] = df.all_v_list.apply(lambda x: x.split('#'))
    df = df.explode('all_v_list')
    vcols_ = [col + '_' for col in vcols]
    vcols_ext_ = [col + '_' for col in vcols_ext]
    df = pd.concat([df.drop(['all_v_list'], axis=1),
                    df.all_v_list.apply(lambda x: pd.Series(map(float, x.split(',')), index=vcols_))], axis=1)
    df['vsign_v_'], df['vsign_lv_'], df['vsign_llv_'] = (df.vid_ == df.vid).astype(float), (df.vid_ == df.lvid).astype(float), (df.vid_ == df.llvid).astype(float)
    # adjust vsp_y towards the center line
    df['vsp_y'] = df.apply(lambda x: x.vsp_y if x.vloc_y <= x.vloc_y_mid else -x.vsp_y, axis=1)
    df['vsp_y_'] = df.apply(lambda x: x.vsp_y_ if x.vloc_y_ <= x.vloc_y_mid else -x.vsp_y_, axis=1)
    df['vdist_0_x_'] = df.apply(lambda x: x.vloc_x_ - x.vlen_ - x.vloc_x, axis=1)
    df['vdist_1_x_'] = df.apply(lambda x: x.lvloc_x - x.vloc_x_, axis=1)
    df = pd.concat([df, df.apply(lambda x: calc_vdist_y(x), axis=1)], axis=1)
    df['vrelsp_x_'] = df.vsp_x - df.vsp_x_
    df['vrelsp_y_'] = df.vsp_y - df.vsp_y_

    df_label = []
    for i, frame_id in enumerate(frame_list):
        frame_id_cut_fut = min(frame_id + cut_win, max(frame_list))
        df_t_cur = df[df.frame_id == frame_id]
        for j, row in df_t_cur.iterrows():
            df_vt_future = df[(df.frame_id.between(frame_id, frame_id_cut_fut, inclusive='right')) & (df.vid_ == row.vid_)].copy()
            if len(df_vt_future) == 0:
                is_cutin_vt, is_cutout_vt = 0, 0
            else:
                is_cutin_vt = int((row.vsign_lv_ + row.vsign_llv_ == 0) & (df_vt_future.vsign_lv_.max() == 1))
                is_cutout_vt = int((row.vsign_lv_ == 1) & (df_vt_future.vsign_lv_.min() == 0))
            df_label.append([traj_id, frame_id, row.vid_, is_cutin_vt, is_cutout_vt])
    df_label = pd.DataFrame(df_label, columns=['traj_id', 'frame_id', 'vid_', 'vis_cutin_', 'vis_cutout_']).reset_index(drop=True)
    df = df.merge(df_label[['traj_id', 'frame_id', 'vid_', 'vis_cutin_', 'vis_cutout_']], on=['traj_id', 'frame_id', 'vid_'], how='left').fillna({'vis_cutin_': 0, 'vis_cutout_': 0})
    df['v_list'] = df.apply(lambda x: ','.join(map(str, x[vcols_ext_].round(5).tolist())), axis=1)
    df = df.groupby(['traj_id', 'frame_id']).apply(lambda x: '#'.join(x.v_list.tolist()), include_groups=False).rename('all_v_list').reset_index()
    return df

def gen_node_edge(x, graph='total'):
    all_v_list = x.split('#')
    edge_index, edge_feat = [], []
    v_e_index = []
    node_cnt = len(all_v_list) if graph == 'total' else 1
    for i in range(node_cnt):
        for j in range(len(all_v_list)):
            vi, vj = list(map(float, all_v_list[i].split(','))), list(map(float, all_v_list[j].split(',')))
            if i != j:
                edge_index.append([i, j])
                vgap_x = vj[9] - vi[9]
                vgap_y = vj[5] - vi[5]
                vrelsp_x = vi[8] - vj[8]
                vrelsp_y = vi[4] - vj[4]
                edge_feat.append([vgap_y, vrelsp_y, vgap_x, vrelsp_x])
            v_e_index.append(1 if i == 0 else 0)
    all_v_arr = np.array([v_list.split(',') for v_list in all_v_list]).astype(float)
    v_index = np.where(all_v_arr[:, 12] == 1)[0].tolist()
    all_lv_index = np.where(all_v_arr[:, 12] == 0)[0].tolist()
    all_sv_index = np.where(all_v_arr[:, 12] + all_v_arr[:, 13] + all_v_arr[:, 14] == 0)[0].tolist()
    v_e_index = np.where(np.array(v_e_index) == 1)[0].tolist()
    node_feat = all_v_arr.tolist()
    return pd.Series([node_feat, edge_index, edge_feat, v_index, all_lv_index, all_sv_index, v_e_index],
                     index=['node_feat', 'edge_index', 'edge_feat', 'v_index', 'all_lv_index', 'all_sv_index', 'v_e_index'])

def gen_node_edge_feats(df, node_feat_cols, edge_feat_cols):
    node_feats, edge_feats = [], []
    for i, row in df.iterrows():
        node_feats.extend(eval(row.node_feat))
        edge_feats.extend(eval(row.edge_feat))
    node_feat_df = pd.DataFrame(node_feats, columns=node_feat_cols)
    edge_feat_df = pd.DataFrame(edge_feats, columns=edge_feat_cols)
    return node_feat_df, edge_feat_df

def gen_graph_dict(df):
    graph_dict = {}
    for traj_id in df.traj_id.unique():
        df_sub = df[df.traj_id == traj_id]
        graph_list = []
        for i, row in df_sub.iterrows():
            node_feat, edge_index, edge_feat = torch.tensor(eval(row.node_feat), dtype=torch.float), torch.tensor(eval(row.edge_index), dtype=torch.long), torch.tensor(eval(row.edge_feat), dtype=torch.float)
            v_index, all_lv_index, all_sv_index = torch.tensor(eval(row.v_index), dtype=torch.long), torch.tensor(eval(row.all_lv_index), dtype=torch.long), torch.tensor(eval(row.all_sv_index), dtype=torch.long)
            v_e_index = torch.tensor(eval(row.v_e_index), dtype=torch.long)
            graph_i = Data(x=node_feat, edge_index=edge_index.T, edge_attr=edge_feat, v_index=v_index, all_lv_index=all_lv_index, all_sv_index=all_sv_index, v_e_index=v_e_index)
            graph_list.append(graph_i)
        graph_dict[traj_id] = graph_list
    return graph_dict

def get_data(dataset, data_dir, dec_len, cut_win, graph='total'):
    pathmake(data_dir)
    df = pd.read_csv(pathjoin(ORIGINAL_DATA_DIR, 'cf_pairs_df_%s.csv' % dataset)).sort_values(['traj_id', 'frame_id']).reset_index(drop=True)
    printf('Total traj cnt: %s' % len(df.traj_id.unique()))

    vcols = ['vid', 'vlen', 'vwid', 'vcid', 'vsp_y', 'vloc_y', 'vsp_x', 'vloc_x']
    vcols_ext = ['vid', 'vlen', 'vwid', 'vcid', 'vsp_y', 'vloc_y', 'vdist_0_y', 'vdist_1_y', 'vsp_x', 'vloc_x', 'vdist_0_x', 'vdist_1_x', 'vsign_v', 'vsign_lv', 'vsign_llv', 'vis_cutin', 'vis_cutout']

    df_ext = parallel_groupby_apply(df, 'traj_id', partial(gen_df_ext, vcols=vcols, vcols_ext=vcols_ext, cut_win=cut_win), num_cpu=10)
    df = df.drop(['all_v_list'], axis=1).merge(df_ext, on=['traj_id', 'frame_id']).sort_values(['traj_id', 'frame_id']).reset_index(drop=True)
    df = pd.concat([df, df.all_v_list.apply(lambda x: gen_node_edge(x, graph=graph))], axis=1)
    df.to_csv(pathjoin(data_dir, 'cf_pairs_df.csv'), index=False)
    printf('save cf_pairs_df')

    df = pd.read_csv(pathjoin(data_dir, 'cf_pairs_df.csv'))

    traj_list = sorted(df.traj_id.unique())
    traj_list_train, traj_list_test = train_test_split(traj_list, train_size=TRAIN_RATIO, random_state=SEED)
    traj_list_train, traj_list_val = train_test_split(traj_list_train, train_size=TRAIN_RATIO, random_state=SEED)
    df_train, df_val, df_test = df[df.traj_id.isin(traj_list_train)], df[df.traj_id.isin(traj_list_val)], df[df.traj_id.isin(traj_list_test)]

    node_feat_cols = vcols_ext
    edge_feat_cols = ['vgap_y', 'vrelsp_y', 'vgap_x', 'vrelsp_x']
    node_feat_df_train, edge_feat_df_train = gen_node_edge_feats(df_train, node_feat_cols, edge_feat_cols)
    feature_configs_dict = {'node_feat_cols': node_feat_cols, 'edge_feat_cols': edge_feat_cols}
    feature_configs_dict = normalize_df(node_feat_df_train.copy(), feature_configs_dict, node_feat_cols)
    feature_configs_dict = normalize_df(edge_feat_df_train.copy(), feature_configs_dict, edge_feat_cols)
    with open(pathjoin(data_dir, 'feature_configs.pkl'), 'wb') as f:
        pickle.dump(feature_configs_dict, f)
    printf('save feature_configs')

    base_cols = ['traj_id', 'frame_id', 'vlane_id', 'vloc_x']
    dec_len, skip = list(map(int, dec_len.split('-')))
    for tp in ['train', 'val', 'test']:
        df_tp = eval('df_' + tp)
        start_points_df, X_dec_base_seq = get_seq_data(df_tp, base_cols, dec_len=dec_len, skip=skip)
        graph_dict = gen_graph_dict(df_tp)
        X_dec_graph_seq = []
        for traj_id, graph_list in graph_dict.items():
            start_points_df_sub = start_points_df[start_points_df.traj_id == traj_id]
            for _, row in start_points_df_sub.iterrows():
                X_dec_graph_seq.append([graph_list[i] for i in range(row.start_point, row.start_point + row.dec_len)])
        start_points_df.to_csv(pathjoin(data_dir, 'start_points_%s.csv' % tp), index=False)
        np.save(pathjoin(data_dir, 'X_dec_base_%s' % tp), X_dec_base_seq)
        torch.save(X_dec_graph_seq, pathjoin(data_dir, 'X_dec_graph_%s.pkl' % tp))
        printf('%s dec shape: %s' % (tp, X_dec_base_seq.shape))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='ngsim_i80')
    parser.add_argument('--data_dir', type=str, default='gat_idm')
    parser.add_argument('--dec_len', type=str, default='100-2')
    parser.add_argument('--cut_win', type=int, default=10)
    parser.add_argument('--graph', type=str, default='total')
    args = parser.parse_args()
    printf(args)

    ABS_PATH = os.path.dirname(os.path.abspath(__file__))
    ORIGINAL_DATA_DIR = pathjoin(ABS_PATH, '../data/')
    SEED = 10
    TRAIN_RATIO = 0.9

    np.random.seed(SEED)

    get_data(args.dataset, pathjoin(ABS_PATH, args.data_dir, 'data', args.dataset, args.dec_len, str(args.cut_win)),
             dec_len=args.dec_len, cut_win=args.cut_win, graph=args.graph)