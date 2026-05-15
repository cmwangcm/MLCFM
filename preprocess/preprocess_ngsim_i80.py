from functools import partial
import gc
from utils import *
from data_utils import *

def load_data(df_name):
    df = []
    with open(df_name) as f:
        for row in f.readlines():
            data = [float(e) for e in row.split(' ') if e not in ('', '\n')]
            df.append(data)
    df = pd.DataFrame(df, columns=['Vehicle_ID', 'Frame_ID', 'Total_Frames', 'Global_Time', 'Local_X',
                                   'Local_Y', 'Global_X', 'Global_Y', 'v_Length', 'v_Width', 'v_Class',
                                   'v_Vel', 'v_Acc', 'Lane_ID', 'Preceeding', 'Following', 'Space_Hdwy', 'Time_Hdwy'])
    return df


def get_boundaries(df):
    def get_loc_list(df):
        df = df.sort_values('frame_id')
        df['vlane_id_prev'] = df['vlane_id'].shift(1)
        df['frame_id_prev'] = df['frame_id'].shift(1)
        df['vloc_x_prev'] = df['vloc_x'].shift(1)
        df['vloc_y_prev'] = df['vloc_y'].shift(1)
        mask = (df['vlane_id'] != df['vlane_id_prev']) & ((df['frame_id'] - df['frame_id_prev']) == 1)
        df_valid = df[mask].copy()
        if len(df_valid) == 0:
            return None
        df_valid['vlane_id_pair'] = df_valid[['vlane_id', 'vlane_id_prev']].apply(
            lambda x: '%s-%s' % tuple(sorted([int(x.vlane_id), int(x.vlane_id_prev)])), axis=1)
        df_valid['vloc_x'] = (df_valid['vloc_x'] + df_valid['vloc_x_prev']) / 2
        df_valid['vloc_y'] = (df_valid['vloc_y'] + df_valid['vloc_y_prev']) / 2
        return df_valid[['vlane_id_pair', 'vloc_x', 'vloc_y']]

    import statsmodels.api as sm
    from scipy.interpolate import interp1d

    min_, max_ = lambda x: df.vloc_y.min(), lambda x: df.vloc_y.max()
    loc_df = df.groupby('vid').apply(get_loc_list, include_groups=False).reset_index(level=0).reset_index(drop=True)
    get_bound_dict = {}
    for vlane_id_pair in loc_df.vlane_id_pair.unique():
        loc_df_sub = loc_df[loc_df.vlane_id_pair == vlane_id_pair]
        lowess = sm.nonparametric.lowess(loc_df_sub.vloc_y, loc_df_sub.vloc_x, frac=0.25)
        lowess_x, lowess_y = list(zip(*lowess))[0], list(zip(*lowess))[1]
        get_bound = interp1d(lowess_x, lowess_y, bounds_error=False, fill_value='extrapolate')
        get_bound_dict[vlane_id_pair] = get_bound
    get_bound_dict_ = {}
    for vlane_id in df.vlane_id.unique():
        vlane_id = int(vlane_id)
        get_bound_l = get_bound_dict.get('%s-%s' % (vlane_id - 1, vlane_id), min_)
        get_bound_r = get_bound_dict.get('%s-%s' % (vlane_id, vlane_id + 1), max_)
        get_bound_dict_[vlane_id] = [get_bound_l, get_bound_r]
    return get_bound_dict_

def process_lanes(df):
    def bound_batch(v_arr, x_arr, func_idx):
        return np.array([get_bound_dict[v][func_idx](x) for v, x in zip(v_arr, x_arr)])

    df = df.reset_index(drop=True).copy()
    x = df['vloc_x'].to_numpy()
    y = df['vloc_y'].to_numpy()
    vlane = df['vlane_id'].astype(int).to_numpy()
    y_min_arr = np.array([get_bound_dict[v][0](xv) for v, xv in zip(vlane, x)])
    y_max_arr = np.array([get_bound_dict[v][1](xv) for v, xv in zip(vlane, x)])
    vlane_ = np.where(y < y_min_arr, vlane - 1, np.where(y > y_max_arr, vlane + 1, vlane))
    df['vlane_id_'] = vlane_
    lane_min, lane_max = min(get_bound_dict.keys()), max(get_bound_dict.keys())
    df = df[df.vlane_id_.between(lane_min + 1, lane_max - 1)].reset_index(drop=True)
    x = df['vloc_x'].to_numpy()
    vlane_ = df['vlane_id_'].astype(int).to_numpy()
    df['vloc_y_min'] = bound_batch(vlane_, x, 0)
    df['vloc_y_max'] = bound_batch(vlane_, x, 1)
    df['loc_y_min'] = bound_batch(vlane_ - 1, x, 0)
    df['loc_y_max'] = bound_batch(vlane_ + 1, x, 1)
    df['vlane_id'] = df['vlane_id_']
    return df.drop(columns=['vlane_id_'])

def gen_lv_llv(df, raw_df):
    ego_df = df[['vid', 'frame_id', 'vloc_x', 'vlane_id', 'dataset_id']].copy()
    ego_row = ego_df.iloc[0]
    raw_df = raw_df[(raw_df.dataset_id == ego_row.dataset_id) & (raw_df.vid != ego_row.vid)][['vid', 'frame_id', 'vloc_x', 'vlane_id', 'dataset_id']].copy()
    frame_to_raw = dict(tuple(raw_df.groupby('frame_id')))
    results = []
    for _, ego_row in ego_df.iterrows():
        ego_id, frame, ego_x, ego_laneId = ego_row['vid'], ego_row['frame_id'], ego_row['vloc_x'], ego_row['vlane_id']
        if frame not in frame_to_raw:
            results.append((ego_id, frame, 0, 0))
            continue
        candidates = frame_to_raw[frame]
        mask = (candidates['vlane_id'] == ego_laneId)
        candidates = candidates[mask]
        if candidates.empty:
            results.append((ego_id, frame, 0, 0))
            continue
        delta_x = candidates['vloc_x'] - ego_x
        front_mask = delta_x > 0
        if front_mask.any():
            lv_idx = delta_x[front_mask].idxmin()
            lv_row = candidates.loc[lv_idx]
            lv_id = lv_row['vid']
            lv_x = lv_row['vloc_x']
        else:
            lv_id = 0
            lv_x = None
        if lv_id != 0:
            delta_x_lv = candidates['vloc_x'] - lv_x
            front_mask_lv = delta_x_lv > 0
            if front_mask_lv.any():
                llv_idx = delta_x_lv[front_mask_lv].idxmin()
                llv_id = candidates.loc[llv_idx, 'vid']
            else:
                llv_id = 0
        else:
            llv_id = 0
        results.append((ego_id, frame, int(lv_id), int(llv_id)))
    result_df = pd.DataFrame(results, columns=['vid', 'frame_id', 'lvid', 'llvid'])
    return result_df

def filter_cutin_cutout(x):
    lvids = x.lvid.values
    lvloc_x_values = x.lvloc_x.values
    change_indices = np.where(lvids[:-1] != lvids[1:])[0] + 1
    if len(change_indices) == 0:
        return pd.Series([0, 0], index=['has_cutin', 'has_cutout'])
    cutin_flag = np.any(lvloc_x_values[change_indices] < lvloc_x_values[change_indices-1])
    cutout_flag = np.any(lvloc_x_values[change_indices] > lvloc_x_values[change_indices-1])
    return pd.Series([int(cutin_flag), int(cutout_flag)], index=['has_cutin', 'has_cutout'])

def gen_all_v_list(row, raw_df):
    df_sub = raw_df.loc[(row.dataset_id, row.frame_id)]
    mask = ((df_sub.vid != row.vid) & (df_sub.vid != row.lvid) &
            (df_sub.vlane_id.isin([row.vlane_id-1, row.vlane_id+1])) &
            (df_sub.vloc_x.between(row.loc_x_min + df_sub.vlen, row.loc_x_max)))
    df_sub = df_sub[mask].reset_index()
    cols = ['vid', 'vlen', 'vwid', 'vcid', 'vsp_y', 'vloc_y', 'vsp_x', 'vloc_x']
    df_sub_v, df_sub_lv, df_sub_llv = row[cols], row[['lv' + col[1:] for col in cols]], row[['llv' + col[1:] for col in cols]]
    v_list = ','.join(map(str, df_sub_v.values.tolist()))
    lv_list = ','.join(map(str, df_sub_lv.values.tolist()))
    llv_list = ','.join(map(str, df_sub_llv.values.tolist()))
    left_right_sv_list = '#'.join([','.join(map(str, sample)) for sample in df_sub[cols].values.tolist()])
    left_sv_cnt, right_sv_cnt = len(df_sub[df_sub.vlane_id < row.vlane_id].vid.unique()), len(df_sub[df_sub.vlane_id > row.vlane_id].vid.unique())
    all_v_list = v_list + '#' + lv_list + '#' + llv_list
    if len(df_sub) > 0:
        all_v_list += '#' + left_right_sv_list
    return row.traj_id, row.frame_id, left_sv_cnt, right_sv_cnt, all_v_list


if __name__ == '__main__':
    ABS_PATH = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = pathjoin(ABS_PATH, '../data/')
    MIN_TIME = 300
    np.random.seed(10)

    printf('Start')
    raw_v_df_1 = load_data(pathjoin(DATA_DIR, 'ngsim_i80/trajectories-0400-0415.txt')).assign(dataset_id=1)
    raw_v_df_2 = load_data(pathjoin(DATA_DIR, 'ngsim_i80/trajectories-0500-0515.txt')).assign(dataset_id=2)
    raw_v_df_2['Vehicle_ID'] = raw_v_df_2.Vehicle_ID + raw_v_df_1.Vehicle_ID.max()
    raw_v_df_2['Preceeding'] = raw_v_df_2.Preceeding + raw_v_df_1.Vehicle_ID.max()
    raw_v_df_2['Following'] = raw_v_df_2.Following + raw_v_df_1.Vehicle_ID.max()
    raw_v_df_3 = load_data(pathjoin(DATA_DIR, 'ngsim_i80/trajectories-0515-0530.txt')).assign(dataset_id=3)
    raw_v_df_3['Vehicle_ID'] = raw_v_df_3.Vehicle_ID + raw_v_df_2.Vehicle_ID.max()
    raw_v_df_3['Preceeding'] = raw_v_df_3.Preceeding + raw_v_df_2.Vehicle_ID.max()
    raw_v_df_3['Following'] = raw_v_df_3.Following + raw_v_df_2.Vehicle_ID.max()
    raw_v_df = pd.concat([raw_v_df_1, raw_v_df_2, raw_v_df_3]).reset_index(drop=True)

    raw_v_df = raw_v_df.rename(columns={'Vehicle_ID': 'vid', 'Frame_ID': 'frame_id', 'Lane_ID': 'vlane_id',
                                    'Local_Y': 'vloc_x', 'Local_X': 'vloc_y', 'v_Vel': 'vsp_x', 'v_Acc': 'vacc_x',
                                    'v_Length': 'vlen', 'v_Width': 'vwid', 'v_Class': 'vcid', 'Preceeding': 'lvid', 'Following': 'fvid'})
    raw_v_df = raw_v_df.sort_values(['vid', 'frame_id']).reset_index(drop=True)
    raw_v_df = raw_v_df.drop(['Total_Frames', 'Global_Time', 'Global_X', 'Global_Y', 'Space_Hdwy', 'Time_Hdwy'], axis=1)

    K = 0.3048
    raw_v_df['vloc_x'] = raw_v_df.vloc_x * K
    raw_v_df['vloc_y'] = raw_v_df.vloc_y * K
    raw_v_df['vsp_x'] = raw_v_df.vsp_x * K
    raw_v_df['vacc_x'] = raw_v_df.vacc_x * K
    raw_v_df['vlen'] = raw_v_df.vlen * K
    raw_v_df['vwid'] = raw_v_df.vwid * K
    raw_v_df['vsp_y'] = raw_v_df.groupby('vid').vloc_y.diff().values / 0.1
    raw_v_df['vsp_y'] = raw_v_df.groupby('vid').vsp_y.shift(-1).values
    raw_v_df['vacc_y'] = raw_v_df.groupby('vid').vsp_y.diff().values / 0.1
    raw_v_df.dropna(inplace=True)

    raw_v_df = raw_v_df[raw_v_df.vlane_id.isin([1, 2, 3, 4, 5])]
    raw_v_df = raw_v_df[raw_v_df.vloc_x.between(25, 500)].reset_index(drop=True)

    get_bound_dict = get_boundaries(raw_v_df)
    get_bound_dict[min(get_bound_dict.keys())-1] = [lambda x: -1, lambda x: -1]
    get_bound_dict[max(get_bound_dict.keys())+1] = [lambda x: -1, lambda x: -1]

    raw_v_df = compress_dtype(raw_v_df)
    raw_v_df = parallel_groupby_apply(raw_v_df, 'vid', process_lanes, num_cpu=10)
    raw_v_df['vloc_y_mid'] = (raw_v_df.vloc_y_min + raw_v_df.vloc_y_max) / 2
    printf('Finish Processing Lanes')

    df_lv_llv = parallel_groupby_apply(raw_v_df, 'vid', partial(gen_lv_llv, raw_df=raw_v_df), num_cpu=10)
    raw_v_df = raw_v_df.drop(['lvid', 'fvid'], axis=1).merge(df_lv_llv, on=['vid', 'frame_id'], how='left')
    raw_v_df = raw_v_df.sort_values(['vid', 'frame_id']).reset_index(drop=True)
    printf('Finish Loading, shape=%s' % raw_v_df.shape[0])

    vcols = ['vid', 'frame_id', 'vloc_x', 'vloc_y', 'vsp_x', 'vsp_y', 'vacc_x', 'vacc_y', 'vlen', 'vwid', 'vcid']
    raw_df = raw_v_df.merge(raw_v_df[vcols].rename(columns={col: 'lv' + col[1:] for col in vcols if col.startswith('v')}), on=['lvid', 'frame_id'], how='left') \
                     .merge(raw_v_df[vcols].rename(columns={col: 'llv' + col[1:] for col in vcols if col.startswith('v')}), on=['llvid', 'frame_id'], how='left')
    printf('Finish LV')

    traj_seq = []
    traj_id = 0
    raw_v_lv_df = raw_df[(raw_df.lvsp_x >= 0) & (raw_df.llvsp_x >= 0) & (raw_df.vlane_id.isin([2, 3, 4]))][['vid', 'vlane_id']].drop_duplicates()
    for i, row in raw_v_lv_df.iterrows():
        vid, vlane_id = row.vid, row.vlane_id
        raw_df_sub = raw_df[(raw_df.vid == vid) & (raw_df.vlane_id == vlane_id) & (raw_df.lvsp_x >= 0) & (raw_df.llvsp_x >= 0)].copy()
        frame_list = sorted(raw_df_sub.frame_id.tolist()) + [-1]
        traj_seq_sub, num = [], 0
        n = len(frame_list)
        for i in range(1, n):
            frame_id_prev, frame_id_cur = frame_list[i-1], frame_list[i]
            traj_seq_sub += [frame_id_prev]
            if frame_id_cur - frame_id_prev != 1:
                if len(traj_seq_sub) >= MIN_TIME:
                    traj_seq.append([traj_id, vid, vlane_id, num, traj_seq_sub])
                    traj_id += 1
                    num += 1
                traj_seq_sub = []

    traj_seq_df = pd.DataFrame(traj_seq, columns=['traj_id', 'vid', 'vlane_id', 'num', 'seq'])
    traj_frame_df = traj_seq_df.explode('seq').rename(columns={'seq': 'frame_id'})[['traj_id', 'frame_id', 'vid']]
    df = raw_df.merge(traj_frame_df, on=['vid', 'frame_id'], how='inner').sort_values(['traj_id', 'frame_id']).reset_index(drop=True)
    # back to front
    # df['loc_x_min'], df['loc_x_max'] = np.maximum(df.fvloc_x.fillna(df.vloc_x - 50), df.vloc_x - 50), df.lvloc_x
    df['loc_x_min'], df['loc_x_max'] = df.vloc_x, df.lvloc_x
    df['vgap_x'] = df.lvloc_x - df.vloc_x - df.lvlen
    df['vrelsp_x'] = df.vsp_x - df.lvsp_x
    traj_list_exclude = df[df.vgap_x < 0.1].traj_id.unique()
    df = df[~df.traj_id.isin(traj_list_exclude)].reset_index(drop=True)
    df_cutin_cutout = df.groupby('traj_id').apply(filter_cutin_cutout, include_groups=False).reset_index()
    df = df.merge(df_cutin_cutout, on=['traj_id'], how='inner')
    printf('Finish traj, cnt=%s' % len(df.traj_id.unique()))

    # shift(-1) for acceleration prediction
    df['vacc_x'] = df.groupby('traj_id')['vacc_x'].shift(-1)
    df['vacc_y'] = df.groupby('traj_id')['vacc_y'].shift(-1)
    df['lvacc_x'] = df.groupby('traj_id')['lvacc_x'].shift(-1)
    df['lvacc_y'] = df.groupby('traj_id')['lvacc_y'].shift(-1)
    df['llvacc_x'] = df.groupby('traj_id')['llvacc_x'].shift(-1)
    df['llvacc_y'] = df.groupby('traj_id')['llvacc_y'].shift(-1)
    df.dropna(inplace=True, subset=['vacc_x', 'vacc_y'])

    raw_df = raw_df.set_index(['dataset_id', 'frame_id']).sort_index(level=['dataset_id', 'frame_id'])
    df_sv = parallel_apply(df, partial(gen_all_v_list, raw_df=raw_df), num_cpu=10)
    df_sv.columns = ['traj_id', 'frame_id', 'left_sv_cnt', 'right_sv_cnt', 'all_v_list']
    df = df.merge(df_sv, on=['traj_id', 'frame_id'], how='left')
    df['has_surr'] = (df.left_sv_cnt + df.right_sv_cnt > 0).astype(int)
    # only get cutin and cutout trajectories
    df = df[df.has_cutin + df.has_cutout > 0].reset_index(drop=True)
    printf('Finish all_v_list, cnt=%s' % len(df.traj_id.unique()))

    df['traj_id_old'] = df.traj_id
    traj_id_df = df[['traj_id']].drop_duplicates().sort_values('traj_id')
    traj_id_df['traj_id_index'] = range(len(traj_id_df))
    df = df.merge(traj_id_df, on='traj_id').sort_values(['traj_id_index', 'frame_id'])
    df['traj_id'] = df.traj_id_index

    printf('Finish Extracting, cnt=%s' % len(df.traj_id.unique()))
    print(df.groupby('traj_id').apply(len, include_groups=False).describe())

    df.drop(['traj_id_index'], axis=1).to_csv(pathjoin(ABS_PATH, '../data/cf_pairs_df_ngsim_i80.csv'), index=False)
    printf('Finish Saving')