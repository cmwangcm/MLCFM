import os
import numpy as np
import pandas as pd
import pickle
import torch
import shutil
from datetime import datetime
from multiprocessing import Pool

def check_nan_inf(tensor, name):
    if torch.isnan(tensor).any():
        print(f"{name} contains NaN!")
    if torch.isinf(tensor).any():
        print(f"{name} contains Inf!")

def printf(text):
    print('%s ---- %s' % (str(datetime.today())[:19], text))

def pathjoin(*args):
    return os.path.join(*args).replace('\\', '/')

def pathmake(dir_name, clean=False):
    if os.path.isdir(dir_name):
        if clean:
            shutil.rmtree(dir_name)
            os.makedirs(dir_name)
    else:
        os.makedirs(dir_name)

def list_all_files(directory):
    files = []
    for root, dirs, filenames in os.walk(directory):
        for filename in filenames:
            files.append(os.path.join(root, filename))
    return files

def remove_files(dir_name, pattern='temp'):
    for f in list_all_files(dir_name):
        if pattern in f:
            os.remove(f)

def epoch_time(start_time, end_time):
    elapsed_time = end_time - start_time
    elapsed_mins = int(elapsed_time / 60)
    elapsed_secs = int(elapsed_time - (elapsed_mins * 60))
    return elapsed_mins, elapsed_secs

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

def random_spaced(low, high, delta, n, size=None):
    if n == 0:
        return []
    empty_space = high - low - (n-1)*delta
    if empty_space < 0:
        return []
    if size is None:
        u = np.random.rand(n)
    else:
        u = np.random.rand(size, n)
    x = empty_space * np.sort(u, axis=-1)
    return (low + x + delta * np.arange(n)).astype(int)

def intersects(a, b):
    return a[0] < b[1] and b[0] < a[1]

def list_diff(l1, l2):
    return (np.array(l1) - np.array(l2)).tolist()

def list_fill(l, n):
    r = n - len(l)
    return l if r == 0 else l + [1] * r

def argmedian(arr):
    sorted_indices = np.argsort(arr)
    n = len(arr)
    median_index = sorted_indices[n // 2]
    return median_index

def parallel_groupby_apply(df, col, func, num_cpu=5):
    df_list = []
    for col_item in df[col].unique():
        df_list.append(df[df[col] == col_item])
    with Pool(num_cpu) as pool:
        results = pool.map(func, df_list)
    return pd.concat(results).reset_index(drop=True)

def parallel_apply(df, func, num_cpu=5):
    with Pool(num_cpu) as pool:
        results = pool.map(func, [row for _, row in df.iterrows()])
    return pd.DataFrame(results)

class BucketManager:
    def __init__(self, num_buckets=10, timeout=5):
        self.num_buckets = num_buckets
        self.timeout = timeout
        self.buckets = [None] * num_buckets
        self.timers = [0] * num_buckets

    def update_buckets(self, id_sequence):
        for i in range(self.num_buckets):
            if self.buckets[i] is not None:
                self.timers[i] += 1
                if self.timers[i] >= self.timeout:
                    self.buckets[i] = None
                    self.timers[i] = 0

        for vehicle_id in id_sequence:
            if vehicle_id in self.buckets:
                idx = self.buckets.index(vehicle_id)
                self.timers[idx] = 0
            else:
                for i in range(self.num_buckets):
                    if self.buckets[i] is None:
                        self.buckets[i] = vehicle_id
                        self.timers[i] = 0
                        break

    def get_buckets(self):
        return self.buckets


def compress_dtype(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    import numpy as np
    initial_memory = df.memory_usage(deep=True).sum() / 1024 ** 2
    df_compressed = df.copy()

    for col in df.columns:
        col_data = df[col]
        if pd.api.types.is_float_dtype(col_data):
            col_min, col_max = col_data.min(), col_data.max()

            if np.finfo(np.float32).min <= col_min and col_max <= np.finfo(np.float32).max:
                df_compressed[col] = col_data.astype(np.float32)
                if verbose:
                    print(f'ℹ️ {col} cast to float32')
            else:
                # 超出 float32 范围（如极端科学数据）保留 float64
                df_compressed[col] = col_data.astype(np.float64)
                if verbose:
                    print(f'⚠️ {col} retained as float64')

    final_memory = df_compressed.memory_usage(deep=True).sum() / 1024 ** 2
    if verbose:
        print(f'🧠 Memory usage reduced: {initial_memory:.2f} MB → {final_memory:.2f} MB ({100 * (1 - final_memory / initial_memory):.1f}%)')

    return df_compressed
