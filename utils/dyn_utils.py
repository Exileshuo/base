import os
from typing import List, Optional, Tuple

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def _safe_zscore(ts: np.ndarray) -> np.ndarray:
    ts = np.asarray(ts, dtype=np.float32)
    mean = ts.mean(axis=0, keepdims=True)
    std = ts.std(axis=0, keepdims=True) + 1e-6
    return (ts - mean) / std


def _upper_tri(mat: np.ndarray) -> np.ndarray:
    idx = np.triu_indices_from(mat, k=1)
    return mat[idx].astype(np.float32)


def _safe_fisher_z(corr: np.ndarray) -> np.ndarray:
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = np.clip(corr, -0.99999, 0.99999)
    corr = np.arctanh(corr)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 0.0)
    return corr.astype(np.float32)


def compute_window_fc_sequence(ts: np.ndarray, window_size: int, stride: int) -> np.ndarray:
    ts = np.asarray(ts, dtype=np.float32)
    t, _ = ts.shape
    if t <= window_size:
        starts = [0]
        window_size = t
    else:
        starts = list(range(0, t - window_size + 1, stride))
        last_start = t - window_size
        if starts[-1] != last_start:
            starts.append(last_start)

    seq = []
    for s in starts:
        seg = ts[s:s + window_size]
        corr = np.corrcoef(seg, rowvar=False)
        corr = _safe_fisher_z(corr)
        seq.append(_upper_tri(corr))
    return np.stack(seq, axis=0)


def compute_instant_fc_sequence(ts: np.ndarray, stride: int) -> np.ndarray:
    ts = _safe_zscore(ts)
    seq = []
    for t in range(0, ts.shape[0], stride):
        inst = np.outer(ts[t], ts[t])
        inst = np.nan_to_num(inst, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        np.fill_diagonal(inst, 0.0)
        seq.append(_upper_tri(inst))
    return np.stack(seq, axis=0)


def summarize_sequence(seq: np.ndarray) -> np.ndarray:
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim == 1:
        seq = seq[None, :]
    seq_mean = seq.mean(axis=0)
    seq_std = seq.std(axis=0)
    if seq.shape[0] > 1:
        seq_diff = np.abs(np.diff(seq, axis=0)).mean(axis=0)
    else:
        seq_diff = np.zeros(seq.shape[1], dtype=np.float32)
    return np.concatenate([seq_mean, seq_std, seq_diff], axis=0).astype(np.float32)


def build_dynamic_raw_features(timeseries_list: List[np.ndarray], opt) -> np.ndarray:
    features = []
    for idx, ts in enumerate(timeseries_list):
        comps = []
        if getattr(opt, 'dyn_use_window', True):
            win_seq = compute_window_fc_sequence(ts, opt.dyn_window_size, opt.dyn_window_stride)
            comps.append(summarize_sequence(win_seq))
        if getattr(opt, 'dyn_use_inst', True):
            inst_seq = compute_instant_fc_sequence(ts, opt.dyn_inst_stride)
            comps.append(summarize_sequence(inst_seq))
        if not comps:
            raise ValueError('At least one of dyn_use_window and dyn_use_inst must be True.')
        features.append(np.concatenate(comps, axis=0))
        if (idx + 1) % 50 == 0:
            print(f'Dynamic raw features built for {idx + 1}/{len(timeseries_list)} subjects')
    return np.asarray(features, dtype=np.float32)


def fit_transform_dynamic_features(
    raw_dyn_features: np.ndarray,
    train_idx: np.ndarray,
    pca_dim: Optional[int],
) -> Tuple[np.ndarray, StandardScaler, Optional[PCA]]:
    scaler = StandardScaler()
    scaler.fit(raw_dyn_features[train_idx])
    scaled = scaler.transform(raw_dyn_features).astype(np.float32)

    pca = None
    if pca_dim is not None and pca_dim > 0:
        max_comp = min(int(pca_dim), scaled.shape[0], scaled.shape[1], len(train_idx))
        if max_comp >= 1 and max_comp < scaled.shape[1]:
            pca = PCA(n_components=max_comp, random_state=0)
            pca.fit(scaled[train_idx])
            scaled = pca.transform(scaled).astype(np.float32)

    return scaled, scaler, pca


def get_dyn_cache_path(opt) -> str:
    save_dir = os.path.join(opt.data_folder, 'save_tensor')
    os.makedirs(save_dir, exist_ok=True)
    name = (
        f"dynraw_win{int(opt.dyn_use_window)}_inst{int(opt.dyn_use_inst)}_"
        f"ws{opt.dyn_window_size}_wst{opt.dyn_window_stride}_ist{opt.dyn_inst_stride}.pt"
    )
    return os.path.join(save_dir, name)


def load_or_build_dynamic_raw_features(dl, opt) -> torch.Tensor:
    cache_path = get_dyn_cache_path(opt)
    if getattr(opt, 'dyn_cache', True) and os.path.exists(cache_path):
        print(f'Loading cached dynamic raw features from: {cache_path}')
        dyn_raw = torch.load(cache_path)
        if torch.is_tensor(dyn_raw):
            dyn_raw = dyn_raw.cpu().numpy()
        return torch.tensor(dyn_raw, dtype=torch.float32)

    timeseries = dl.get_timeseries(dl.ids)
    dyn_raw = build_dynamic_raw_features(timeseries, opt)
    if getattr(opt, 'dyn_cache', True):
        torch.save(torch.tensor(dyn_raw, dtype=torch.float32), cache_path)
        print(f'Saved dynamic raw features to: {cache_path}')
    return torch.tensor(dyn_raw, dtype=torch.float32)
