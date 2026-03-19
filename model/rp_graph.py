import numpy as np


def _is_missing(v):
    if v is None:
        return True
    if isinstance(v, str):
        vv = v.strip().lower()
        if vv in {"", "nan", "n/a", "na", "none", "-1"}:
            return True
    return False


def _safe_float(v):
    if _is_missing(v):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _same_categorical(a, b):
    if _is_missing(a) or _is_missing(b):
        return False
    return a == b


def create_reward_penalty_graph(ph_dict, labels, train_idx, val_idx, test_idx, args):
    """
    Build reward / penalty / motivation graphs.

    Return shape:
        (num_scores, 3, num_nodes, num_nodes)

    channels:
        0 -> reward graph
        1 -> penalty graph
        2 -> motivation graph
    """
    scores = args.scores
    num_nodes = len(labels)

    reward_graph = np.zeros((len(scores), num_nodes, num_nodes), dtype=np.float32)
    penalty_graph = np.zeros((len(scores), num_nodes, num_nodes), dtype=np.float32)
    motivation_graph = np.zeros((len(scores), num_nodes, num_nodes), dtype=np.float32)

    train_idx = np.asarray(train_idx)
    val_idx = np.asarray(val_idx)
    test_idx = np.asarray(test_idx)

    for l, score in enumerate(scores):
        label_dict = ph_dict[score]
        is_numeric_score = score in [args.ages, 'FIQ']

        if is_numeric_score:
            # ---------- train-train: reward / penalty ----------
            for i in train_idx:
                vi = _safe_float(label_dict[i])
                if vi is None:
                    continue

                for j in train_idx:
                    vj = _safe_float(label_dict[j])
                    if vj is None:
                        continue

                    if abs(vi - vj) < 2:
                        if labels[i] == labels[j]:
                            reward_graph[l, i, j] += 1.0
                        else:
                            penalty_graph[l, i, j] += 1.0

                # ---------- train-val: motivation ----------
                for k in val_idx:
                    vk = _safe_float(label_dict[k])
                    if vk is None:
                        continue
                    if abs(vi - vk) < 2:
                        motivation_graph[l, i, k] += 1.0
                        motivation_graph[l, k, i] += 1.0

                # ---------- train-test: motivation ----------
                for v in test_idx:
                    vv = _safe_float(label_dict[v])
                    if vv is None:
                        continue
                    if abs(vi - vv) < 2:
                        motivation_graph[l, i, v] += 1.0
                        motivation_graph[l, v, i] += 1.0

            # ---------- val-val / val-test ----------
            for i in val_idx:
                vi = _safe_float(label_dict[i])
                if vi is None:
                    continue

                for k in val_idx:
                    vk = _safe_float(label_dict[k])
                    if vk is None:
                        continue
                    if abs(vi - vk) < 2:
                        motivation_graph[l, i, k] += 1.0

                for v in test_idx:
                    vv = _safe_float(label_dict[v])
                    if vv is None:
                        continue
                    if abs(vi - vv) < 2:
                        motivation_graph[l, i, v] += 1.0
                        motivation_graph[l, v, i] += 1.0

            # ---------- test-test ----------
            for i in test_idx:
                vi = _safe_float(label_dict[i])
                if vi is None:
                    continue

                for v in test_idx:
                    vv = _safe_float(label_dict[v])
                    if vv is None:
                        continue
                    if abs(vi - vv) < 2:
                        motivation_graph[l, i, v] += 1.0

        else:
            # ---------- train-train: reward / penalty ----------
            for i in train_idx:
                vi = label_dict[i]

                for j in train_idx:
                    vj = label_dict[j]
                    if not _same_categorical(vi, vj):
                        continue

                    if labels[i] == labels[j]:
                        reward_graph[l, i, j] += 1.0
                    else:
                        penalty_graph[l, i, j] += 1.0

                # ---------- train-val: motivation ----------
                for k in val_idx:
                    vk = label_dict[k]
                    if _same_categorical(vi, vk):
                        motivation_graph[l, i, k] += 1.0
                        motivation_graph[l, k, i] += 1.0

                # ---------- train-test: motivation ----------
                for v in test_idx:
                    vv = label_dict[v]
                    if _same_categorical(vi, vv):
                        motivation_graph[l, i, v] += 1.0
                        motivation_graph[l, v, i] += 1.0

            # ---------- val-val / val-test ----------
            for i in val_idx:
                vi = label_dict[i]

                for k in val_idx:
                    vk = label_dict[k]
                    if _same_categorical(vi, vk):
                        motivation_graph[l, i, k] += 1.0

                for v in test_idx:
                    vv = label_dict[v]
                    if _same_categorical(vi, vv):
                        motivation_graph[l, i, v] += 1.0
                        motivation_graph[l, v, i] += 1.0

            # ---------- test-test ----------
            for i in test_idx:
                vi = label_dict[i]

                for v in test_idx:
                    vv = label_dict[v]
                    if _same_categorical(vi, vv):
                        motivation_graph[l, i, v] += 1.0

    final_graph = np.stack((reward_graph, penalty_graph, motivation_graph), axis=1).astype(np.float32)
    return final_graph