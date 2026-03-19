import os
import time

import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import roc_auc_score
from tensorboardX import SummaryWriter

from model.mm_gtunets import MM_GTUNets
from model.rp_graph import create_reward_penalty_graph
from opt import OptInit
from utils.dyn_utils import fit_transform_dynamic_features, load_or_build_dynamic_raw_features
from utils.mydataloader import MyDataloader
from utils.tools import EarlyStopping, feature_selection, print_result, save_result


def safe_auc_from_probs(pos_probs, labels_np):
    try:
        return float(roc_auc_score(labels_np, pos_probs))
    except Exception:
        return 0.0


def eval_from_probs(pos_probs, labels_np, threshold=0.5):
    pos_probs = np.asarray(pos_probs, dtype=np.float32).reshape(-1)
    labels_np = np.asarray(labels_np, dtype=np.int64).reshape(-1)
    pred = (pos_probs >= threshold).astype(np.int64)

    tp = np.sum((pred == 1) & (labels_np == 1)).astype(np.float64)
    tn = np.sum((pred == 0) & (labels_np == 0)).astype(np.float64)
    fp = np.sum((pred == 1) & (labels_np == 0)).astype(np.float64)
    fn = np.sum((pred == 0) & (labels_np == 1)).astype(np.float64)

    acc = float((tp + tn) / max(len(labels_np), 1))
    sen = float(tp / (tp + fn + 1e-10))
    spe = float(tn / (tn + fp + 1e-10))
    bacc = float((sen + spe) / 2.0)
    precision = float(tp / (tp + fp + 1e-10))
    f1 = float(2 * precision * sen / (precision + sen + 1e-10))
    auc_value = safe_auc_from_probs(pos_probs, labels_np)

    return {
        "correct": int(tp + tn),
        "acc": acc,
        "sen": sen,
        "spe": spe,
        "f1": f1,
        "auc": auc_value,
        "bacc": bacc,
        "threshold": float(threshold),
    }


def logits_to_pos_probs(logits):
    logits_np = logits.detach().cpu().numpy()
    return softmax(logits_np, axis=1)[:, 1].astype(np.float32)


def find_best_threshold_by_bacc(pos_probs, labels_np, min_thr=0.05, max_thr=0.95, step=0.01):
    thresholds = np.arange(min_thr, max_thr + 1e-8, step, dtype=np.float32)

    best_metrics = None
    best_thr = 0.5

    for thr in thresholds:
        cur = eval_from_probs(pos_probs, labels_np, threshold=float(thr))

        if best_metrics is None:
            best_metrics = cur
            best_thr = float(thr)
            continue

        better = False
        if cur["bacc"] > best_metrics["bacc"] + 1e-8:
            better = True
        elif abs(cur["bacc"] - best_metrics["bacc"]) <= 1e-8 and cur["auc"] > best_metrics["auc"] + 1e-8:
            better = True
        elif (
            abs(cur["bacc"] - best_metrics["bacc"]) <= 1e-8
            and abs(cur["auc"] - best_metrics["auc"]) <= 1e-8
            and abs(float(thr) - 0.5) < abs(best_thr - 0.5)
        ):
            better = True

        if better:
            best_metrics = cur
            best_thr = float(thr)

    best_metrics["threshold"] = float(best_thr)
    return float(best_thr), best_metrics


def is_better_metric(cur_metrics, best_metrics, tol=1e-6):
    if best_metrics is None:
        return True
    if cur_metrics["bacc"] > best_metrics["bacc"] + tol:
        return True
    if abs(cur_metrics["bacc"] - best_metrics["bacc"]) <= tol and cur_metrics["auc"] > best_metrics["auc"] + tol:
        return True
    if (
        abs(cur_metrics["bacc"] - best_metrics["bacc"]) <= tol
        and abs(cur_metrics["auc"] - best_metrics["auc"]) <= tol
        and cur_metrics["acc"] > best_metrics["acc"] + tol
    ):
        return True
    return False


def make_early_stop_value(metric_dict):
    return -metric_dict["bacc"]


def run_forward(model, x_fold, ph_features, affinity_graphs, dyn_fold, index=None):
    outputs, graph_loss = model(x_fold, ph_features, affinity_graphs, dyn_fold)
    if index is None:
        return outputs, graph_loss
    return outputs[index], graph_loss


def train_one_fold(
    model,
    x_fold,
    dyn_fold,
    ph_features,
    affinity_graphs,
    labels_device,
    y,
    train_ind,
    val_ind,
    optimizer,
    loss_fn,
    writer,
    fold,
    fold_model_path,
    threshold_path,
    early_stopping,
    opt,
):
    print(f" Number of training samples {len(train_ind)}")
    print(f" Number of validation samples {len(val_ind)}")
    print(" Start training...")

    best_metrics = None
    best_epoch = -1
    best_threshold = 0.5

    for epoch in range(opt.epoch):
        model.train()
        optimizer.zero_grad()

        train_logits, graph_loss = run_forward(
            model=model,
            x_fold=x_fold,
            ph_features=ph_features,
            affinity_graphs=affinity_graphs,
            dyn_fold=dyn_fold,
            index=train_ind,
        )
        loss = loss_fn(train_logits, labels_device[train_ind]) + graph_loss
        loss.backward()
        optimizer.step()

        train_probs = logits_to_pos_probs(train_logits)
        train_metrics = eval_from_probs(train_probs, y[train_ind], threshold=0.5)

        model.eval()
        with torch.no_grad():
            val_logits, val_graph_loss = run_forward(
                model=model,
                x_fold=x_fold,
                ph_features=ph_features,
                affinity_graphs=affinity_graphs,
                dyn_fold=dyn_fold,
                index=val_ind,
            )
            val_loss = loss_fn(val_logits, labels_device[val_ind]) + val_graph_loss
            val_probs = logits_to_pos_probs(val_logits)
            val_threshold, val_metrics = find_best_threshold_by_bacc(val_probs, y[val_ind])

        if writer is not None:
            writer.add_scalar("train/loss", loss.item(), epoch)
            writer.add_scalar("train/acc@0.5", train_metrics["acc"], epoch)
            writer.add_scalar("train/auc", train_metrics["auc"], epoch)
            writer.add_scalar("train/bacc@0.5", train_metrics["bacc"], epoch)

            writer.add_scalar("val/loss", val_loss.item(), epoch)
            writer.add_scalar("val/acc@best_thr", val_metrics["acc"], epoch)
            writer.add_scalar("val/auc", val_metrics["auc"], epoch)
            writer.add_scalar("val/bacc@best_thr", val_metrics["bacc"], epoch)
            writer.add_scalar("val/f1@best_thr", val_metrics["f1"], epoch)
            writer.add_scalar("val/best_threshold", val_threshold, epoch)

        if epoch % opt.print_freq == 0:
            lr = optimizer.state_dict()["param_groups"][0]["lr"]
            print(
                "Epoch: {},\tlr: {:.5f},\ttrain loss: {:.5f},\ttrain acc@0.5: {:.5f},\t"
                "val loss: {:.5f},\tval auc: {:.5f},\tval bacc(best_thr={:.2f}): {:.5f}".format(
                    epoch,
                    lr,
                    loss.item(),
                    train_metrics["acc"],
                    val_loss.item(),
                    val_metrics["auc"],
                    val_threshold,
                    val_metrics["bacc"],
                )
            )

        if is_better_metric(val_metrics, best_metrics):
            best_metrics = val_metrics.copy()
            best_epoch = epoch
            best_threshold = float(val_threshold)

            if opt.model_save:
                os.makedirs(opt.ckpt_path, exist_ok=True)
                torch.save(model.state_dict(), fold_model_path)
                np.save(threshold_path, np.array([best_threshold], dtype=np.float32))
                print(
                    "Epoch:{} ✔ Saved model to:{} (best by val BACC/AUC: {:.5f}/{:.5f}, thr={:.2f})".format(
                        epoch,
                        fold_model_path,
                        val_metrics["bacc"],
                        val_metrics["auc"],
                        best_threshold,
                    )
                )

        early_stop_value = make_early_stop_value(val_metrics)
        early_stopping(early_stop_value, model)
        if early_stopping.early_stop:
            print("Early stopping")
            break

    if best_metrics is None:
        best_metrics = {"acc": 0.0, "auc": 0.0, "bacc": 0.0, "sen": 0.0, "spe": 0.0, "f1": 0.0}
        best_threshold = 0.5

    print(
        "\r\n => Fold {} best epoch {}, val_acc {:.5f}, val_auc {:.5f}, val_bacc {:.5f}, val_thr {:.2f}\n".format(
            fold,
            best_epoch,
            best_metrics["acc"],
            best_metrics["auc"],
            best_metrics["bacc"],
            best_threshold,
        )
    )
    return best_metrics, best_threshold


def evaluate_one_fold(
    model,
    x_fold,
    dyn_fold,
    ph_features,
    affinity_graphs,
    y,
    test_ind,
    fold_model_path,
    threshold_path,
    fold,
):
    print(f" Number of testing samples {len(test_ind)}")
    print(" Start testing...")
    model.load_state_dict(torch.load(fold_model_path, map_location=model.device), strict=False)

    if os.path.exists(threshold_path):
        best_threshold = float(np.load(threshold_path).reshape(-1)[0])
    else:
        best_threshold = 0.5

    model.eval()
    with torch.no_grad():
        logits, _ = run_forward(
            model=model,
            x_fold=x_fold,
            ph_features=ph_features,
            affinity_graphs=affinity_graphs,
            dyn_fold=dyn_fold,
            index=test_ind,
        )
        test_probs = logits_to_pos_probs(logits)
        test_metrics = eval_from_probs(test_probs, y[test_ind], threshold=best_threshold)

    print(
        " Fold {} test accuracy {:.5f}, AUC {:.5f}, BACC {:.5f}, threshold {:.2f}".format(
            fold, test_metrics["acc"], test_metrics["auc"], test_metrics["bacc"], best_threshold
        )
    )
    return test_metrics


def start_timer(device):
    if device.type == "cuda":
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        return ("cuda", start, end)
    return ("cpu", time.perf_counter(), None)


def stop_timer(timer_obj):
    timer_type, start, end = timer_obj
    if timer_type == "cuda":
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / 1000.0
    return time.perf_counter() - start


if __name__ == "__main__":
    settings = OptInit(model="MM_GTUNets_BaseA_ThrBACC", dataset="ABIDE", atlas="aal")
    opt = settings.initialize()
    settings.print_args()

    dl = MyDataloader(opt)
    raw_x, y, ph_dict, ph_data = dl.load_data(save=False)
    raw_x = np.asarray(raw_x, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    ph_features = torch.from_numpy(np.asarray(ph_data, dtype=np.float32)).float()
    labels_device = torch.tensor(y, dtype=torch.long, device=opt.device)

    dyn_raw_all = None
    if opt.use_dyn:
        dyn_raw_all = load_or_build_dynamic_raw_features(dl, opt).cpu().numpy().astype(np.float32)
        print(f"Dynamic raw feature shape: {dyn_raw_all.shape}")

    n_folds = opt.folds
    cv_splits = dl.data_split(n_folds, val_ratio=0.1)

    corrects = np.zeros(n_folds, dtype=np.int32)
    accs = np.zeros(n_folds, dtype=np.float32)
    sens = np.zeros(n_folds, dtype=np.float32)
    spes = np.zeros(n_folds, dtype=np.float32)
    baccs = np.zeros(n_folds, dtype=np.float32)
    f1s = np.zeros(n_folds, dtype=np.float32)
    aucs = np.zeros(n_folds, dtype=np.float32)
    times = np.zeros(n_folds, dtype=np.float32)
    thresholds = np.zeros(n_folds, dtype=np.float32)

    for fold in range(n_folds):
        print(f"\r\n========================== Fold {fold} ==========================")
        train_ind, val_ind, test_ind = cv_splits[fold]

        x_fold = feature_selection(raw_x, y, train_ind, opt.node_dim)

        dyn_fold = None
        if opt.use_dyn:
            dyn_fold_np, _, _ = fit_transform_dynamic_features(dyn_raw_all, train_ind, opt.dyn_pca_dim)
            dyn_fold = torch.from_numpy(dyn_fold_np).float()
            opt.dyn_feat_dim = dyn_fold.shape[1]
            print(f"Fold {fold} dynamic feature shape after fold-safe transform: {dyn_fold.shape}")
        else:
            opt.dyn_feat_dim = None

        affinity_graphs = torch.from_numpy(
            create_reward_penalty_graph(ph_dict, y, train_ind, val_ind, test_ind, opt)
        ).float()

        model = MM_GTUNets(opt, fold, dyn_in_dim=opt.dyn_feat_dim).to(opt.device)
        print(model)

        loss_fn = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr, weight_decay=opt.wd)
        early_stopping = EarlyStopping(patience=opt.early_stop, verbose=True)

        fold_model_path = os.path.join(opt.ckpt_path, f"fold{fold}.pth")
        threshold_path = os.path.join(opt.ckpt_path, f"fold{fold}_best_threshold.npy")

        writer = None
        if opt.log_save:
            writer = SummaryWriter(f"{opt.logdir}/{opt.model}_{opt.dataset}_{opt.atlas}_log/{fold}")

        if opt.train == 1:
            timer_obj = start_timer(opt.device)
            model.train_vae(ph_features[train_ind])
            _, best_threshold = train_one_fold(
                model=model,
                x_fold=x_fold,
                dyn_fold=dyn_fold,
                ph_features=ph_features,
                affinity_graphs=affinity_graphs,
                labels_device=labels_device,
                y=y,
                train_ind=train_ind,
                val_ind=val_ind,
                optimizer=optimizer,
                loss_fn=loss_fn,
                writer=writer,
                fold=fold,
                fold_model_path=fold_model_path,
                threshold_path=threshold_path,
                early_stopping=early_stopping,
                opt=opt,
            )
            thresholds[fold] = best_threshold
            times[fold] = stop_timer(timer_obj)
            print(f"Training time of {fold}-fold data: {times[fold]:.5f} s\n")

        test_metrics = evaluate_one_fold(
            model=model,
            x_fold=x_fold,
            dyn_fold=dyn_fold,
            ph_features=ph_features,
            affinity_graphs=affinity_graphs,
            y=y,
            test_ind=test_ind,
            fold_model_path=fold_model_path,
            threshold_path=threshold_path,
            fold=fold,
        )

        corrects[fold] = int(test_metrics["correct"])
        accs[fold] = test_metrics["acc"]
        sens[fold] = test_metrics["sen"]
        spes[fold] = test_metrics["spe"]
        baccs[fold] = test_metrics["bacc"]
        f1s[fold] = test_metrics["f1"]
        aucs[fold] = test_metrics["auc"]
        thresholds[fold] = test_metrics["threshold"]

        print(f"img_weight: {model.img_weight}")
        print(f"ph_weight: {model.ph_weight}")
        print(f"static_weight: {model.static_weight}")
        print(f"dyn_weight: {model.dyn_weight}")
        print(f"scores_weight: {opt.scores}:{model.rp_attention.weights.data}")

        if writer is not None:
            writer.close()

    print("\r\n========================== Finish ==========================")
    if opt.train == 1:
        print("=> Average training time in {}-fold CV: {:.5f} s".format(n_folds, np.mean(times)))
    print("=> Average selected threshold in {}-fold CV: {:.4f}({:.4f})".format(
        n_folds, np.mean(thresholds), np.var(thresholds)
    ))
    print_result(opt, n_folds, accs, sens, spes, aucs, f1s, baccs=baccs)
    if opt.result_save:
        save_result(opt, n_folds, accs, sens, spes, aucs, f1s, baccs=baccs)