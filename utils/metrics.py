import warnings
from math import log10

import numpy as np
from scipy.special import softmax
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score


warnings.filterwarnings("ignore")


def PSNR(mse, peak=1.0):
    return 10 * log10((peak ** 2) / mse)


class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(preds, labels):
    correct_prediction = np.equal(np.argmax(preds, 1), labels).astype(np.float32)
    return np.sum(correct_prediction), np.mean(correct_prediction)


def prf(preds, labels):
    pred_lab = np.argmax(preds, 1)
    p, r, f, _ = precision_recall_fscore_support(labels, pred_lab, average='binary')
    return [p, r, f]


def auc(preds, labels, is_logit=True):
    if is_logit:
        pos_probs = softmax(preds, axis=1)[:, 1]
    else:
        pos_probs = preds[:, 1]
    try:
        auc_out = roc_auc_score(labels, pos_probs)
    except Exception:
        auc_out = 0.0
    return float(auc_out)


def numeric_score(pred, gt):
    fp = np.float64(np.sum((pred == 1) & (gt == 0)))
    fn = np.float64(np.sum((pred == 0) & (gt == 1)))
    tp = np.float64(np.sum((pred == 1) & (gt == 1)))
    tn = np.float64(np.sum((pred == 0) & (gt == 0)))
    return fp, fn, tp, tn


def metrics(preds, labels):
    preds = np.argmax(preds, 1)
    fp, fn, tp, tn = numeric_score(preds, labels)
    sensitivity = tp / (tp + fn + 1e-10)
    specificity = tn / (tn + fp + 1e-10)
    precision = tp / (tp + fp + 1e-10)
    recall = sensitivity
    f1 = 2 * precision * recall / (precision + recall + 1e-10)
    return float(sensitivity), float(specificity), float(f1)


def balanced_accuracy(preds, labels):
    sensitivity, specificity, _ = metrics(preds, labels)
    return float((sensitivity + specificity) / 2.0)
