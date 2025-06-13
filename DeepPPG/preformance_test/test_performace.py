import os
import sys
script_dir = os.path.dirname(os.path.realpath(__file__))
parent_dir = os.path.dirname(os.path.dirname(script_dir))
sys.path.append(parent_dir)
import numpy as np
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from statsmodels.stats.proportion import proportion_confint
from sklearn.utils import resample
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.metrics import confusion_matrix

from DeepECG.dataset.dataset import ECGDataset
from DeepECG.model.resnet1d import ResNet1d
from DeepECG.model.resnet_t_dist import MetaResNet1d
from DeepECG.model.base import to_tensor


def calculate_metrics_with_ci(y_true, y_pred, y_score, n_bootstrap=2000, alpha=0.05):
    # basic metrics
    acc = accuracy_score(y_true, y_pred)
    sens = recall_score(y_true, y_pred, average='binary')
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    spec = tn / (tn + fp)

    # CI for Accuracy
    acc_ci = proportion_confint(int((y_true == y_pred).sum()), len(y_true), alpha=alpha, method='beta')
    
    # CI for Sensitivity
    sens_ci = proportion_confint(tp, tp + fn, alpha=alpha, method='beta')
    
    # CI for Specificity
    spec_ci = proportion_confint(tn, tn + fp, alpha=alpha, method='beta')
    
    # CI for AUC
    auc = roc_auc_score(y_true, y_score)
    boot_auc = []
    rng = np.random.RandomState(42)
    for _ in range(n_bootstrap):
        indices = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[indices])) < 2:
            continue
        boot_auc.append(roc_auc_score(y_true[indices], y_score[indices]))
    boot_auc = np.sort(boot_auc)
    auc_ci = (
        boot_auc[int((alpha / 2) * len(boot_auc))],
        boot_auc[int((1 - alpha / 2) * len(boot_auc))]
    )
    
    # CI for F1
    f1 = f1_score(y_true, y_pred, average='binary')
    boot_f1 = []
    for _ in range(n_bootstrap):
        indices = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[indices])) < 2:
            continue
        boot_f1.append(f1_score(y_true[indices], y_pred[indices]))
    boot_f1 = np.sort(boot_f1)
    f1_ci = (
        boot_f1[int((alpha / 2) * len(boot_f1))],
        boot_f1[int((1 - alpha / 2) * len(boot_f1))]
    )

    return {
        "accuracy": (acc, acc_ci),
        "sensitivity": (sens, sens_ci),
        "specificity": (spec, spec_ci),
        "auc": (auc, auc_ci),
        "f1": (f1, f1_ci),
    }

def plot_roc(y_true, y_score):
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)

    plt.figure()
    plt.plot(fpr, tpr, label=f'AUC = {auc:.3f}')
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(y_true, y_pred, labels=None):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show()

def plot_sensitivity_specificity_from_csv(csv_path, pos_label=1, thresholds=None):
    """
    Read prediction results from a CSV file and plot the sensitivity and specificity curves across different thresholds

    Parameters:
        •	csv_path: Path to the CSV file containing 'pred_prob' (predicted probabilities) and 'y_true' (true labels)
        •	pos_label: The label representing the positive class
        •	thresholds: Optional list or array of threshold values to evaluate
    """
    df = pd.read_csv(csv_path)
    y_probs = df['pred_prob'].values
    y_true = df['y_true'].values.astype(int)

    if thresholds is None:
        thresholds = np.linspace(0, 1, 100)

    sensitivities = []
    specificities = []

    for thr in thresholds:
        preds = (y_probs >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

        sensitivities.append(sensitivity)
        specificities.append(specificity)

    # plot
    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, sensitivities, label='Sensitivity', linewidth=2)
    plt.plot(thresholds, specificities, label='Specificity', linewidth=2)
    plt.xlabel('Threshold')
    plt.ylabel('Metric Value')
    plt.title('Sensitivity and Specificity vs. Threshold')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_ppv_npv_from_csv(csv_path, pos_label=1, thresholds=None):
    """
    Read prediction results from a CSV file and plot the sensitivity and specificity curves across different thresholds

    Parameters:
        •	csv_path: Path to the CSV file containing 'pred_prob' (predicted probabilities) and 'y_true' (true labels)
        •	pos_label: The label representing the positive class
        •	thresholds: Optional list or array of threshold values to evaluate
    """
    df = pd.read_csv(csv_path)
    y_probs = df['pred_prob'].values
    y_true = df['y_true'].values.astype(int)

    if thresholds is None:
        thresholds = np.linspace(0, 1, 100)

    ppvs = []
    npvs = []

    for thr in thresholds:
        preds = (y_probs >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()

        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0

        ppvs.append(ppv)
        npvs.append(npv)

    # plot
    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, ppvs, label='PPV', linewidth=2)
    plt.plot(thresholds, npvs, label='NPV', linewidth=2)
    plt.xlabel('Threshold')
    plt.ylabel('Metric Value')
    plt.title('PPV and NPV vs. Threshold')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--test_path', type=str, default='DeepECG/dataset/alpine/all_test_1_year.csv')
    parser.add_argument('--data_dir', type=str, default='g:\\/NEXUS/ECG_files/')
    parser.add_argument('--label_col', type=str, default='AF_1year')
    parser.add_argument('--model_save_path', type=str, default="DeepECG/performance_test/save_best_models/1_year_meta_td_patient_level_all_lead/MetaResNet_state_dict.pth")
    parser.add_argument('--result_save_path', type=str, default="DeepECG/performance_test/saved_results/1_year_meta_td_patient_level_all_lead.csv")

    args = parser.parse_args()

    used_leads = ['I','II','III','V1','V2','V3','V4','V5','V6','aVR','aVL','aVF']
    # used_leads = ["I"]
    test_df = pd.read_csv(args.test_path)
    dataset = ECGDataset(df=test_df,
                         directory=args.data_dir,
                         label_column=args.label_col,
                         output_image=False,
                         sig_arr_length=2048,
                         specify_leads=used_leads,
                         bandpass_lower=0.1,
                         bandpass_higher=100,
                         median_filter_size=5,
                         do_meta=True,
                         num_class=2,
                         )
    dataloader = DataLoader(dataset, batch_size=1000, shuffle=False)
    model = MetaResNet1d(nOUT=2, in_ch=len(used_leads), out_ch=256, mid_ch=64, if_t_dist=True)
    model.load_state_dict(torch.load(args.model_save_path))
    model.to('cuda')
    model.eval()
    print("Model Loaded!")

    preds = []
    trues = []
    for batch in dataloader:
        ecgs, meta, labels, _ = batch
        ecgs = to_tensor(ecgs, "float32", 'cuda')
        meta = to_tensor(meta, "float32", 'cuda')
        labels = to_tensor(labels, "float", "cpu")
        # preds.extend(model(ecgs, meta).squeeze().to('cpu').tolist())
        # trues.extend(labels.squeeze().tolist())
        y_pred, feat, center_loss, means, ra, rl = model(ecgs, meta)
        preds.extend(y_pred[:, -1].to('cpu').tolist())
        trues.extend(labels[:, -1].tolist())
    
    preds = np.array(preds)
    trues = np.array(trues)
    y_preds = (preds >= 0.5).astype(int)

    # save the rerults
    results_df = pd.DataFrame()
    results_df = pd.DataFrame({
        'pred_prob': preds,
        'y_true': trues
    })
    results_df.to_csv(args.result_save_path, index=False)

    results = calculate_metrics_with_ci(trues, y_preds, preds)
    for metric, (val, ci) in results.items():
        print(f"{metric.capitalize()}: {val:.3f} (95% CI: {ci[0]:.3f} – {ci[1]:.3f})")

    plot_roc(trues, preds)
    plot_confusion_matrix(trues, y_preds, labels=["No AF", "New-onset AF"])
    # plot sen. and spe. vs thresholds
    plot_sensitivity_specificity_from_csv(args.result_save_path)
    plot_ppv_npv_from_csv(args.result_save_path)

