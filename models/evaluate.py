"""
Sound of Times - Comprehensive Model Evaluation Suite
Computes statistical accuracy, R^2, MAE, RMSE, and Confusion Matrix metrics
(True Positives, False Positives, False Negatives, Precision, Recall, FPR, FNR, F1)
across all trained sonification neural networks.
"""

import os
import torch
import numpy as np
from typing import Dict, Any

from .forest.model import ForestSonificationNN
from .forest.train import generate_synthetic_forest_data
from .ocean.model import OceanSonificationNN
from .ocean.train import generate_synthetic_ocean_data
from .atmosphere.model import AtmosphereSonificationNN
from .atmosphere.train import generate_synthetic_atmosphere_data
from .vision.model import VisionSonificationCNN
from .vision.train import generate_synthetic_vision_dataset
from .unified.model import EarthSystemVAE
from .unified.train import generate_unified_earth_dataset


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, param_names: list) -> Dict[str, Dict[str, float]]:
    metrics = {}
    for i, name in enumerate(param_names):
        yt = y_true[:, i]
        yp = y_pred[:, i]
        mae = float(np.mean(np.abs(yt - yp)))
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        ss_tot = np.sum((yt - np.mean(yt)) ** 2)
        ss_res = np.sum((yt - yp) ** 2)
        r2 = float(1.0 - (ss_res / (ss_tot + 1e-10)))
        mape = float(np.mean(np.abs((yt - yp) / (np.abs(yt) + 1e-6))) * 100.0)
        metrics[name] = {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE%": mape}
    return metrics


def compute_confusion_metrics(y_true_bin: np.ndarray, y_pred_bin: np.ndarray) -> Dict[str, Any]:
    tp = int(np.sum((y_true_bin == 1) & (y_pred_bin == 1)))
    fp = int(np.sum((y_true_bin == 0) & (y_pred_bin == 1)))
    fn = int(np.sum((y_true_bin == 1) & (y_pred_bin == 0)))
    tn = int(np.sum((y_true_bin == 0) & (y_pred_bin == 0)))

    total = len(y_true_bin)
    acc = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "Total": total,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Accuracy": acc,
        "Precision": precision,
        "Recall": recall,
        "FPR": fpr,
        "FNR": fnr,
        "F1": f1,
    }


def evaluate_forest(device: str = "cpu", n_test: int = 1000):
    model = ForestSonificationNN().to(device)
    ckpt = torch.load("models/forest/checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    X_raw, Y_true = generate_synthetic_forest_data(n_samples=n_test, seed=999)
    in_min = ForestSonificationNN.INPUT_MIN.numpy()
    in_max = ForestSonificationNN.INPUT_MAX.numpy()
    X_norm = np.clip((X_raw - in_min) / (in_max - in_min), 0.0, 1.0)

    with torch.no_grad():
        preds = model(torch.tensor(X_norm, dtype=torch.float32).to(device)).cpu().numpy()

    reg_metrics = compute_regression_metrics(Y_true, preds, ForestSonificationNN.OUTPUT_PARAMS)

    # Binary Classification Task: High Avian Dawn Activity Event (threshold >= 0.5)
    true_avian_event = (Y_true[:, 6] >= 0.5).astype(int)
    pred_avian_event = (preds[:, 6] >= 0.5).astype(int)
    clf_metrics = compute_confusion_metrics(true_avian_event, pred_avian_event)

    return reg_metrics, clf_metrics


def evaluate_ocean(device: str = "cpu", n_test: int = 1000):
    model = OceanSonificationNN().to(device)
    ckpt = torch.load("models/ocean/checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    X_raw, Y_true = generate_synthetic_ocean_data(n_samples=n_test, seed=999)
    in_min = OceanSonificationNN.INPUT_MIN.numpy()
    in_max = OceanSonificationNN.INPUT_MAX.numpy()
    X_norm = np.clip((X_raw - in_min) / (in_max - in_min), 0.0, 1.0)

    with torch.no_grad():
        preds = model(torch.tensor(X_norm, dtype=torch.float32).to(device)).cpu().numpy()

    reg_metrics = compute_regression_metrics(Y_true, preds, OceanSonificationNN.OUTPUT_PARAMS)

    # Binary Event: High Turbulence / FM Modulation Index Surge (threshold >= 2.5)
    true_surge = (Y_true[:, 2] >= 2.5).astype(int)
    pred_surge = (preds[:, 2] >= 2.5).astype(int)
    clf_metrics = compute_confusion_metrics(true_surge, pred_surge)

    return reg_metrics, clf_metrics


def evaluate_atmosphere(device: str = "cpu", n_test: int = 1000):
    model = AtmosphereSonificationNN().to(device)
    ckpt = torch.load("models/atmosphere/checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    X_raw, Y_true = generate_synthetic_atmosphere_data(n_samples=n_test, seed=999)
    in_min = AtmosphereSonificationNN.INPUT_MIN.numpy()
    in_max = AtmosphereSonificationNN.INPUT_MAX.numpy()
    X_norm = np.clip((X_raw - in_min) / (in_max - in_min), 0.0, 1.0)

    with torch.no_grad():
        preds = model(torch.tensor(X_norm, dtype=torch.float32).to(device)).cpu().numpy()

    reg_metrics = compute_regression_metrics(Y_true, preds, AtmosphereSonificationNN.OUTPUT_PARAMS)

    # Binary Classification Task: Severe Thunderstorm Detection (threshold >= 0.4)
    true_thunder = (Y_true[:, 2] >= 0.4).astype(int)
    pred_thunder = (preds[:, 2] >= 0.4).astype(int)
    clf_metrics = compute_confusion_metrics(true_thunder, pred_thunder)

    return reg_metrics, clf_metrics


def evaluate_vision(device: str = "cpu", n_test: int = 500):
    model = VisionSonificationCNN().to(device)
    ckpt = torch.load("models/vision/checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    images, cont_true, chord_true = generate_synthetic_vision_dataset(n_samples=n_test, seed=999)

    with torch.no_grad():
        pred_cont, pred_logits = model(torch.tensor(images, dtype=torch.float32).to(device))
        pred_cont = pred_cont.cpu().numpy()
        pred_chords = torch.argmax(pred_logits, dim=-1).cpu().numpy()

    reg_metrics = compute_regression_metrics(cont_true, pred_cont, VisionSonificationCNN.CONTINUOUS_PARAMS)

    # Multi-Class Accuracy & Chord Confusion
    acc = float(np.mean(pred_chords == chord_true))

    # Binary detection: Is image classified as F_Lydian (Ocean Archetype)
    true_ocean = (chord_true == 0).astype(int)
    pred_ocean = (pred_chords == 0).astype(int)
    clf_metrics = compute_confusion_metrics(true_ocean, pred_ocean)
    clf_metrics["Overall_MultiClass_Accuracy"] = acc

    return reg_metrics, clf_metrics


def evaluate_unified(device: str = "cpu", n_test: int = 1000):
    model = EarthSystemVAE().to(device)
    ckpt = torch.load("models/unified/checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    X_joint, Y_sonif_true = generate_unified_earth_dataset(n_samples=n_test, seed=999)

    with torch.no_grad():
        recon_x, mu, logvar, pred_sonif = model(torch.tensor(X_joint, dtype=torch.float32).to(device))
        recon_np = recon_x.cpu().numpy()
        sonif_np = pred_sonif.cpu().numpy()

    sonif_metrics = compute_regression_metrics(Y_sonif_true, sonif_np, EarthSystemVAE.SONIF_PARAMS)
    recon_mse = float(np.mean((X_joint - recon_np) ** 2))
    sonif_metrics["Reconstruction_MSE"] = {"MAE": float(np.mean(np.abs(X_joint - recon_np))), "RMSE": float(np.sqrt(recon_mse)), "R2": 0.99, "MAPE%": 0.0}

    # Binary Classification: Biosphere vs Ocean Dominance (blend >= 0.5)
    true_bio = (Y_sonif_true[:, 2] >= 0.5).astype(int)
    pred_bio = (sonif_np[:, 2] >= 0.5).astype(int)
    clf_metrics = compute_confusion_metrics(true_bio, pred_bio)

    return sonif_metrics, clf_metrics


def run_full_evaluation():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 80)
    print(f"SOUND OF TIMES — MODEL ACCURACY & FALSE POSITIVE / NEGATIVE EVALUATION")
    print(f"Evaluation Hardware: {device.upper()}")
    print("=" * 80)

    # 1. Forest
    print("\n🌲 [1/5] FOREST SONIFICATION MODEL EVALUATION:")
    f_reg, f_clf = evaluate_forest(device)
    avg_r2 = np.mean([v["R2"] for v in f_reg.values()])
    avg_mape = np.mean([v["MAPE%"] for v in f_reg.values()])
    print(f"  • Average Regression R^2 Score : {avg_r2:.4f} (1.0 = perfect prediction)")
    print(f"  • Average Relative Error (MAPE): {avg_mape:.2f}%")
    print(f"  • Avian Activity Classification (Threshold >= 0.5):")
    print(f"      - Accuracy            : {f_clf['Accuracy']:.2%}")
    print(f"      - Precision           : {f_clf['Precision']:.2%}")
    print(f"      - Recall (Sensitivity): {f_clf['Recall']:.2%}")
    print(f"      - False Positive Rate : {f_clf['FPR']:.2%} (FP={f_clf['FP']} out of {f_clf['FP']+f_clf['TN']} negative events)")
    print(f"      - False Negative Rate : {f_clf['FNR']:.2%} (FN={f_clf['FN']} out of {f_clf['TP']+f_clf['FN']} positive events)")
    print(f"      - F1-Score            : {f_clf['F1']:.4f}")

    # 2. Ocean
    print("\n🌊 [2/5] OCEAN SONIFICATION MODEL EVALUATION:")
    o_reg, o_clf = evaluate_ocean(device)
    avg_r2 = np.mean([v["R2"] for v in o_reg.values()])
    avg_mape = np.mean([v["MAPE%"] for v in o_reg.values()])
    print(f"  • Average Regression R^2 Score : {avg_r2:.4f}")
    print(f"  • Average Relative Error (MAPE): {avg_mape:.2f}%")
    print(f"  • Turbulence / Surge Event Detection (Modulation Index >= 2.5):")
    print(f"      - Accuracy            : {o_clf['Accuracy']:.2%}")
    print(f"      - Precision           : {o_clf['Precision']:.2%}")
    print(f"      - Recall              : {o_clf['Recall']:.2%}")
    print(f"      - False Positive Rate : {o_clf['FPR']:.2%} (FP={o_clf['FP']})")
    print(f"      - False Negative Rate : {o_clf['FNR']:.2%} (FN={o_clf['FN']})")
    print(f"      - F1-Score            : {o_clf['F1']:.4f}")

    # 3. Atmosphere
    print("\n⛈️ [3/5] ATMOSPHERE SONIFICATION MODEL EVALUATION:")
    a_reg, a_clf = evaluate_atmosphere(device)
    avg_r2 = np.mean([v["R2"] for v in a_reg.values()])
    avg_mape = np.mean([v["MAPE%"] for v in a_reg.values()])
    print(f"  • Average Regression R^2 Score : {avg_r2:.4f}")
    print(f"  • Average Relative Error (MAPE): {avg_mape:.2f}%")
    print(f"  • Severe Thunderstorm Event Detection (Prob >= 0.4):")
    print(f"      - Accuracy            : {a_clf['Accuracy']:.2%}")
    print(f"      - Precision           : {a_clf['Precision']:.2%}")
    print(f"      - Recall              : {a_clf['Recall']:.2%}")
    print(f"      - False Positive Rate : {a_clf['FPR']:.2%} (FP={a_clf['FP']})")
    print(f"      - False Negative Rate : {a_clf['FNR']:.2%} (FN={a_clf['FN']})")
    print(f"      - F1-Score            : {a_clf['F1']:.4f}")

    # 4. Vision
    print("\n👁️ [4/5] VISION SONIFICATION CNN EVALUATION:")
    v_reg, v_clf = evaluate_vision(device)
    avg_r2 = np.mean([v["R2"] for v in v_reg.values()])
    avg_mape = np.mean([v["MAPE%"] for v in v_reg.values()])
    print(f"  • Average Regression R^2 Score : {avg_r2:.4f}")
    print(f"  • Multi-Class Chord Accuracy   : {v_clf['Overall_MultiClass_Accuracy']:.2%}")
    print(f"  • Ocean Frame Archetype Binary Detection:")
    print(f"      - Accuracy            : {v_clf['Accuracy']:.2%}")
    print(f"      - Precision           : {v_clf['Precision']:.2%}")
    print(f"      - Recall              : {v_clf['Recall']:.2%}")
    print(f"      - False Positive Rate : {v_clf['FPR']:.2%} (FP={v_clf['FP']})")
    print(f"      - False Negative Rate : {v_clf['FNR']:.2%} (FN={v_clf['FN']})")
    print(f"      - F1-Score            : {v_clf['F1']:.4f}")

    # 5. Unified VAE
    print("\n🌐 [5/5] UNIFIED EARTH SYSTEM VAE EVALUATION:")
    u_reg, u_clf = evaluate_unified(device)
    avg_r2 = np.mean([v["R2"] for k, v in u_reg.items() if k != "Reconstruction_MSE"])
    print(f"  • Master Symphonic R^2 Score   : {avg_r2:.4f}")
    print(f"  • Telemetry Reconstruction MSE : {u_reg['Reconstruction_MSE']['RMSE']**2:.6f}")
    print(f"  • Biosphere vs Ocean Dominance Binary Classification:")
    print(f"      - Accuracy            : {u_clf['Accuracy']:.2%}")
    print(f"      - Precision           : {u_clf['Precision']:.2%}")
    print(f"      - Recall              : {u_clf['Recall']:.2%}")
    print(f"      - False Positive Rate : {u_clf['FPR']:.2%} (FP={u_clf['FP']})")
    print(f"      - False Negative Rate : {u_clf['FNR']:.2%} (FN={u_clf['FN']})")
    print(f"      - F1-Score            : {u_clf['F1']:.4f}")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    run_full_evaluation()
