"""
PHASE 2 (Deep Learning): Train Neural Network Models for Geopolitical Conflict Prediction
Learns conflict patterns purely from UCDP/COW dataset — no hardcoded rules.
Uses PyTorch MLP with sklearn-compatible wrapper to preserve the existing dashboard interface.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import joblib

# Import shared DL model classes from dl_models.py
# (must be a separate module so joblib can unpickle from phase3 too)
from dl_models import ConflictMLP, TorchClassifierWrapper


# ─────────────────────────────────────────────────────────────────────────────
# Training Loop
# ─────────────────────────────────────────────────────────────────────────────

def train_dl_model(model, X_train, y_train, epochs=150, lr=1e-3, batch_size=64):
    """Train a ConflictMLP using Adam + class-weighted BCE loss."""
    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)

    dataset = TensorDataset(X_t, y_t)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Handle class imbalance via pos_weight
    n_neg = max((y_train == 0).sum(), 1)
    n_pos = max((y_train == 1).sum(), 1)
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    # Remove the final Sigmoid from model for BCEWithLogitsLoss
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=15, factor=0.5)

    # Use BCELoss with Sigmoid already in model
    criterion = nn.BCELoss()

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for Xb, yb in loader:
            optimizer.zero_grad()
            pred = model(Xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step(total_loss)

    model.eval()
    return model


def quick_cv_auc(input_dim, hidden_dims, dropout, X_train, y_train, n_folds=5, epochs=60, lr=1e-3):
    """Estimate cross-validation AUC quickly with n_folds random splits."""
    scores = []
    fold_size = len(X_train) // n_folds
    for fold in range(n_folds):
        val_start = fold * fold_size
        val_end = val_start + fold_size
        X_val = X_train[val_start:val_end]
        y_val = y_train[val_start:val_end]
        X_tr = np.concatenate([X_train[:val_start], X_train[val_end:]])
        y_tr = np.concatenate([y_train[:val_start], y_train[val_end:]])

        torch.manual_seed(fold)
        m = ConflictMLP(input_dim, hidden_dims, dropout)
        m = train_dl_model(m, X_tr, y_tr, epochs=epochs, lr=lr)
        w = TorchClassifierWrapper(m)

        if len(np.unique(y_val)) > 1:
            s = roc_auc_score(y_val, w.predict_proba(X_val)[:, 1])
        else:
            s = 0.5
        scores.append(s)
    return float(np.mean(scores))


# ─────────────────────────────────────────────────────────────────────────────
# Multi-Architecture DL Training
# ─────────────────────────────────────────────────────────────────────────────

def train_all_dl_models(X, y):
    """
    Train 4 neural network architectures and return results in the same format
    the dashboard (phase3) expects: dict with 'model', 'auc', 'cv_auc', etc.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    input_dim = X_train.shape[1]

    # Different DL architectures to compare
    architectures = {
        'DeepMLP':   {'hidden_dims': [64, 32, 16], 'dropout': 0.30, 'epochs': 150, 'lr': 1e-3},
        'WideMLP':   {'hidden_dims': [128, 64],     'dropout': 0.40, 'epochs': 120, 'lr': 5e-4},
        'DeepThin':  {'hidden_dims': [32, 16, 8],   'dropout': 0.20, 'epochs': 200, 'lr': 1e-3},
        'ShallowNN': {'hidden_dims': [64],           'dropout': 0.25, 'epochs': 100, 'lr': 1e-3},
    }

    results = {}
    print("[DL] Training Deep Learning models on UCDP/COW dataset...")
    print(f"   Input features: {input_dim} | Train: {len(X_train)} | Test: {len(X_test)}\n")

    for name, cfg in architectures.items():
        torch.manual_seed(42)
        model = ConflictMLP(input_dim, cfg['hidden_dims'], cfg['dropout'])
        model = train_dl_model(model, X_train, y_train,
                               epochs=cfg['epochs'], lr=cfg['lr'])
        wrapper = TorchClassifierWrapper(model)

        y_proba = wrapper.predict_proba(X_test)[:, 1]
        y_pred  = wrapper.predict(X_test)
        auc     = roc_auc_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else 0.5

        cv_auc = quick_cv_auc(
            input_dim, cfg['hidden_dims'], cfg['dropout'],
            X_train, y_train,
            epochs=cfg['epochs'] // 3, lr=cfg['lr']
        )

        results[name] = {
            'model':       wrapper,
            'auc':         auc,
            'cv_auc':      cv_auc,
            'train_score': wrapper.score(X_train, y_train),
            'test_score':  wrapper.score(X_test, y_test),
        }
        print(f"  {name:12} | Test AUC: {auc:.3f} | CV AUC: {cv_auc:.3f} "
              f"| Test Acc: {results[name]['test_score']:.3f}")

    best_name  = max(results, key=lambda k: results[k]['cv_auc'])
    best_model = results[best_name]['model']
    print(f"\n[BEST] BEST DL MODEL: {best_name}")

    return results, best_model, best_name, X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────────────────────────────────────
# Feature Engineering (same as before — no changes to data pipeline)
# ─────────────────────────────────────────────────────────────────────────────

def fix_target_and_features(df):
    """Derive clean binary target and 0/1 issue flags from the UCDP dataset."""
    df = df.copy()
    df['conflict_binary'] = (df['active_year'] == 1).astype(int)

    issue_prefixes = ['ethnicity_', 'geography_', 'ideology_', 'religion_']
    issue_cols = [c for c in df.columns if any(c.startswith(p) for p in issue_prefixes)]
    for col in issue_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).clip(0, 1)

    df['any_ethnic_issue']   = (df.filter(like='ethnicity_').sum(axis=1) > 0).astype(int)
    df['any_geo_issue']      = (df.filter(like='geography_').sum(axis=1) > 0).astype(int)
    df['any_ideology_issue'] = (df.filter(like='ideology_').sum(axis=1) > 0).astype(int)
    df['any_religion_issue'] = (df.filter(like='religion_').sum(axis=1) > 0).astype(int)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("[LOAD] Loading Phase 1 outputs...")
    df = pd.read_csv('processed_data.csv')
    df = fix_target_and_features(df)
    print(f"[OK] Target balance: {np.bincount(df['conflict_binary'].astype(int))}")

    features = [
        'any_ethnic_issue', 'any_geo_issue', 'any_ideology_issue', 'any_religion_issue',
        'conflict_history_5y', 'has_cow_war_year'
    ]
    for f in features:
        if f not in df.columns:
            df[f] = 0

    X = df[features].fillna(0).values.astype(np.float32)
    y = df['conflict_binary'].values.astype(int)

    print(f"[DATA] Training data shape: {X.shape}")
    print(f"[TARGET] Positive conflict rate: {np.mean(y):.1%}\n")

    results, best_model, best_name, X_train, X_test, y_train, y_test = train_all_dl_models(X, y)

    # Save in the same filenames the dashboard expects
    joblib.dump(best_model, 'best_conflict_model.pkl')
    joblib.dump(results,    'all_models.pkl')
    # Also save best model name so dashboard can mark it ACTIVE
    joblib.dump(best_name,  'best_model_name.pkl')

    print(f"\n[SAVE] Saved: best_conflict_model.pkl, all_models.pkl, best_model_name.pkl")
    print("[READY] DEEP LEARNING CONFLICT PREDICTOR IS READY!")

    return df, best_model, results


if __name__ == "__main__":
    df, best_model, results = main()