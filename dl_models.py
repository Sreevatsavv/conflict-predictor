"""
dl_models.py — Shared Deep Learning model classes.
Must be importable by both phase2_model2.py (training) and
phase3_api_dashboard.py (inference) so joblib can unpickle the wrapper.
"""

import numpy as np
import torch
import torch.nn as nn


class ConflictMLP(nn.Module):
    """Feedforward Deep Neural Network for conflict binary classification."""
    def __init__(self, input_dim, hidden_dims, dropout=0.3):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class TorchClassifierWrapper:
    """
    Wraps a PyTorch ConflictMLP to expose sklearn-style .predict() /
    .predict_proba() / .score() so the existing Streamlit dashboard
    (phase3_api_dashboard.py) works without any interface changes.
    """
    def __init__(self, model, threshold=0.5):
        self.model = model
        self.threshold = threshold
        self.model.eval()

    def predict_proba(self, X):
        X_np = np.array(X, dtype=np.float32)
        X_t = torch.tensor(X_np)
        with torch.no_grad():
            probs = self.model(X_t).squeeze().numpy()
        if probs.ndim == 0:
            probs = np.array([float(probs)])
        return np.column_stack([1.0 - probs, probs])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.array(y)))
