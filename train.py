"""Reproducible wine regression: run from any working directory."""
import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

ROOT = Path(__file__).resolve().parent


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def ranking_loss(pred, target, margin=0.5, pairs=256):
    if pairs < 1 or margin < 0:
        raise ValueError('pairs must be positive and margin non-negative')
    if pred.shape != target.shape:
        raise ValueError('Prediction and target shapes must match')
    n = len(target)
    if n < 2:
        return pred.sum() * 0
    i = torch.randint(n, (pairs,))
    j = (i + torch.randint(1, n, (pairs,))) % n
    sign = torch.sign(target[i] - target[j])
    # Same-label pairs contribute zero; retain original sampled-pair denominator.
    return (torch.relu(margin - sign * (pred[i] - pred[j])) * (sign != 0)).mean()


def fit_nn(x, y, xv, yv, weight, seed, epochs, patience, width=64, lr=0.003, margin=0.5):
    seed_all(seed)
    model = nn.Sequential(nn.Linear(x.shape[1], width), nn.ReLU(), nn.Linear(width, width // 2), nn.ReLU(), nn.Linear(width // 2, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best, state, stale, best_epoch = float('inf'), None, 0, 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        pred = model(x)
        mse = nn.functional.mse_loss(pred, y)
        loss = mse + weight * ranking_loss(pred, y, margin=margin)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            vmse = nn.functional.mse_loss(model(xv), yv).item()
        history.append({'epoch': epoch, 'train_mse': mse.item(), 'validation_mse': vmse})
        if vmse < best:
            best, state, stale, best_epoch = vmse, copy.deepcopy(model.state_dict()), 0, epoch
        else:
            stale += 1
        if stale >= patience:
            break
    model.load_state_dict(state)
    model.eval()
    return model, history, best_epoch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--patience', type=int, default=50)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    if min(args.epochs, args.patience) < 1:
        parser.error('epochs and patience must be positive')
    seed_all(args.seed)
    data = pd.read_csv(ROOT / 'data' / 'winequality-red.csv', sep=';')
    x = data.drop(columns='quality')
    y = data['quality'].to_numpy(dtype=np.float32)
    if not np.isfinite(x.to_numpy()).all() or not np.isfinite(y).all():
        raise ValueError('Non-finite input data')
    # Group identical feature vectors so duplicates never cross split boundaries.
    groups = x.groupby(list(x.columns), sort=False).ngroup().to_numpy()
    dev, test = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed).split(x, y, groups))
    it, iv = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=args.seed + 1).split(x.iloc[dev], y[dev], groups[dev]))
    train, val = dev[it], dev[iv]
    assert not (set(groups[train]) & set(groups[val]) or set(groups[train]) & set(groups[test]) or set(groups[val]) & set(groups[test]))
    scaler = StandardScaler().fit(x.iloc[train])
    xt, xv, xe = [scaler.transform(x.iloc[idx]).astype(np.float32) for idx in (train, val, test)]
    tensors = [torch.from_numpy(a) for a in (xt, y[train, None], xv, y[val, None])]
    args.output.mkdir(parents=True, exist_ok=True)
    models = {
        'mean_baseline': DummyRegressor().fit(xt, y[train]),
        'linear_regression': LinearRegression().fit(xt, y[train]),
    }
    histories, checkpoints = {}, {}
    for name, weight in [('nn_mse', 0.0), ('nn_ranking', 0.5)]:
        model, history, epoch = fit_nn(*tensors, weight, args.seed, args.epochs, args.patience)
        models[name] = model
        histories[name] = history
        checkpoints[name] = epoch
        torch.save({'state_dict': model.state_dict(), 'features': list(x.columns), 'scaler_mean': scaler.mean_.tolist(), 'scaler_scale': scaler.scale_.tolist(), 'best_epoch': epoch}, args.output / (name + '.pt'))
    metrics = {}
    for name, model in models.items():
        metrics[name] = {}
        for split, xx, yy in [('validation', xv, y[val]), ('test', xe, y[test])]:
            with torch.no_grad():
                pred = model(torch.from_numpy(xx)).numpy().ravel() if isinstance(model, nn.Module) else model.predict(xx)
            mse = mean_squared_error(yy, pred)
            metrics[name][split] = {'mse': float(mse), 'rmse': float(np.sqrt(mse)), 'mae': float(mean_absolute_error(yy, pred))}
    result = {'seed': args.seed, 'epochs_limit': args.epochs, 'patience': args.patience, 'split_sizes': {k: len(v) for k, v in [('train', train), ('validation', val), ('test', test)]}, 'best_epochs': checkpoints, 'metrics': metrics, 'note': 'Fixed architecture and ranking weight; no Optuna search in this baseline refactor. Test data is not used for early stopping.'}
    (args.output / 'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    (args.output / 'history.json').write_text(json.dumps(histories), encoding='utf-8')
    (args.output / 'split_indices.json').write_text(json.dumps({k: v.tolist() for k, v in [('train', train), ('validation', val), ('test', test)]}), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
