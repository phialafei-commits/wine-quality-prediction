"""Validation-only Optuna searches; never evaluate held-out test labels."""
import json
import argparse
import torch
import pandas as pd
import numpy as np
import optuna
from sklearn.preprocessing import StandardScaler
from train import ROOT, fit_nn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trials', type=int, default=20)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('trials must be positive')
    split = json.loads((ROOT / 'results/split_indices.json').read_text())
    data = pd.read_csv(ROOT / 'data/winequality-red.csv', sep=';')
    train, val = split['train'], split['validation']
    x = data.drop(columns='quality')
    scaler = StandardScaler().fit(x.iloc[train])
    tensors = [torch.tensor(scaler.transform(x.iloc[train]), dtype=torch.float32),
               torch.tensor(data.quality.iloc[train].to_numpy(), dtype=torch.float32).reshape(-1, 1),
               torch.tensor(scaler.transform(x.iloc[val]), dtype=torch.float32),
               torch.tensor(data.quality.iloc[val].to_numpy(), dtype=torch.float32).reshape(-1, 1)]
    out = ROOT / 'results/tuning'
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for variant in ['mse', 'ranking']:
        def objective(trial):
            width = trial.suggest_categorical('width', [32, 64, 128])
            lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
            weight = trial.suggest_float('weight', 0.1, 1.0) if variant == 'ranking' else 0.0
            margin = trial.suggest_float('margin', 0.1, 1.0) if variant == 'ranking' else 0.5
            model, history, epoch = fit_nn(*tensors, weight, 42, 500, 50, width=width, lr=lr, margin=margin)
            trial.set_user_attr('best_epoch', epoch)
            return min(h['validation_mse'] for h in history)
        study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=args.trials)
        params = study.best_params
        model, history, epoch = fit_nn(*tensors, params.get('weight', 0.0), 42, 500, 50,
                                       width=params['width'], lr=params['lr'], margin=params.get('margin', 0.5))
        with torch.no_grad():
            score = torch.nn.functional.mse_loss(model(tensors[2]), tensors[3]).item()
        if not np.isclose(score, study.best_value, atol=1e-7, rtol=0):
            raise RuntimeError('Best-trial reproduction failed')
        torch.save({'state_dict': model.state_dict(), 'params': params, 'features': list(x.columns),
                    'scaler_mean': scaler.mean_.tolist(), 'scaler_scale': scaler.scale_.tolist(), 'best_epoch': epoch}, out / (variant + '.pt'))
        (out / (variant + '_history.json')).write_text(json.dumps(history), encoding='utf-8')
        trials = [{'number': t.number, 'value': t.value, 'params': t.params, 'best_epoch': t.user_attrs.get('best_epoch')} for t in study.trials]
        (out / (variant + '_trials.json')).write_text(json.dumps(trials, indent=2), encoding='utf-8')
        summary[variant] = {'validation_mse': score, 'params': params, 'best_epoch': epoch, 'trials': args.trials}
    summary['evaluation_note'] = 'Validation-only exploration; test not evaluated. Validation scores are optimistically selected and are not generalization estimates.'
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
