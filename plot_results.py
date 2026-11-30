"""Plot saved results without retraining or selecting on test data."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train import ROOT

out = ROOT / 'results'
metrics = json.loads((out / 'metrics.json').read_text())['metrics']
history = json.loads((out / 'history.json').read_text())
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for name, rows in history.items():
    axes[0].plot([r['epoch'] for r in rows], [r['validation_mse'] for r in rows], label=name)
axes[0].set(title='Fixed-parameter validation curves', xlabel='Epoch', ylabel='MSE', ylim=(0, 2))
axes[0].legend()
names = list(metrics)
axes[1].bar(names, [metrics[n]['test']['mse'] for n in names])
axes[1].tick_params(axis='x', rotation=20)
axes[1].set(title='Fixed-parameter test comparison', ylabel='MSE')
fig.tight_layout()
fig.savefig(out / 'baseline_results.png', dpi=160)
plt.close(fig)
tuning = out / 'tuning/summary.json'
if tuning.exists():
    fig, ax = plt.subplots(figsize=(7, 4))
    for name in ['mse', 'ranking']:
        rows = json.loads((out / 'tuning' / (name + '_trials.json')).read_text())
        best = float('inf')
        values = []
        for row in rows:
            best = min(best, row['value'])
            values.append(best)
        ax.plot(range(1, len(values) + 1), values, marker='.', label=name)
    ax.set(title='Optuna: best validation MSE (not test scores)', xlabel='Trial', ylabel='Validation MSE')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'tuning_results.png', dpi=160)
