# Wine Quality Prediction

Author: [@phialafei-commits](https://github.com/phialafei-commits)

## Project Overview
Predict red wine quality from physicochemical measurements and compare simple regression baselines with neural networks, including an auxiliary pairwise ranking objective. This project emphasizes transparent comparisons, reproducible experiments, and reporting negative results.

## Dataset
The UCI Wine Quality red subset contains 1,599 observations, 11 input features, and the ordered target `quality` (observed scores 3–8). The features are fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, and alcohol. This project treats quality as a continuous regression target; predictions are not rounded or clipped.

Source: https://archive.ics.uci.edu/dataset/186/wine+quality
DOI: https://doi.org/10.24432/C56S3T

The data have no missing values. There are 240 additional duplicate records. Duplicates are retained but identical feature vectors are assigned to the same split. No outliers are removed and no imputation is applied.

## Methodology
`GroupShuffleSplit` assigns approximately 60%/20%/20% of feature-vector groups to training, validation, and test sets. The saved split contains 956/321/322 rows. This is not stratified splitting. Seeds 42 and 43 control the two split stages. `StandardScaler` is fitted on training rows only. Python, NumPy, PyTorch, and the Optuna sampler use fixed seeds; execution is CPU-only.

## Models
- **Dummy Regressor:** predicts the training target mean.
- **Linear Regression:** scikit-learn ordinary least squares with an intercept.
- **Neural Network:** 11→64→32→1, ReLU, no Dropout, full-batch Adam, learning rate 0.003, MSE objective.
- **Neural Network with Pairwise Ranking Loss:** the same architecture with `MSE + 0.5 * ranking_loss`. Each epoch samples 256 distinct-index pairs, margin 0.5. Equal-label pairs contribute zero; the mean denominator includes all sampled pairs.
- **Early stopping:** maximum 500 epochs, patience 50 on validation MSE; restore the best weights rather than the last weights.
- **Optuna Optimization:** two separate 20-trial studies. Search first-layer width in {32,64,128}, second-layer width at half that value, and learning rate in [1e-4,1e-2] logarithmically. The ranking study additionally searches margin and ranking weight in [0.1,1.0]. The TPE sampler and model initialization use seed 42.

## Experimental Results
### Current fixed-parameter experiment
| Model | Validation MSE | Test MSE | Test RMSE | Test MAE |
|---|---:|---:|---:|---:|
| Dummy | 0.592116 | 0.684798 | 0.827525 | 0.692793 |
| Linear Regression | **0.415337** | **0.413775** | **0.643254** | **0.500013** |
| Neural Network, MSE | 0.454581 | 0.415649 | 0.644709 | 0.507911 |
| Neural Network, MSE + Ranking | 0.450777 | 0.426405 | 0.652997 | 0.514249 |

### Optuna-selected validation results
| Objective | Validation MSE | Width | Learning rate | Ranking weight | Margin | Best epoch |
|---|---:|---:|---:|---:|---:|---:|
| MSE | 0.427607 | 32 | 0.008960829 | 0 | — | 318 |
| MSE + Ranking | 0.421846 | 32 | 0.009098077 | 0.3032520 | 0.9476754 | 427 |

These are selected validation scores, **not test scores**. Tuned networks were subsequently evaluated using saved weights in the supplementary audit described below. Both best trials were retrained and checked against their recorded validation scores. Validation selection is optimistic, and the search spaces differ; this is not a controlled causal test of ranking loss.

### Supplementary post-hoc evaluation — final packaging audit
The following six-decimal results were supplied from Mimi's independent final packaging audit. Saved Optuna-best weights were used for additional forward evaluation on the existing test split, without retraining or selecting hyperparameters on the test set. These are supplementary post-hoc results, not preplanned results from the original experiment report. The test set had already been used for fixed-parameter model comparison and is not a never-inspected blind holdout. The audit values are reported separately and do not overwrite the original metrics.json or validation search records.

| Model | Test MSE |
|---|---:|
| Linear Regression | 0.413775 |
| Fixed-parameter NN | 0.415649 |
| Fixed-parameter Ranking NN | 0.426405 |
| Optuna MSE NN | 0.403133 |
| Optuna Ranking NN | 0.408878 |

The tuned networks have lower MSE on this particular split, but this does not establish general superiority over linear regression. No multi-seed, cross-validation, or cross-platform confirmation is available. Ranking loss does not outperform the tuned MSE-only network in this supplementary comparison.

### Earlier experiment (not directly comparable)
An earlier notebook recorded validation MSE 0.4112 for linear regression and 0.8104 for an Optuna-selected network using a different, ungrouped 70/30 split and a 100-epoch training budget. The network value refers to the best search trial, not the subsequent independently retrained model. These archived values are context only, are not reproduced by the current commands, and must not be mixed with current test results. The historical notebook is not distributed.

![Baseline results](results/baseline_results.png)
![Search results](results/tuning_results.png)

The baseline validation plot limits the y-axis to 0–2; early values exceed that range. Complete curves are in JSON. Training MSE is recorded before an optimizer update, validation MSE afterwards; total and ranking losses are not logged separately.

## Key Findings
Linear regression has the best fixed-parameter test results. Ranking loss did not improve the fixed-parameter test result. The tuned ranking model improves on the tuned MSE model on validation, but not on linear regression. Small sample size, concentration around scores 5–6, and model complexity are plausible explanations, not proven mechanisms. Continued training improvement without validation improvement indicates some overfitting. No multi-seed significance or cross-validation study has been completed.

## Project Structure
```text
wine-quality-prediction/
  README.md
  requirements.txt
  .gitignore
  train.py
  tune.py
  plot_results.py
  test_training.py
  data/winequality-red.csv
  results/
    metrics.json
    history.json
    split_indices.json
    nn_mse.pt
    nn_ranking.pt
    baseline_results.png
    tuning_results.png
    tuning/  # Trial records, selected parameters, histories, weights
```
The flat layout deliberately preserves the tested imports and file references. No notebook is required to run the project.

## Installation and Usage
Python 3.13 on Windows has been validated. From the project directory:
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe test_training.py
.venv\Scripts\python.exe train.py
.venv\Scripts\python.exe tune.py --trials 20
.venv\Scripts\python.exe plot_results.py
```
On macOS/Linux, use `.venv/bin/python` instead; these platforms have not been tested. Running these commands overwrites corresponding result files. Preserve existing results before rerunning. `tune.py` requires the split indices produced by `train.py`. Although `train.py` supports `--output`, tuning and plotting currently expect the default `results/` directory.

## Reproducibility
Five synthetic-data tests cover ranking direction, equal labels, single-sample input, invalid arguments, repeatability, and best-weight restoration. A previous clean virtual environment run reproduced metrics, complete baseline histories, split indices, and tuning summary exactly on the same machine. This does not establish cross-platform equivalence. The requirements file specifies supported ranges, not a frozen environment. No new training was performed when assembling this distribution.

Checkpoint files contain network state dictionaries and standardization parameters; tuned checkpoints also store chosen hyperparameters. Network construction remains in `train.py`. Load only trusted PyTorch files. Linear regression is not serialized and there is no standalone prediction CLI. The test set was viewed during baseline development; do not describe it as a never-inspected blind holdout. Future tuning must not use test outcomes to select parameters.

## License and References
**Data:** Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). *Wine Quality* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C56S3T. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The red subset is redistributed unchanged; the white subset is not included.

**Code:** [MIT License](LICENSE), Copyright (c) 2026 phialafei-commits. The MIT license covers project code; the UCI dataset remains separately licensed under CC BY 4.0.
