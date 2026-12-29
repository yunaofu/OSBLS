# OSBLS

MATLAB implementation of *Orthogonal Semi-Supervised Broad Learning System with Emotion Label Regulation for Cross-Session EEG Emotion Recognition*.

OSBLS learns an orthogonal projection and refines emotion labels jointly using labeled and unlabeled EEG samples from different recording sessions.

## Quick start

The examples were tested with MATLAB R2024b, Deep Learning Toolbox (`mapminmax`, `tansig`), and Statistics and Machine Learning Toolbox (`zscore`).

Run the following commands from the repository root in MATLAB. Skip `cd OSBLS` if your current folder already contains `main.m`. The script clears the current workspace.

```matlab
cd OSBLS
main
```

The default run prints `Subject 1: BEST_ACC = 0.8601`.

## SEED-IV examples

The two files in `OSBLS/data/` contain 310 differential entropy features per sample. For each subject, OSBLS uses 851 labeled samples from session 1 and 822 unlabeled samples from session 3. The script compares predictions with the session 3 labels and reports the highest accuracy across iterations and parameter settings as `BEST_ACC`.

To reproduce subject 15, change `for k = 1` to `for k = 15` in `main.m`, apply the settings below, and run `main` again.

| Setting | Subject 1 (default) | Subject 15 |
| --- | ---: | ---: |
| `opts.N1` | 13 | 11 |
| `opts.Ng` | 12 | 11 |
| `opts.N2` | 150 | 140 |
| `opts.pretreatMode` | 4 | 1 |
| `opts.seed` | 416 | 542 |
| `opts.alphaLib` | 0.5 | 2 |
| `opts.lambdaLib` | 1 | 2 |
| **BEST_ACC** | **86.01%** | **95.38%** |

Both runs use `opts.s = 0.8`, `opts.c = 4`, `opts.maxIter = 30`, and `opts.betaLib = 0.25`.

## Acknowledgment

`GPI.m` implements the [generalized power iteration method](https://doi.org/10.1007/s11432-016-9021-9) by Feiping Nie, Rui Zhang, and Xuelong Li (2017).
