# Long-History Experiment 2 (`J <= 60`, `cont-137`)

Independent long-context extension of Phase I Experiment 2 (`max_len = 360`, `J ∈ {0, 1, 4, 8, 16, 32, 48, 60}`), reusing the exact Round B optimization recipe (`12,000` steps, `batch = 256`, `peak_lr = 3.5e-4`, `warmup = 500`, `plateau = 0.65`, `clip = 2.0`, `weight_decay = 0.01`, 6 layers / width 256 / 8 heads, `input.weight *= 3`, `4,835,841` parameters) without modifying any Phase I files.

## Included Files

- `train_eval_longJ.py` — Training and `J = 0..60` evaluation script for `cont` (`2×60°` gaps) and `bank` (4-angle discrete bank).
- `eval_and_plot_longJ_137.py` — Standalone evaluation and EN/ZH plotting script for `cont-137`.
- `artifacts/cont-137/last.pt` — Trained checkpoint (`cont`, seed `137`, 12,000 steps).
- `artifacts/cont-137/progress.json` — Validation trajectory (`J = 8` and `J = 60` every 1,000 steps).
- `results/cont137_longJ_summary.json` — Evaluated `id_mse`, `ood_mse`, `k4_45`, and `s135` metrics across `J = 0..60`.
- `device_time.jsonl` — Training wall-clock record (`1252.4 s` on RTX 5060 Laptop GPU).
- `../rerun_outputs/实验2_长历史_seed137/{中文版,英文版}/` — Exported 300 DPI PNG + vector PDF combined figures and standalone panels A–D.

## Reproducibility

Dependencies: Python 3.10+, `torch`, `numpy`, `scipy`, `matplotlib`, and `experiments_phase1/src/{task.py,stats_core.py}` from this repository.

```bash
# 1. Re-run evaluation from the included cont-137 checkpoint and regenerate all figures
python -B experiments_longJ/eval_and_plot_longJ_137.py --force-eval

# 2. Regenerate figures directly from results/cont137_longJ_summary.json (CPU-only)
python -B experiments_longJ/eval_and_plot_longJ_137.py

# 3. Retrain cont-137 from scratch (move or delete artifacts/cont-137/ first)
python -B -u experiments_longJ/train_eval_longJ.py --mode train --envs cont --seeds 137 --micro 64

# 4. Continue training remaining seeds (cont-419/827, bank-137/419/827) and run full 6-model eval
python -B -u experiments_longJ/train_eval_longJ.py --mode all --micro 64
```
