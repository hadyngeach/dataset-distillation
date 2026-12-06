# Cross-architecture dataset distillation

Experiments with data distillation.

Install the dependencies and package in your Python environment:

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

Run experiments from the repository root:

```bash
python -m cross_arch_distillation.run dm --images-per-class 10 --seed 42
python -m cross_arch_distillation.run gm --images-per-class 10 --seed 42
python -m cross_arch_distillation.run dd2018 --steps 10 --seed 42
```

Use `python -m cross_arch_distillation.run dm --help` to see the options for DM,
or replace `dm` with another method.

To distil with ConvNet and evaluate with AlexCifarNet:

```bash
python -m cross_arch_distillation.run dm \
  --model convnet --eval-model alex_cifar_net
```

Evaluation uses the same architecture as distillation unless `--eval-model` is
set. DM requires ConvNet for distillation; GM and the 2018 method support either
architecture.

CIFAR-10 is downloaded to `data/` if needed. Each experiment gets a folder under
`runs/` containing its arguments, log, CSV metrics, images, and tensors. You can
choose a new folder with `--output-dir runs/my_experiment`.

Combine the final results into a CSV, with one row per completed run:

```bash
python scripts/summarize_runs.py --runs runs --output summary.csv
```

The current code is in `src/cross_arch_distillation/`. Earlier scripts and
results are kept in `legacy/`.
