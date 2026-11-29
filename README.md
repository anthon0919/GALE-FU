# GALE-FU

Code and checkpoints for *Federated Unlearning in Trusted Data Spaces: Governing High-Fidelity Information Access across the Unlearning Lifecycle*.

## Check the published tables

From the repository root, use Python to print the ten archived No Action attack success rates (ASRs) and recalculate the No Action and FedAU rows in Tables 1 and 2. These commands require only the standard library.

```sh
python verify_no_action.py
python verify_baseline_tables.py --archive-only
```

## Experimental environment

The server used Linux, an RTX 3090, Python 3.9.13, CUDA 12.1 and cuDNN 8.9.2.

Download the Python versions of CIFAR-10 and CIFAR-100 from the CIFAR website and the two checkpoint archives from the GitHub Release. Place all four archives in the repository root. [CIFAR downloads](https://www.cs.toronto.edu/~kriz/cifar.html)

- `default20-reference-models.tar` contains the original federated model (`M1.pt`) and the retained-only retraining reference (`M0.pt`) for each request.
- `default20-fedau100-models.tar` contains the FedAU model after 100 training rounds (`prepared.pt`) and its post-fusion model (`endpoint.pt`) for each request.

```sh
python -m pip install numpy==1.24.4
python -m pip install torch==2.2.1 torchvision==0.17.1 --index-url https://download.pytorch.org/whl/cu121
mkdir -p data
tar -xzf cifar-10-python.tar.gz -C data
tar -xzf cifar-100-python.tar.gz -C data
tar -xf default20-reference-models.tar
tar -xf default20-fedau100-models.tar
```

## Remeasure No Action and FedAU

```sh
python -u verify_baseline_tables.py --device cuda:0 --output outputs/baselines.csv
```

The run evaluates 20 requests. `outputs/baselines.csv` contains the per-request metrics. `outputs/baselines-r25.csv` compares retained accuracy before and after FedAU fusion.

## Run GALE-FU

This example runs the first of the five CIFAR-10 Controlled requests in Table 2 (random seed 733, departing owner 8). Use a fresh output directory.

```sh
python -u run.py --task gale_formal_controlled_cifar10_s733_t8 --data-root . --checkpoints checkpoints/baselines/gale_formal_controlled_cifar10_s733_t8 --device cuda:0 --output outputs/seed733
```

The final model is saved as `unlearned.pt`. In `result.json`, `metrics.GALE.trigger_asr` gives the final ASR. The server measured 7.29% for this request.

The FedOSD loss is used under its [MIT license](licenses/FedOSD-MIT.txt).
