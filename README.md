# Context-Aware Variational Autoencoder (CxVAE)

Group-instance disentanglement learns separate representations for what a group of observations has in common (the **group variable** `u`) and what is specific to each observation (the **instance variables** `v_k`). Existing methods (ML-VAE, GVAE, GVAE-AD) infer each instance variable from its observation alone:

```
q(u, v | x) = q(u | x_1..x_K) · ∏_k q(v_k | x_k)
```

That fails when the data is **group-confounded**, meaning a single observation isn't enough to infer its instance variable without knowing the group. The CxVAE makes the instance encoder conditional on the inferred group variable:

```
q(u, v | x) = q(u | x_1..x_K) · ∏_k q(v_k | x_k, u)
```

The change is small: the group code is concatenated to each observation's embedding inside the instance encoder (`InstEncoder` in [`src/networks.py`](src/networks.py)). But it lets the model pool a weak signal across many partial observations of the same group, without that signal leaking into the instance variables.

## The exam-scores problem

Each group is a student and each instance is a test the student took. Scores follow the "varying intercept, varying slope" mixed model of Gelman & Hill (2006):

```
score_ij = 2·α_i − (β_i² + 1)·δ_j + ε,    α, β, δ ~ N(0, 1),  ε ~ N(0, 0.1²)
```

The group variable is the student's aptitude `u = (α, β)`; the instance variable is the test difficulty `v = δ`. A score of 0.5 means an easy test for a weak student or a hard test for a strong one. You can only infer the difficulty if you know the student.

A second parameter, γ (`xy_ratio`), controls how strong the confounding is. At γ = 0 each factor gets its own score component and there is no confounding; at γ = 1 the problem is fully confounded. See [`utils/toy_data.py`](utils/toy_data.py).

The decoder is fixed to the true generative function, so the models differ only in their encoders.

## Experiments

| Experiment | Question |
| --- | --- |
| `ours_vs_theirs` | Does the CxVAE beat ML-VAE, GVAE and GVAE-AD on held-out students? |
| `xy_ratio` | Does the CxVAE's advantage grow with the strength of confounding γ? |
| `sub_ablation` | What happens when each component of the full model is swapped out? |
| `ablation` | All combinations of group pooling × conditioning × regulariser |
| `hyper_param` | Sensitivity of the default baseline to data size, batch size and learning rate |
| `just_one` | A single model, as a quick check |

Metrics, all on students never seen during training:

- **`rec_error`**: MSE of reconstructing a student's scores from their own latents (lower is better).
- **`trans_error`**: translation, or multiple imputation. The model predicts the scores student B would get on student A's tests by combining A's test variables with B's group variable (lower is better).
- **`u_error`**: how badly a probe predicts the true student factors (α, β²) from `u`, normalised so 1 means no information (lower is better).
- **`v_error`**: the same probe trained on the student's set of test variables `{v_k}` instead. A low value means student information has leaked into the instance variables (higher is better).
- **`disent_gap`**: `v_error − u_error` (higher is better).

## Setup

Python 3.10–3.13 and [Poetry](https://python-poetry.org/docs/#installation).

```bash
poetry install
poetry run pytest
```

The networks are tiny, so the experiments run fastest on CPU with one run per core (the default). The PyPI build of PyTorch on Windows is CPU-only. For GPU, add the matching CUDA wheel index as a Poetry source ([pytorch.org](https://pytorch.org/get-started/locally/)), then pass `--device cuda` with a small `--n_jobs`.

## Running

```bash
poetry run python -m utils.toy_data                             # plot the data
poetry run python -m src.experiments --exp_name ours_vs_theirs  # main comparison
poetry run python -m src.experiments --exp_name xy_ratio        # confounding strength
poetry run python -m src.experiments --exp_name ours_vs_theirs --seeds "[1,2,3,4,5,6,7,8,9,10]"
poetry run python -m src.experiments --exp_name ours_vs_theirs --training False  # re-summarise
poetry run python -m src.train --inst_cond True --num_epochs 8  # one model
```

Each experiment writes to `results/<exp_name>/`:

- `runs/*.csv`: per-epoch metrics, one file per run.
- `final_results.csv`: mean, standard deviation and 95% CI across seeds, averaged over the last 10 epochs.
- `results.png` or `xy_ratio.png`: summary figures.
- `figures/*_trans.png`: an example translation per run.

## Code structure

```
src/
  networks.py     Encoder, GroupEncoder, InstEncoder (CxVAE), Decoder, DecoderGiven
  model.py        Model: every variant via group_acc / inst_cond / reg
  loss_funcs.py   ELBO and adversarial losses
  latent_pred.py  probes for the disentanglement metrics
  train.py        train and evaluate one run
  experiments.py  named experiments, run in parallel with joblib
utils/
  toy_data.py     exam-scores data generator
  helpers.py      evaluation helpers
  results.py      summarise runs across seeds
  plots.py        figures
tests/            pytest suite
```

Model variants (`group_acc`, `inst_cond`, `reg`):

| Name | Group pooling | Instance encoder | Regulariser |
| --- | --- | --- | --- |
| **CxVAE** | deep set (`None`) | conditional on `u` | none |
| ML-VAE (Bouchacourt et al., 2018) | product of Gaussians (`"mul"`) | unconditional | none |
| GVAE (Hosoya, 2019) | averaging (`"med"`) | unconditional | none |
| GVAE-AD (Németh, 2020) | averaging (`"med"`) | unconditional | adversarial (`"nemeth"`) |

## References

- D. A. Iliescu, D. J. Wischik. *Group Disentanglement Under Conditional Shift.* ICLR 2024 Workshop on Data-centric Machine Learning Research.
- D. A. Iliescu. *Deep Learning for Grouped Data.* PhD thesis, University of Cambridge, 2025. [Repository](https://www.repository.cam.ac.uk/items/95794bd7-6e58-4c85-8f0e-5c85d5ab7fe0)
- A. Gelman, J. Hill. *Data Analysis Using Regression and Multilevel/Hierarchical Models.* 2006.

## License

MIT
