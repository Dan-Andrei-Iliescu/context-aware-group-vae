import math
import os

from src.experiments import EXPERIMENTS, conditions
from src.train import train
from utils.results import results


def test_train_and_summarise(tmp_path):
    out = str(tmp_path)
    for inst_cond in (True, False):
        metrics = train(
            inst_cond=inst_cond,
            group_acc=None if inst_cond else "med",
            num_train_batches=4,
            num_test_batches=2,
            batch_size=8,
            num_epochs=2,
            result_path=out,
            verbose=False,
        )
        assert all(math.isfinite(v) for v in metrics.values())
    assert len(os.listdir(os.path.join(out, "runs"))) == 2

    summary = results(result_dir=out, num_eval_epochs=1)
    assert set(summary["label"]) == {"CxVAE", "GVAE"}
    assert os.path.exists(os.path.join(out, "final_results.csv"))
    assert os.path.exists(os.path.join(out, "results.png"))


def test_experiment_sizes():
    seeds = [1, 2]
    expected = {
        "ours_vs_theirs": 4,
        "xy_ratio": 18,
        "sub_ablation": 6,
        "ablation": 18,
        "hyper_param": 27,
        "just_one": 1,
    }
    for name in EXPERIMENTS:
        conds = conditions(name, seeds)
        assert len(conds) == expected[name] * len(seeds), name
        assert len({tuple(sorted(c.items(), key=str)) for c in conds}) == len(conds), name
