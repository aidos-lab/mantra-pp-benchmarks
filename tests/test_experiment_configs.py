from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

import main

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


def _options(group):
    return sorted(p.stem for p in (CONFIG_DIR / group).glob("*.yaml"))


EXPERIMENTS = [e for e in _options("cy/experiment") if e != "base"]
CHAINS = _options("cy/chain")
TASKS = _options("cy/task")


def _compose(experiment, chain, task, *overrides):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(
            config_name="config",
            overrides=[
                f"+cy/experiment={experiment}",
                f"+cy/chain={chain}",
                f"+cy/task={task}",
                *overrides,
            ],
        )


@pytest.mark.parametrize("chain", CHAINS)
@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_cy_experiment_and_chain_compose(experiment, chain):
    cfg = _compose(experiment, chain, TASKS[0])
    assert cfg.dataset.type == "cy"
    assert set(cfg.dataset.transform) == set(cfg.dataset.transform_order)


@pytest.mark.parametrize("task", TASKS)
def test_cy_task_rows_stratify_classification_on_their_target(task):
    cfg = _compose(EXPERIMENTS[0], CHAINS[0], task)
    # toric_complete keeps the plain grouped split of the other Kähler rows.
    if cfg.task.task_type == "classification" and task != "toric_complete":
        assert cfg.dataset.use_stratified
        assert cfg.dataset.label_source == cfg.task.target
    else:
        assert not cfg.dataset.use_stratified


def test_command_line_overrides_win():
    cfg = _compose(
        "gcn", "levic", "h21_class", "model.dropout=0.5", "dataset.min_sample_per_class=20"
    )
    assert cfg.model.dropout == 0.5
    assert cfg.dataset.min_sample_per_class == 20


SIZED = [
    *(("nkf", "h21_reg", f"model.max_rank={rank}") for rank in range(5)),
    *(("nkf_node", "chern_node", f"model.max_rank={rank}") for rank in range(5)),
    ("nkf_node", "kappa_triangle", "model.max_rank=2"),
    ("pointnetpp", "h21_reg", "model.pos_channels=4"),
    ("pointnetpp_node", "chern_node", "model.pos_channels=4"),
    ("pointnetpp_node", "kappa_triangle", "model.pos_channels=4"),
]


@pytest.mark.parametrize("experiment, task, override", SIZED)
def test_sizes_that_depend_on_rank_or_task_stay_in_the_protocol_range(experiment, task, override):
    cfg = _compose(experiment, "dect" if experiment.startswith("nkf") else "coords", task, override)
    model = main.create_model(cfg, 4, {})
    assert 1_800_000 <= main.count_parameters(model) <= 2_500_000
