"""Opt-in W&B tracking for actual training and evaluation experiments."""

from contextlib import contextmanager


@contextmanager
def experiment_run(name, config, enabled=False, mode="online"):
    """Do not upload anything until tracking is explicitly enabled by the notebook."""
    if not enabled:
        yield None
        return
    import wandb
    with wandb.init(
        entity="2vzh54v4bm-cpe-lyon-formation-continue",
        project="guitar-chord-recognition", name=name,
        config=config, mode=mode,
    ) as run:
        yield run


def training_callbacks(run):
    if run is None:
        return []
    from wandb.integration.keras import WandbMetricsLogger
    return [WandbMetricsLogger(log_freq="epoch")]


def log_metrics(run, metrics):
    if run is not None:
        run.log(metrics)
