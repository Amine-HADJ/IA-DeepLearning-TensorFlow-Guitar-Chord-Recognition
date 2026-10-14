"""Opt-in W&B tracking for actual training and evaluation experiments."""

from contextlib import contextmanager


@contextmanager
def experiment_run(name, config, enabled=False, mode="online", job_type="experiment"):
    """Do not upload anything until tracking is explicitly enabled by the notebook."""
    if not enabled:
        yield None
        return
    import wandb
    with wandb.init(
        entity="2vzh54v4bm-cpe-lyon-formation-continue",
        project="guitar-chord-recognition", name=name,
        config=config, mode=mode, job_type=job_type,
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



def log_model_artifact(run, model_path, normalization_path):
    """Version small model files and their feature normalization together."""
    if run is None:
        return
    import wandb
    artifact = wandb.Artifact(f"{run.name}-model", type="model")
    artifact.add_file(str(model_path))
    artifact.add_file(str(normalization_path))
    run.log_artifact(artifact)
