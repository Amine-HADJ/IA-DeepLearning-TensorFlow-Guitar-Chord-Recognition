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



def log_model_artifact(run, model_path, normalization_path, configuration_path=None):
    """Version small model files and their feature normalization together."""
    if run is None:
        return
    import wandb
    artifact = wandb.Artifact(f"{run.name}-model", type="model")
    artifact.add_file(str(model_path))
    artifact.add_file(str(normalization_path))
    if configuration_path is not None:
        artifact.add_file(str(configuration_path))
    run.log_artifact(artifact)


def log_temporal_evaluation(run, records, summary, output_dir):
    """Upload aggregate metrics and small CSV artifacts, never raw audio or credentials."""
    if run is None:
        return
    from pathlib import Path
    import wandb
    for mode, metrics in summary.iterrows():
        run.log({f"validation/temporal/{mode}/{key}": float(value)
                 for key, value in metrics.items() if value == value})
    run.log({"validation/temporal/per_recording": wandb.Table(dataframe=records)})
    artifact = wandb.Artifact("cnn-temporal-validation", type="evaluation")
    for name in ["recording_metrics.csv", "predicted_timelines.csv", "summary.csv", "evaluation_config.json"]:
        artifact.add_file(str(Path(output_dir) / name))
    run.log_artifact(artifact)
