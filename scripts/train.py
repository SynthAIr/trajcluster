import os
from argparse import ArgumentParser
from pathlib import Path
from typing import Any, Dict

import yaml
import mlflow
import numpy as np
import torch
from lightning import LightningModule
from lightning.pytorch import Trainer
from lightning.pytorch.loggers import MLFlowLogger
from sklearn.preprocessing import MinMaxScaler

from trajcluster.models import create_model
from trajcluster.utils import TrafficDataset, get_dataloaders, print_dict, save_config

# Set the float32 matmul precision to 'high' to better utilize Tensor Cores.
torch.set_float32_matmul_precision("high")


def load_yaml_config(config_path: str) -> Dict[str, Any]:
    """
    Load hyper-parameter settings from a YAML file.

    Args:
        config_path (str): Path to the YAML configuration file.

    Returns:
        dict: Configuration dictionary.
    """
    with open(config_path, "r") as stream:
        return yaml.load(stream, Loader=yaml.FullLoader)


def create_trainer(config: Dict[str, Any], logger: MLFlowLogger) -> Trainer:
    """
    Initialize and return a Lightning Trainer using configuration settings.

    Args:
        config (dict): Configuration dictionary.
        logger (MLFlowLogger): Logger instance for tracking.

    Returns:
        Trainer: Configured Lightning Trainer.
    """
    train_cfg = config["train"]
    return Trainer(
        accelerator=train_cfg["accelerator"],
        devices=train_cfg["devices"],
        max_epochs=train_cfg["epochs"],
        gradient_clip_val=train_cfg["gradient_clip_val"],
        log_every_n_steps=train_cfg["log_every_n_steps"],
        logger=logger,
    )


def checkpoint_and_log(trainer: Trainer, model: LightningModule, checkpoint_path: str) -> None:
    """
    Log model parameters and save a checkpoint.

    Args:
        trainer (Trainer): The Trainer instance.
        model (LightningModule): The model being trained.
        checkpoint_path (str): File path to save the checkpoint.
    """
    n_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainer.logger.log_metrics({"n_trainable_params": n_trainable_params})
    print("Saving the model...")
    trainer.save_checkpoint(checkpoint_path)


def start_mlflow_experiment(config: Dict[str, Any], dataset_name: str):
    """
    Start an MLFlow run for the experiment.

    Args:
        config (dict): Configuration dictionary.
        dataset_name (str): Name derived from the dataset file.

    Returns:
        tuple: (run, run_name) where run is the MLFlow run object and run_name is the chosen run name.
    """
    mlflow.set_tracking_uri(config["logger"]["mlflow_uri"])
    mlflow.set_experiment(config["logger"]["experiment_name"])
    run_name = dataset_name  # Use dataset name as run name
    run = mlflow.start_run(run_name=run_name)
    return run, run_name


def setup_mlflow_logger_instance(config: Dict[str, Any], run_name: str, run_id: str) -> MLFlowLogger:
    """
    Setup and return an MLFlow logger instance.

    Args:
        config (dict): Configuration dictionary.
        run_name (str): MLFlow run name.
        run_id (str): MLFlow run ID.

    Returns:
        MLFlowLogger: Configured logger.
    """
    return MLFlowLogger(
        experiment_name=config["logger"]["experiment_name"],
        run_name=run_name,
        tracking_uri=config["logger"]["mlflow_uri"],
        run_id=run_id,
    )


def train_model(
    config_file: str, dataset_file: str, model_save_dir: str, do_validate: bool = False
) -> None:
    """
    Main training function.

    Args:
        config_file (str): Path to the YAML configuration file.
        dataset_file (str): Path to the training data file.
        model_save_dir (str): Directory to save the trained model.
        do_validate (bool, optional): Whether to run validation. Defaults to False.
    """
    # Load configuration and update paths
    config = load_yaml_config(config_file)
    config["data"]["file"] = dataset_file
    config["logger"]["model_save_dir"] = model_save_dir

    print("********************** CONFIG **********************")
    print_dict(config)

    # Prepare dataset and dataloaders
    dataset_name = os.path.splitext(os.path.basename(dataset_file))[0]
    data_cfg = config["data"]
    dataset = TrafficDataset.from_file(
        data_cfg["file"],
        features=data_cfg["features"],
        shape=data_cfg["data_shape"],
        scaler=MinMaxScaler(feature_range=(-1, 1)),
        info_params={
            "features": data_cfg["info_features"],
            "index": data_cfg["info_index"],
        },
    )
    train_loader, test_loader = get_dataloaders(
        dataset,
        data_cfg["train_ratio"],
        data_cfg["batch_size"],
        data_cfg["test_batch_size"],
    )
    print("Dataset loaded!")

    # Build the model
    model = create_model(config["model"], dataset.parameters)
    print("Model built!")

    # Start MLFlow run and set up logger
    run, run_name = start_mlflow_experiment(config, dataset_name)
    run_id = run.info.run_id
    logger = setup_mlflow_logger_instance(config, run_name, run_id)
    trainer = create_trainer(config, logger)

    # Train the model
    trainer.fit(
        model,
        train_dataloaders=train_loader,
        val_dataloaders=test_loader if do_validate else None,
    )

    # Save the checkpoint
    checkpoint_path = os.path.join(model_save_dir, f"{dataset_name}.ckpt")
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    checkpoint_and_log(trainer, model, checkpoint_path)

    mlflow.end_run()

    # After finishing a training run:
    del model
    del trainer  # and any other objects that use GPU memory
    import gc
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    """
    Parse command-line arguments and start model training for each trajectory file in the specified directory.
    """

    parser = ArgumentParser(
        description="Train an air traffic trajectory generation model using TCVAE on multiple trajectory files"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to the YAML configuration file",
    )
    parser.add_argument(
        "--trajectories_dir",
        type=str,
        required=True,
        help="Directory containing the trajectory pickle files",
    )
    parser.add_argument(
        "--model_save_dir",
        type=str,
        default="saved_models",
        help="Directory where the models will be saved",
    )
    args = parser.parse_args()

    trajectories_dir = Path(args.trajectories_dir)
    # Iterate over all .pkl files in the directory
    for traj_file in trajectories_dir.glob("*.pkl"):
        print(f"Training model using dataset: {traj_file}")
        # Call your training function for each trajectory file
        train_model(args.config, str(traj_file), args.model_save_dir)


if __name__ == "__main__":
    main()
