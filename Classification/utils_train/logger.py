"""
Logging utilities for WandB and TensorBoard
"""
import os
import wandb
from torch.utils.tensorboard import SummaryWriter


class WandBLogger:
    """Wrapper for WandB logging"""
    
    def __init__(self, project_name, experiment_name, config=None):
        """
        Initialize WandB logger
        
        Args:
            project_name (str): WandB project name
            experiment_name (str): WandB experiment name
            config (dict): Configuration to log
        """
        self.run = wandb.init(
            project=project_name,
            name=experiment_name,
            config=config,
            reinit=True
        )
    
    def log_metrics(self, metrics_dict, step=None):
        """Log metrics to WandB"""
        if step is not None:
            wandb.log(metrics_dict, step=step)
        else:
            wandb.log(metrics_dict)
    
    def log_model(self, model, name="model"):
        """Log model to WandB"""
        wandb.log_model(model, name=name)
    
    def log_artifact(self, file_path, artifact_type="model"):
        """Log artifact to WandB"""
        artifact = wandb.Artifact(name=f"{os.path.basename(file_path)}", type=artifact_type)
        artifact.add_file(file_path)
        self.run.log_artifact(artifact)
    
    def finish(self):
        """Finish WandB run"""
        wandb.finish()


def setup_tensorboard(log_dir="logs/tensorboard"):
    """
    Setup TensorBoard writer
    
    Args:
        log_dir (str): Directory to store tensorboard logs
        
    Returns:
        SummaryWriter: TensorBoard writer object
    """
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    return writer
