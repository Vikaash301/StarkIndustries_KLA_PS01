"""
Enterprise ML Experiment Tracking & Visual Telemetry Suite:
Unified Logger for Weights & Biases (W&B), TensorBoard, and MLflow.
Module: src/tracker/ml_tracker.py
"""

import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Any, Optional, List, Union

# 1. TensorBoard
try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TB = True
except ImportError:
    HAS_TB = False

# 2. Weights & Biases
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

# 3. MLflow
try:
    import mlflow
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False

from src.evaluation.visualize import create_comparison_grid

class UnifiedMLTracker:
    """
    Unified Experiment Tracker supporting W&B, TensorBoard, and MLflow simultaneously.
    """
    def __init__(
        self,
        experiment_name: str,
        project_name: str = "KLA_Semiconductor_Restoration_2026",
        config: Optional[Dict[str, Any]] = None,
        use_wandb: bool = True,
        use_tensorboard: bool = True,
        use_mlflow: bool = True,
        log_dir: str = "runs",
        offline_wandb: bool = True
    ):
        self.experiment_name = experiment_name
        self.project_name = project_name
        self.config = config or {}
        self.log_dir = log_dir
        
        # 1. Initialize TensorBoard
        self.tb_writer = None
        if use_tensorboard and HAS_TB:
            tb_path = os.path.join(log_dir, f"{experiment_name}_{int(time.time())}")
            os.makedirs(tb_path, exist_ok=True)
            self.tb_writer = SummaryWriter(log_dir=tb_path)
            print(f"[Tracker] TensorBoard initialized at: {tb_path} (http://localhost:6006)")

        # 2. Initialize Weights & Biases
        self.wandb_run = None
        if use_wandb and HAS_WANDB:
            try:
                mode = 'offline' if offline_wandb else 'online'
                self.wandb_run = wandb.init(
                    project=project_name,
                    name=experiment_name,
                    config=self.config,
                    mode=mode,
                    reinit=True
                )
                print(f"[Tracker] W&B initialized in mode='{mode}' for run '{experiment_name}'")
            except Exception as e:
                print(f"[Tracker] W&B initialization warning: {e}")

        # 3. Initialize MLflow
        self.mlflow_active = False
        if use_mlflow and HAS_MLFLOW:
            try:
                mlflow.set_experiment(project_name)
                mlflow.start_run(run_name=experiment_name, nested=True)
                if self.config:
                    mlflow.log_params({k: str(v) for k, v in self.config.items()})
                self.mlflow_active = True
                print(f"[Tracker] MLflow tracking run '{experiment_name}' active in experiment '{project_name}'")
            except Exception as e:
                print(f"[Tracker] MLflow initialization warning: {e}")

    def log_scalars(self, metrics: Dict[str, float], step: int):
        """Logs scalar metrics across all available trackers."""
        # 1. TensorBoard
        if self.tb_writer:
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    self.tb_writer.add_scalar(k, v, step)

        # 2. Weights & Biases
        if self.wandb_run:
            self.wandb_run.log(metrics, step=step)

        # 3. MLflow
        if self.mlflow_active:
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(k, v, step=step)

    def log_visual_trio(
        self,
        tag: str,
        noisy: Union[torch.Tensor, np.ndarray],
        restored: Union[torch.Tensor, np.ndarray],
        gt: Union[torch.Tensor, np.ndarray],
        step: int,
        save_png_path: Optional[str] = None
    ):
        """
        Logs a 4-panel visual comparison trio [Degraded | Restored | Residual Error | Ground Truth]
        to W&B visual table, TensorBoard image grid, and local PNG file.
        """
        if save_png_path is None:
            save_png_path = os.path.join("results", "comparisons", f"{tag}_step_{step}.png")
        os.makedirs(os.path.dirname(save_png_path), exist_ok=True)

        # 1. Render OpenCV 4-panel grid
        create_comparison_grid(noisy, restored, gt, save_png_path, title=f"{tag} | Step {step}")

        # 2. Log to W&B
        if self.wandb_run:
            try:
                import cv2
                img_bgr = cv2.imread(save_png_path)
                if img_bgr is not None:
                    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                    self.wandb_run.log({f"visuals/{tag}": wandb.Image(img_rgb, caption=f"{tag} @ step {step}")}, step=step)
            except Exception as e:
                pass

        # 3. Log to MLflow Artifacts
        if self.mlflow_active:
            try:
                mlflow.log_artifact(save_png_path, artifact_path="visual_grids")
            except Exception:
                pass

    def log_artifact(self, file_path: str, artifact_type: str = "model"):
        """Logs model checkpoint or document artifact."""
        if self.mlflow_active:
            try:
                mlflow.log_artifact(file_path, artifact_path=artifact_type)
            except Exception:
                pass
        if self.wandb_run:
            try:
                art = wandb.Artifact(name=os.path.basename(file_path), type=artifact_type)
                art.add_file(file_path)
                self.wandb_run.log_artifact(art)
            except Exception:
                pass

    def finish(self):
        """Closes all active tracker sessions cleanly."""
        if self.tb_writer:
            self.tb_writer.flush()
            self.tb_writer.close()
        if self.wandb_run:
            self.wandb_run.finish()
        if self.mlflow_active:
            try:
                mlflow.end_run()
            except Exception:
                pass
        print(f"[Tracker] Experiment '{self.experiment_name}' tracking finished cleanly.")
