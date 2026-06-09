"""
Utility functions for inference.

Provides checkpoint loading, config parsing, and checkpoint inspection utilities.
"""

import os
import json
from pathlib import Path
from typing import Dict, Optional, Tuple
import logging

import torch
import torch.distributed as dist


logger = logging.getLogger(__name__)


class CheckpointLoader:
    """Utilities for loading checkpoints and configs."""
    
    @staticmethod
    def load_config(checkpoint_dir: str) -> Dict:
        """
        Load transformer config from checkpoint directory.
        
        Args:
            checkpoint_dir: Path to checkpoint directory (checkpoint-{STEP}/)
        
        Returns:
            Config dict
        """
        config_path = os.path.join(checkpoint_dir, "config.json")
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                return json.load(f)
        
        raise FileNotFoundError(f"Config not found: {config_path}")
    
    @staticmethod
    def load_safetensors_from_dir(model_dir: str) -> Dict:
        """
        Load all safetensors files from a directory.
        
        Args:
            model_dir: Directory containing safetensors files
        
        Returns:
            Merged state dict
        """
        try:
            from safetensors.torch import load_file
        except ImportError:
            raise ImportError("safetensors is required: pip install safetensors")
        
        state_dict = {}
        model_dir = Path(model_dir)
        
        for safetensors_file in sorted(model_dir.rglob("*.safetensors")):
            logger.info(f"Loading {safetensors_file.relative_to(model_dir)}")
            partial_sd = load_file(str(safetensors_file))
            state_dict.update(partial_sd)
        
        return state_dict
    
    @staticmethod
    def load_pytorch_state_dict(checkpoint_path: str, device: str = "cpu") -> Dict:
        """
        Load PyTorch state dict from file.
        
        Args:
            checkpoint_path: Path to .pt file
            device: Device to load to
        
        Returns:
            State dict
        """
        return torch.load(checkpoint_path, map_location=device)
    
    @staticmethod
    def load_repa_projectors(checkpoint_dir: str, device: str = "cpu") -> Dict:
        """
        Load REPA projectors from checkpoint.
        
        Args:
            checkpoint_dir: Path to checkpoint directory
            device: Device to load to
        
        Returns:
            REPA projectors state dict
        """
        checkpoint_path = os.path.join(checkpoint_dir, "repa_projectors.pt")
        if os.path.exists(checkpoint_path):
            logger.info(f"Loading REPA projectors from {checkpoint_path}")
            return torch.load(checkpoint_path, map_location=device)
        
        logger.warning(f"REPA projectors not found at {checkpoint_path}")
        return {}
    
    @staticmethod
    def load_optimizer_state(checkpoint_dir: str, device: str = "cpu") -> Dict:
        """
        Load optimizer state from checkpoint.
        
        Args:
            checkpoint_dir: Path to checkpoint directory
            device: Device to load to
        
        Returns:
            Optimizer state dict
        """
        checkpoint_path = os.path.join(checkpoint_dir, "optimizer.pt")
        if os.path.exists(checkpoint_path):
            logger.info(f"Loading optimizer state from {checkpoint_path}")
            return torch.load(checkpoint_path, map_location=device)
        
        return {}
    
    @staticmethod
    def load_training_state(checkpoint_dir: str, device: str = "cpu") -> Dict:
        """
        Load training state from checkpoint.
        
        Args:
            checkpoint_dir: Path to checkpoint directory
            device: Device to load to
        
        Returns:
            Training state dict
        """
        checkpoint_path = os.path.join(checkpoint_dir, "training_state.pt")
        if os.path.exists(checkpoint_path):
            logger.info(f"Loading training state from {checkpoint_path}")
            return torch.load(checkpoint_path, map_location=device)
        
        return {}


class CheckpointInspector:
    """Utilities for inspecting checkpoint contents."""
    
    @staticmethod
    def list_checkpoints(base_dir: str) -> list:
        """
        List all checkpoints in a directory.
        
        Args:
            base_dir: Base directory containing checkpoints
        
        Returns:
            List of checkpoint paths
        """
        checkpoints = []
        for entry in sorted(os.listdir(base_dir)):
            if entry.startswith("checkpoint-"):
                checkpoint_path = os.path.join(base_dir, entry)
                if os.path.isdir(checkpoint_path):
                    checkpoints.append(checkpoint_path)
        
        return checkpoints
    
    @staticmethod
    def inspect_checkpoint(checkpoint_dir: str) -> Dict:
        """
        Inspect checkpoint and return information.
        
        Args:
            checkpoint_dir: Path to checkpoint directory
        
        Returns:
            Dict with checkpoint information
        """
        info = {
            "path": checkpoint_dir,
            "exists": os.path.isdir(checkpoint_dir),
            "files": [],
            "size_mb": 0,
        }
        
        if not info["exists"]:
            return info
        
        # List files and compute size
        for root, dirs, files in os.walk(checkpoint_dir):
            for file in files:
                file_path = os.path.join(root, file)
                file_size = os.path.getsize(file_path)
                info["files"].append({
                    "name": file,
                    "path": os.path.relpath(file_path, checkpoint_dir),
                    "size_mb": file_size / (1024 ** 2),
                })
                info["size_mb"] += file_size / (1024 ** 2)
        
        # Try to load config
        try:
            info["config"] = CheckpointLoader.load_config(checkpoint_dir)
        except Exception as e:
            info["config_error"] = str(e)
        
        # Try to load training state
        try:
            training_state = CheckpointLoader.load_training_state(checkpoint_dir)
            info["training_state"] = {
                k: v for k, v in training_state.items()
                if not isinstance(v, torch.Tensor)
            }
        except Exception as e:
            info["training_state_error"] = str(e)
        
        return info
    
    @staticmethod
    def print_checkpoint_info(checkpoint_dir: str):
        """
        Print formatted checkpoint information.
        
        Args:
            checkpoint_dir: Path to checkpoint directory
        """
        info = CheckpointInspector.inspect_checkpoint(checkpoint_dir)
        
        print(f"\n{'='*80}")
        print(f"Checkpoint: {info['path']}")
        print(f"Exists: {info['exists']}")
        print(f"Total Size: {info['size_mb']:.2f} MB")
        
        if info["files"]:
            print(f"\nFiles ({len(info['files'])}):")
            for file_info in sorted(info["files"], key=lambda x: x["name"]):
                print(f"  - {file_info['path']:<60} ({file_info['size_mb']:>8.2f} MB)")
        
        if "config" in info and info["config"]:
            print(f"\nConfig:")
            config = info["config"]
            for key in ["model_type", "num_layers", "dim", "num_heads", "patch_size"]:
                if key in config:
                    print(f"  {key}: {config[key]}")
        
        if "training_state" in info:
            print(f"\nTraining State:")
            for key, val in info["training_state"].items():
                print(f"  {key}: {val}")
        
        print(f"{'='*80}\n")


def get_latest_checkpoint(base_dir: str) -> Optional[str]:
    """
    Get the latest checkpoint in a directory.
    
    Args:
        base_dir: Base directory containing checkpoints
    
    Returns:
        Path to latest checkpoint, or None if not found
    """
    checkpoints = CheckpointInspector.list_checkpoints(base_dir)
    
    if not checkpoints:
        return None
    
    # Parse step number from checkpoint name
    def get_step(checkpoint_path):
        try:
            step_str = os.path.basename(checkpoint_path).replace("checkpoint-", "")
            return int(step_str)
        except:
            return 0
    
    latest = max(checkpoints, key=get_step)
    return latest


def setup_inference_environment(device: str = "cuda", seed: int = 42):
    """
    Setup inference environment.
    
    Args:
        device: Device to use
        seed: Random seed
    """
    import random
    import numpy as np
    
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    # Disable gradient computation
    torch.set_grad_enabled(False)
    
    # Set cudnn to deterministic mode (slower but reproducible)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    logger.info(f"Inference environment setup: device={device}, seed={seed}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        checkpoint_dir = sys.argv[1]
        CheckpointInspector.print_checkpoint_info(checkpoint_dir)
    else:
        print("Usage: python inference_utils.py <checkpoint_dir>")
