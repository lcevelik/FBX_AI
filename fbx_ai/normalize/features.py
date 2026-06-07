"""
Feature Vector Assembly — Assemble normalized data into AI model input vectors.
"""

import numpy as np


def create_feature_vector(
    velocities: np.ndarray,
    angular_velocities: np.ndarray,
    quaternions: np.ndarray,
    fov_deltas: np.ndarray,
) -> np.ndarray:
    """
    Assemble feature vector for AI model input.
    
    Args:
        velocities: (N, 3) relative position deltas
        angular_velocities: (N, 3) angular velocity
        quaternions: (N, 4) normalized quaternions (WXYZ)
        fov_deltas: (N,) FOV changes
    
    Returns:
        (N, 11) feature array:
            [vel_x, vel_y, vel_z, ang_x, ang_y, ang_z,
             qw, qx, qy, qz, fov_delta]
    """
    n = len(velocities)
    features = np.zeros((n, 11))
    
    # Velocity (relative motion)
    features[:, 0:3] = velocities
    
    # Angular velocity
    features[:, 3:6] = angular_velocities
    
    # Quaternion rotation
    features[:, 6:10] = quaternions
    
    # FOV delta
    features[:, 10] = fov_deltas
    
    return features


def normalize_features(features: np.ndarray) -> tuple[np.ndarray, dict]:
    """
    Z-score normalize features for stable training.
    
    Returns:
        Normalized features and statistics dict for inverse transform
    """
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std = np.maximum(std, 1e-8)  # Avoid division by zero
    
    normalized = (features - mean) / std
    
    stats = {"mean": mean, "std": std}
    return normalized, stats


def denormalize_features(normalized: np.ndarray, stats: dict) -> np.ndarray:
    """Inverse of normalize_features."""
    return normalized * stats["std"] + stats["mean"]


def create_sequence_windows(
    features: np.ndarray,
    input_length: int = 50,
    output_length: int = 200,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create input/target sequence windows for training.
    
    Args:
        features: (N, 11) normalized feature array
        input_length: Number of input frames (context)
        output_length: Number of target frames (prediction)
        stride: Step between windows
    
    Returns:
        inputs: (M, input_length, 11)
        targets: (M, output_length, 11)
    """
    inputs = []
    targets = []
    
    for i in range(0, len(features) - input_length - output_length + 1, stride):
        inp = features[i:i + input_length]
        tgt = features[i + input_length:i + input_length + output_length]
        inputs.append(inp)
        targets.append(tgt)
    
    return np.array(inputs), np.array(targets)
