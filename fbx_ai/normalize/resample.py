"""
Framerate Resampling — Resample camera motion to uniform framerate.

Ensures consistent Δt between frames for AI model input.
"""

import numpy as np
from scipy.interpolate import interp1d


def resample_motion(
    times: np.ndarray,
    positions: np.ndarray,
    quaternions: np.ndarray,
    fovs: np.ndarray,
    original_fps: float,
    target_fps: float = 30.0,
) -> dict:
    """
    Resample camera motion to uniform target framerate.
    
    Args:
        times: (N,) array of timestamps in seconds
        positions: (N, 3) array of positions
        quaternions: (N, 4) array of quaternions (WXYZ)
        fovs: (N,) array of FOV values
        original_fps: Original framerate of the data
        target_fps: Target framerate for resampling
    
    Returns:
        Dictionary with resampled arrays
    """
    if abs(original_fps - target_fps) < 0.01:
        # No resampling needed
        return {
            "times": times,
            "positions": positions,
            "quaternions": quaternions,
            "fovs": fovs,
        }
    
    # Create uniform target times
    duration = times[-1] - times[0]
    target_times = np.arange(
        times[0],
        times[-1],
        1.0 / target_fps
    )
    
    # Interpolate positions (linear)
    pos_interp = interp1d(times, positions, axis=0, kind="linear")
    resampled_positions = pos_interp(target_times)
    
    # Interpolate FOV (linear)
    fov_interp = interp1d(times, fovs, axis=0, kind="linear")
    resampled_fovs = fov_interp(target_times)
    
    # Interpolate quaternions (slerp)
    resampled_quats = _slerp_array(times, quaternions, target_times)
    
    return {
        "times": target_times,
        "positions": resampled_positions,
        "quaternions": resampled_quats,
        "fovs": resampled_fovs,
    }


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between two quaternions."""
    dot = np.dot(q0, q1)
    
    # If negative dot, negate one quaternion (take shorter path)
    if dot < 0:
        q1 = -q1
        dot = -dot
    
    # Clamp dot product for numerical stability
    dot = np.clip(dot, -1.0, 1.0)
    
    # If quaternions are very close, use linear interpolation
    if dot > 0.9995:
        result = q0 + t * (q1 - q0)
        return result / np.linalg.norm(result)
    
    theta_0 = np.arccos(dot)
    theta = theta_0 * t
    sin_theta = np.sin(theta)
    sin_theta_0 = np.sin(theta_0)
    
    s0 = np.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0
    
    result = s0 * q0 + s1 * q1
    return result / np.linalg.norm(result)


def _slerp_array(
    times: np.ndarray,
    quaternions: np.ndarray,
    target_times: np.ndarray,
) -> np.ndarray:
    """Apply SLERP across an array of quaternions."""
    result = np.zeros((len(target_times), 4))
    
    for i, t in enumerate(target_times):
        # Find surrounding keyframes
        idx = np.searchsorted(times, t) - 1
        idx = np.clip(idx, 0, len(times) - 2)
        
        t0, t1 = times[idx], times[idx + 1]
        alpha = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
        alpha = np.clip(alpha, 0.0, 1.0)
        
        result[i] = _slerp(quaternions[idx], quaternions[idx + 1], alpha)
    
    return result
