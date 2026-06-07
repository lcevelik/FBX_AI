"""
Relative Motion — Convert absolute positions to relative velocity vectors.

AI models focus on motion behavior, not world location.
"""

import numpy as np


def compute_relative_motion(
    times: np.ndarray,
    positions: np.ndarray,
    quaternions: np.ndarray,
    fovs: np.ndarray,
) -> dict:
    """
    Convert absolute world-space transforms to relative motion vectors.
    
    Args:
        times: (N,) timestamps in seconds
        positions: (N, 3) absolute positions
        quaternions: (N, 4) quaternions (WXYZ)
        fovs: (N,) FOV values
    
    Returns:
        Dictionary with relative motion arrays (N-1 frames)
    """
    n = len(times)
    if n < 2:
        return {
            "velocities": np.zeros((0, 3)),
            "angular_velocities": np.zeros((0, 3)),
            "fov_deltas": np.zeros((0,)),
            "quaternions": quaternions,
            "times": times,
        }
    
    # Compute delta times
    dt = np.diff(times)
    dt = np.maximum(dt, 1e-10)  # Avoid division by zero
    
    # Velocity = delta position / delta time
    positions_diff = np.diff(positions, axis=0)
    velocities = positions_diff / dt[:, np.newaxis]
    
    # Angular velocity from quaternion differences
    angular_velocities = _compute_angular_velocities(quaternions, dt)
    
    # FOV deltas
    fov_deltas = np.diff(fovs)
    
    return {
        "velocities": velocities,
        "angular_velocities": angular_velocities,
        "fov_deltas": fov_deltas,
        "quaternions": quaternions[1:],  # Align with velocities
        "times": times[1:],
    }


def _compute_angular_velocities(quaternions: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """
    Compute angular velocity from quaternion differences.
    
    Uses the formula: ω = 2 * (q2 * q1_inv) / dt
    """
    n = len(quaternions) - 1
    angular_vels = np.zeros((n, 3))
    
    for i in range(n):
        q1 = quaternions[i]
        q2 = quaternions[i + 1]
        
        # Quaternion conjugate (inverse for unit quaternions)
        q1_conj = np.array([q1[0], -q1[1], -q1[2], -q1[3]])
        
        # Quaternion multiplication: q2 * q1_conj
        dq = _quat_multiply(q2, q1_conj)
        
        # Extract axis-angle from delta quaternion
        if dq[0] < 0:
            dq = -dq  # Ensure shortest path
        
        angle = 2.0 * np.arccos(np.clip(dq[0], -1.0, 1.0))
        
        if angle > 1e-10:
            axis = dq[1:4] / np.sin(angle / 2.0)
            angular_vels[i] = axis * angle / dt[i]
        else:
            angular_vels[i] = np.zeros(3)
    
    return angular_vels


def _quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply two quaternions (Hamilton product)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])
