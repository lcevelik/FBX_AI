"""
JSON/CSV Export — Export camera data for Unreal/Unity import.
"""

import json
import csv
from pathlib import Path

import numpy as np


def export_to_json(keyframes: list[dict], output_path: str) -> str:
    """
    Export camera data as JSON for real-time engines.
    
    Args:
        keyframes: List of dicts with 'frame', 'time', 'position', 'rotation', 'fov'
        output_path: Path to write JSON file
    
    Returns:
        Path to created JSON file
    """
    data = {
        "fps": 30,
        "total_frames": len(keyframes),
        "keyframes": [
            {
                "frame": kf["frame"],
                "time": kf.get("time", kf["frame"] / 30.0),
                "position": {
                    "x": kf["position"][0],
                    "y": kf["position"][1],
                    "z": kf["position"][2],
                },
                "rotation": {
                    "x": kf["rotation"][0],
                    "y": kf["rotation"][1],
                    "z": kf["rotation"][2],
                },
                "fov": kf["fov"],
            }
            for kf in keyframes
        ],
    }
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    
    return output_path


def export_to_csv(keyframes: list[dict], output_path: str) -> str:
    """
    Export camera data as CSV for spreadsheet/script import.
    
    Args:
        keyframes: List of dicts with camera transform data
        output_path: Path to write CSV file
    
    Returns:
        Path to created CSV file
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "frame", "time",
            "pos_x", "pos_y", "pos_z",
            "rot_x", "rot_y", "rot_z",
            "fov",
        ])
        
        for kf in keyframes:
            writer.writerow([
                kf["frame"],
                kf.get("time", kf["frame"] / 30.0),
                *kf["position"],
                *kf["rotation"],
                kf["fov"],
            ])
    
    return output_path


def keyframes_from_numpy(
    times: np.ndarray,
    positions: np.ndarray,
    quaternions: np.ndarray,
    fovs: np.ndarray,
) -> list[dict]:
    """Convert numpy arrays to keyframe dicts for export."""
    keyframes = []
    
    for i in range(len(times)):
        # Convert quaternion to euler for simpler export
        euler = _quat_to_euler(quaternions[i])
        
        keyframes.append({
            "frame": i,
            "time": float(times[i]),
            "position": positions[i].tolist(),
            "rotation": euler.tolist(),
            "quaternion": quaternions[i].tolist(),
            "fov": float(fovs[i]),
        })
    
    return keyframes


def _quat_to_euler(quat: np.ndarray) -> np.ndarray:
    """Convert quaternion (WXYZ) to Euler angles (degrees)."""
    w, x, y, z = quat
    
    # Roll (X)
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    
    # Pitch (Y)
    sinp = 2 * (w * y - z * x)
    sinp = np.clip(sinp, -1.0, 1.0)
    pitch = np.arcsin(sinp)
    
    # Yaw (Z)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    
    return np.degrees(np.array([roll, pitch, yaw]))
