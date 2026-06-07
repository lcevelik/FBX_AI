"""
Coordinate System Conversion — Align coordinate systems between DCC tools and engines.

Maya/3ds Max: Y-up, left-handed
Unreal Engine: Z-up, left-handed
Blender: Z-up, right-handed
"""

import numpy as np


def maya_to_unreal_position(position: np.ndarray) -> np.ndarray:
    """Convert Maya (Y-up) to Unreal (Z-up) position."""
    x, y, z = position
    return np.array([x, z, y])


def maya_to_unreal_rotation(euler_degrees: np.ndarray) -> np.ndarray:
    """Convert Maya (Y-up) to Unreal (Z-up) Euler rotation."""
    pitch, yaw, roll = euler_degrees
    return np.array([roll, pitch, yaw])


def maya_to_unreal_quaternion(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert Maya quaternion (WXYZ) to Unreal quaternion."""
    # Maya and Unreal use different handedness
    # Maya: Y-up, Unreal: Z-up
    w, x, y, z = quat_wxyz
    return np.array([w, x, z, y])  # Swap Y and Z axes


def blender_to_unreal_position(position: np.ndarray) -> np.ndarray:
    """Convert Blender (Z-up, right-handed) to Unreal (Z-up, left-handed)."""
    x, y, z = position
    return np.array([x, -y, z])  # Flip Y for handedness


def blender_to_unreal_rotation(euler_degrees: np.ndarray) -> np.ndarray:
    """Convert Blender Euler rotation to Unreal."""
    x, y, z = euler_degrees
    return np.array([-x, y, -z])  # Flip X and Z for handedness


def unreal_to_maya_position(position: np.ndarray) -> np.ndarray:
    """Convert Unreal (Z-up) to Maya (Y-up) position."""
    x, y, z = position
    return np.array([x, z, y])


def apply_coordinate_transform(
    positions: np.ndarray,
    quaternions: np.ndarray,
    source: str = "maya",
    target: str = "unreal",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply coordinate system transformation to arrays of positions and quaternions.
    
    Args:
        positions: (N, 3) array of positions
        quaternions: (N, 4) array of quaternions (WXYZ)
        source: Source coordinate system ("maya", "blender", "unreal")
        target: Target coordinate system ("maya", "blender", "unreal")
    
    Returns:
        Transformed positions and quaternions
    """
    if source == target:
        return positions, quaternions
    
    transform_map = {
        ("maya", "unreal"): (maya_to_unreal_position, maya_to_unreal_quaternion),
        ("blender", "unreal"): (blender_to_unreal_position, None),  # TODO: quaternion
        ("unreal", "maya"): (unreal_to_maya_position, None),  # TODO: quaternion
    }
    
    key = (source, target)
    if key not in transform_map:
        raise ValueError(f"Unsupported coordinate transform: {source} → {target}")
    
    pos_fn, quat_fn = transform_map[key]
    
    new_positions = np.array([pos_fn(p) for p in positions])
    new_quaternions = np.array([quat_fn(q) for q in quaternions]) if quat_fn else quaternions
    
    return new_positions, new_quaternions
