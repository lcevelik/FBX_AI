"""Data models for camera tracking data."""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class CameraFrame:
    """Single frame of camera data."""
    frame: int
    time_sec: float
    position: np.ndarray  # [x, y, z]
    rotation_quat: np.ndarray  # [w, x, y, z] — quaternion
    rotation_euler: Optional[np.ndarray] = None  # [rx, ry, rz] degrees
    fov: float = 50.0
    focal_length: Optional[float] = None
    aperture: Optional[float] = None


@dataclass
class CameraClip:
    """Full camera animation clip (sequence of frames)."""
    name: str
    fps: float = 30.0
    frames: list[CameraFrame] = field(default_factory=list)
    
    @property
    def duration_sec(self) -> float:
        if not self.frames:
            return 0.0
        return self.frames[-1].time_sec - self.frames[0].time_sec
    
    @property
    def frame_count(self) -> int:
        return len(self.frames)
    
    def to_numpy(self) -> dict:
        """Convert to numpy arrays for AI model input."""
        if not self.frames:
            return {}
        
        positions = np.array([f.position for f in self.frames])
        quaternions = np.array([f.rotation_quat for f in self.frames])
        fovs = np.array([f.fov for f in self.frames])
        times = np.array([f.time_sec for f in self.frames])
        
        return {
            "times": times,
            "positions": positions,
            "quaternions": quaternions,
            "fovs": fovs,
        }


@dataclass
class NormalizedClip:
    """Camera clip after normalization (relative motion vectors)."""
    name: str
    fps: float = 30.0
    velocities: Optional[np.ndarray] = None  # (N, 3) delta position per frame
    angular_velocities: Optional[np.ndarray] = None  # (N, 3) delta rotation
    fov_deltas: Optional[np.ndarray] = None  # (N,) delta FOV
    quaternions: Optional[np.ndarray] = None  # (N, 4) normalized quaternions
    
    def to_feature_vector(self) -> np.ndarray:
        """Assemble feature vector for AI model input.
        
        Returns: (N, 11) array with features per frame:
            [vel_x, vel_y, vel_z, ang_x, ang_y, ang_z, 
             qw, qx, qy, qz, fov_delta]
        """
        n = len(self.velocities)
        features = np.zeros((n, 11))
        
        features[:, 0:3] = self.velocities
        features[:, 3:6] = self.angular_velocities
        features[:, 6:10] = self.quaternions
        features[:, 10] = self.fov_deltas
        
        return features
