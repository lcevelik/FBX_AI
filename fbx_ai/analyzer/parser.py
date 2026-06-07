"""
FBX Parser — Extract structured data from FBX files.

Supports:
- Autodesk FBX SDK (if available)
- trimesh + assimp backend (open source fallback)
- Direct binary/text FBX parsing (partial)
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class MeshData:
    """Extracted mesh geometry."""
    vertices: np.ndarray
    faces: np.ndarray
    normals: Optional[np.ndarray] = None
    uvs: Optional[np.ndarray] = None
    vertex_colors: Optional[np.ndarray] = None
    name: str = "mesh"
    
    @property
    def vertex_count(self) -> int:
        return len(self.vertices)
    
    @property
    def face_count(self) -> int:
        return len(self.faces)
    
    @property
    def triangle_count(self) -> int:
        return self.face_count


@dataclass
class BoneData:
    """Single bone in skeleton hierarchy."""
    name: str
    index: int
    parent_index: Optional[int] = None
    local_transform: Optional[np.ndarray] = None
    bind_pose: Optional[np.ndarray] = None


@dataclass
class SkeletonData:
    """Skeleton hierarchy with bones and skinning weights."""
    bones: list[BoneData] = field(default_factory=list)
    skinning_weights: Optional[np.ndarray] = None
    skinning_indices: Optional[np.ndarray] = None
    
    @property
    def bone_count(self) -> int:
        return len(self.bones)


@dataclass
class AnimationClip:
    """Animation clip with keyframed curves."""
    name: str
    duration: float = 0.0
    frame_rate: float = 30.0
    curves: dict = field(default_factory=dict)  # bone_name -> {channel: keys}


@dataclass
class MaterialData:
    """Material properties."""
    name: str
    diffuse_color: Optional[list[float]] = None
    specular_color: Optional[list[float]] = None
    texture_diffuse: Optional[str] = None
    texture_normal: Optional[str] = None
    texture_roughness: Optional[str] = None
    texture_metallic: Optional[str] = None


@dataclass
class FBXData:
    """Complete FBX file data."""
    file_path: str
    meshes: list[MeshData] = field(default_factory=list)
    skeleton: Optional[SkeletonData] = None
    animations: list[AnimationClip] = field(default_factory=list)
    materials: list[MaterialData] = field(default_factory=list)
    
    def summary(self) -> dict:
        return {
            "file": self.file_path,
            "meshes": len(self.meshes),
            "total_vertices": sum(m.vertex_count for m in self.meshes),
            "total_faces": sum(m.face_count for m in self.meshes),
            "has_skeleton": self.skeleton is not None,
            "bone_count": self.skeleton.bone_count if self.skeleton else 0,
            "animations": len(self.animations),
            "materials": len(self.materials),
        }


def parse_fbx(file_path: str) -> FBXData:
    """
    Parse an FBX file and extract structured data.
    
    Tries trimesh first (open source), falls back to manual parsing.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"FBX file not found: {file_path}")
    
    try:
        return _parse_with_trimesh(file_path)
    except ImportError:
        raise ImportError(
            "trimesh is required for FBX parsing. "
            "Install with: pip install trimesh"
        )
    except Exception as e:
        raise RuntimeError(f"Failed to parse FBX: {e}")


def _parse_with_trimesh(file_path: str) -> FBXData:
    """Parse FBX using trimesh library."""
    import trimesh
    
    scene = trimesh.load(file_path, force=None)
    
    data = FBXData(file_path=file_path)
    
    if isinstance(scene, trimesh.Scene):
        for geometry_name, geometry in scene.geometry.items():
            if isinstance(geometry, trimesh.Trimesh):
                mesh = MeshData(
                    vertices=np.array(geometry.vertices),
                    faces=np.array(geometry.faces),
                    normals=np.array(geometry.vertex_normals) if geometry.vertex_normals is not None else None,
                    name=geometry_name,
                )
                data.meshes.append(mesh)
    elif isinstance(scene, trimesh.Trimesh):
        mesh = MeshData(
            vertices=np.array(scene.vertices),
            faces=np.array(scene.faces),
            normals=np.array(scene.vertex_normals) if scene.vertex_normals is not None else None,
        )
        data.meshes.append(mesh)
    
    return data
