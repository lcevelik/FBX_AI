"""
FBX SDK Camera Parser — Extract camera transforms from FBX files.

Requires: Autodesk FBX SDK (manual install from Autodesk)
Fallback: FBX2glTF + pygltflib
"""

import math
from pathlib import Path
from typing import Optional

import numpy as np

from .models import CameraFrame, CameraClip


def parse_fbx_cameras(file_path: str, fps: float = 30.0) -> list[CameraClip]:
    """
    Parse FBX file and extract all camera animation clips.
    
    Tries FBX SDK first, falls back to FBX2glTF.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"FBX file not found: {file_path}")
    
    try:
        return _parse_with_fbx_sdk(file_path, fps)
    except ImportError:
        print("FBX SDK not available, trying FBX2glTF fallback...")
        return _parse_with_gltf_fallback(file_path, fps)
    except Exception as e:
        print(f"FBX SDK error: {e}, trying FBX2glTF fallback...")
        return _parse_with_gltf_fallback(file_path, fps)


def _parse_with_fbx_sdk(file_path: str, fps: float) -> list[CameraClip]:
    """Parse FBX using Autodesk FBX SDK Python bindings."""
    import fbx
    
    manager = fbx.FbxManager.Create()
    scene = fbx.FbxScene.Create(manager, "")
    
    importer = fbx.FbxImporter.Create(manager, "")
    if not importer.Initialize(file_path, -1, manager.GetIOSettings()):
        raise RuntimeError(f"Failed to initialize FBX importer: {file_path}")
    
    importer.Import(scene)
    importer.Destroy()
    
    # Get animation evaluator
    evaluator = scene.GetAnimationEvaluator()
    
    # Find all camera nodes
    cameras = _find_cameras(scene.GetRootNode())
    
    clips = []
    for cam_node in cameras:
        clip = _extract_camera_animation(scene, cam_node, evaluator, fps)
        if clip and clip.frame_count > 0:
            clips.append(clip)
    
    manager.Destroy()
    return clips


def _find_cameras(node) -> list:
    """Recursively find all camera nodes in the scene graph."""
    import fbx
    
    cameras = []
    for i in range(node.GetChildCount()):
        child = node.GetChild(i)
        attr = child.GetNodeAttribute()
        
        if attr and attr.GetAttributeType() == fbx.FbxNodeAttribute.eCamera:
            cameras.append(child)
        
        cameras.extend(_find_cameras(child))
    
    return cameras


def _extract_camera_animation(scene, cam_node, evaluator, fps: float) -> Optional[CameraClip]:
    """Extract animation curves from a camera node."""
    import fbx
    
    cam_attr = cam_node.GetNodeAttribute()
    cam_name = cam_node.GetName()
    
    # Get time range from animation stack
    anim_stack = scene.GetSrcObject(fbx.FbxAnimStack, 0)
    if not anim_stack:
        return None
    
    local_start = anim_stack.GetLocalTimeSpan().GetStart()
    local_stop = anim_stack.GetLocalTimeSpan().GetStop()
    
    start_frame = local_start.GetFrameCount()
    stop_frame = local_stop.GetFrameCount()
    
    clip = CameraClip(name=cam_name, fps=fps)
    
    for frame_num in range(start_frame, stop_frame + 1):
        time = fbx.FbxTime()
        time.SetFrame(frame_num, int(fps))
        
        # Evaluate transform at this frame
        transform = evaluator.GetNodeGlobalTransform(cam_node, time)
        
        # Extract position (translation)
        translation = transform.GetT()
        position = np.array([translation[0], translation[1], translation[2]])
        
        # Extract rotation as quaternion
        rotation = transform.GetQ()
        quat = np.array([rotation[3], rotation[0], rotation[1], rotation[2]])  # WXYZ
        
        # Also get Euler for reference
        euler_rad = rotation.ToEuler(fbx.FbxEuler.eEulerOrderYXZ)
        euler_deg = np.array([
            math.degrees(euler_rad[0]),
            math.degrees(euler_rad[1]),
            math.degrees(euler_rad[2]),
        ])
        
        # FOV
        fov = cam_attr.FieldOfView.Get()
        
        frame = CameraFrame(
            frame=frame_num,
            time_sec=time.GetSecondDouble(),
            position=position,
            rotation_quat=quat,
            rotation_euler=euler_deg,
            fov=fov,
            focal_length=cam_attr.FocalLength.Get() if cam_attr.FocalLength.IsValid() else None,
            aperture=cam_attr.Aperture.Get() if cam_attr.Aperture.IsValid() else None,
        )
        clip.frames.append(frame)
    
    return clip


def _parse_with_gltf_fallback(file_path: str, fps: float) -> list[CameraClip]:
    """
    Fallback: Convert FBX → glTF via FBX2glTF, then parse glTF.
    
    Requires: FBX2glTF binary installed, pygltflib
    """
    import subprocess
    import tempfile
    
    try:
        import pygltflib
    except ImportError:
        raise ImportError("pygltflib required for glTF fallback. Install with: pip install pygltflib")
    
    # Convert FBX to glTF
    gltf_path = Path(tempfile.mktemp(suffix=".gltf"))
    
    result = subprocess.run(
        ["FBX2glTF", "--input", file_path, "--output", str(gltf_path)],
        capture_output=True,
        text=True,
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"FBX2glTF conversion failed: {result.stderr}")
    
    # Parse glTF
    gltf = pygltflib.GLTF2().load(str(gltf_path))
    
    # Extract camera and animation data from glTF
    clips = _extract_cameras_from_gltf(gltf, file_path, fps)
    
    # Cleanup
    gltf_path.unlink(missing_ok=True)
    
    return clips


def _extract_cameras_from_gltf(gltf, original_path: str, fps: float) -> list[CameraClip]:
    """Extract camera animations from a glTF scene."""
    clips = []
    
    # glTF cameras
    if not gltf.cameras:
        return clips
    
    for i, camera in enumerate(gltf.cameras):
        clip = CameraClip(
            name=camera.name or f"camera_{i}",
            fps=fps,
        )
        
        # Find animation targeting this camera's node
        # (glTF animation accessors → node transforms)
        # Implementation depends on glTF structure
        
        clips.append(clip)
    
    return clips
