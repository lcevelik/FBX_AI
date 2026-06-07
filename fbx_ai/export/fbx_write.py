"""
FBX Write-Back — Generate FBX files with AI-generated camera animations.

Uses Autodesk FBX SDK to create FbxCamera nodes with animated transforms.
"""

import math
from pathlib import Path

import numpy as np


def create_fbx_with_camera(
    output_path: str,
    keyframes: list[dict],
    camera_name: str = "AI_Generated_Camera",
    fps: int = 30,
) -> str:
    """
    Generate FBX file with animated camera.
    
    Args:
        output_path: Path to write FBX file
        keyframes: List of dicts with 'frame', 'position', 'rotation', 'fov'
        camera_name: Name for the camera node
        fps: Frames per second
    
    Returns:
        Path to created FBX file
    """
    try:
        import fbx
    except ImportError:
        raise ImportError(
            "Autodesk FBX SDK required. Download from: "
            "https://www.autodesk.com/developer-network/platform-technologies/fbx-sdk"
        )
    
    manager = fbx.FbxManager.Create()
    scene = fbx.FbxScene.Create(manager, "AICameraScene")
    
    # Create camera
    camera = fbx.FbxCamera.Create(scene, camera_name)
    camera_node = scene.GetRootNode()
    camera_node.AddChild(camera)
    
    # Set camera properties
    camera.SetApertureMode(fbx.FbxCamera.eVerticalAperture)
    camera.SetAperture(0.66)
    camera.SetAspectRatioMode(fbx.FbxCamera.eWindowSize)
    
    # Create animation stack
    anim_stack = fbx.FbxAnimStack.Create(scene, "CameraAnimation")
    anim_layer = fbx.FbxAnimLayer.Create(scene, "BaseLayer")
    anim_stack.AddMember(anim_layer)
    
    # Add keyframes for position (LclTranslation)
    _add_transform_keyframes(
        camera_node.LclTranslation,
        anim_layer,
        keyframes,
        "position",
        fps,
    )
    
    # Add keyframes for rotation (LclRotation)
    _add_transform_keyframes(
        camera_node.LclRotation,
        anim_layer,
        keyframes,
        "rotation",
        fps,
    )
    
    # Add keyframes for FOV
    _add_fov_keyframes(camera, anim_layer, keyframes, fps)
    
    # Save
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    saver = fbx.FbxExporter.Create(manager, "")
    if not saver.Initialize(output_path, -1, manager.GetIOSettings()):
        raise RuntimeError(f"Failed to initialize FBX exporter: {output_path}")
    
    saver.Export(scene)
    saver.Destroy()
    manager.Destroy()
    
    return output_path


def _add_transform_keyframes(
    curve_node,
    anim_layer,
    keyframes: list[dict],
    attr_name: str,
    fps: int,
):
    """Add keyframes to a transform curve node."""
    import fbx
    
    for axis in range(3):
        curve = curve_node.GetCurve(axis)
        if not curve:
            curve = curve_node.CreateCurve(anim_layer)
        
        curve.SetTangentMode(fbx.FbxAnimCurve.eTangentTCB)
        
        for kf in keyframes:
            time = fbx.FbxTime()
            time.SetFrame(kf["frame"], fps)
            
            value = kf[attr_name][axis]
            
            # Convert quaternions to Euler for FBX (if rotation)
            if attr_name == "rotation" and len(kf["rotation"]) == 4:
                # Quaternion to Euler conversion
                w, x, y, z = kf["rotation"]
                value = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
                if axis == 0:
                    value = math.degrees(math.asin(2 * (w * y - z * x)))
                elif axis == 2:
                    value = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
            
            key_index = curve.KeyAdd(time)
            curve.SetKeyValue(key_index, value)


def _add_fov_keyframes(
    camera,
    anim_layer,
    keyframes: list[dict],
    fps: int,
):
    """Add FOV keyframes to camera."""
    import fbx
    
    curve = camera.FieldOfView.GetCurve(anim_layer)
    if not curve:
        curve = camera.FieldOfView.CreateCurve(anim_layer)
    
    curve.SetTangentMode(fbx.FbxAnimCurve.eTangentTCB)
    
    for kf in keyframes:
        time = fbx.FbxTime()
        time.SetFrame(kf["frame"], fps)
        
        key_index = curve.KeyAdd(time)
        curve.SetKeyValue(key_index, kf["fov"])
