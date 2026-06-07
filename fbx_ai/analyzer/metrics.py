"""
Mesh Quality Metrics — Compute quality scores for 3D meshes.

Metrics:
- Triangle quality (aspect ratio, area)
- Manifold check (watertight, edge sharing)
- Normal consistency
- Bounding box / volume
- UV coverage and overlap
"""

import numpy as np
from scipy.spatial import ConvexHull
from .parser import MeshData


def compute_mesh_metrics(mesh: MeshData) -> dict:
    """Compute comprehensive quality metrics for a mesh."""
    metrics = {}
    
    # Basic stats
    metrics["vertex_count"] = mesh.vertex_count
    metrics["face_count"] = mesh.face_count
    metrics["triangle_count"] = mesh.triangle_count
    
    # Bounding box
    bbox_min = mesh.vertices.min(axis=0)
    bbox_max = mesh.vertices.max(axis=0)
    bbox_size = bbox_max - bbox_min
    metrics["bounding_box"] = {
        "min": bbox_min.tolist(),
        "max": bbox_max.tolist(),
        "size": bbox_size.tolist(),
        "diagonal": float(np.linalg.norm(bbox_size)),
    }
    
    # Volume (approximate via convex hull)
    try:
        if mesh.vertex_count >= 4:
            hull = ConvexHull(mesh.vertices)
            metrics["convex_hull_volume"] = float(hull.volume)
            metrics["convex_hull_area"] = float(hull.area)
    except Exception:
        metrics["convex_hull_volume"] = None
        metrics["convex_hull_area"] = None
    
    # Triangle quality
    if mesh.face_count > 0:
        tri_metrics = _triangle_quality(mesh)
        metrics["triangle_quality"] = tri_metrics
    
    # Manifold check
    manifold = _check_manifold(mesh)
    metrics["manifold"] = manifold
    
    # Normal consistency
    if mesh.normals is not None:
        metrics["normal_consistency"] = _check_normal_consistency(mesh)
    
    return metrics


def _triangle_quality(mesh: MeshData) -> dict:
    """Compute triangle quality metrics."""
    verts = mesh.vertices
    faces = mesh.faces
    
    # Get triangle vertices
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    
    # Edge lengths
    e0 = np.linalg.norm(v1 - v2, axis=1)
    e1 = np.linalg.norm(v0 - v2, axis=1)
    e2 = np.linalg.norm(v0 - v1, axis=1)
    
    # Semi-perimeter
    s = (e0 + e1 + e2) / 2.0
    
    # Area (Heron's formula)
    area = np.sqrt(np.maximum(s * (s - e0) * (s - e1) * (s - e2), 0.0))
    
    # Aspect ratio (longest edge / shortest altitude)
    longest_edge = np.maximum(np.maximum(e0, e1), e2)
    shortest_altitude = 2.0 * area / np.maximum(longest_edge, 1e-10)
    aspect_ratio = longest_edge / np.maximum(shortest_altitude, 1e-10)
    
    # Quality score (0-1, 1 = equilateral)
    # Equilateral triangle has aspect ratio ~1.15
    quality = np.clip(1.15 / np.maximum(aspect_ratio, 1.15), 0, 1)
    
    return {
        "mean_area": float(np.mean(area)),
        "min_area": float(np.min(area)),
        "max_area": float(np.max(area)),
        "mean_aspect_ratio": float(np.mean(aspect_ratio)),
        "max_aspect_ratio": float(np.max(aspect_ratio)),
        "mean_quality": float(np.mean(quality)),
        "min_quality": float(np.min(quality)),
        "degenerate_count": int(np.sum(area < 1e-10)),
    }


def _check_manifold(mesh: MeshData) -> dict:
    """Check mesh manifold properties."""
    faces = mesh.faces
    
    # Count edge occurrences
    edges = {}
    for face in faces:
        for i in range(len(face)):
            e = tuple(sorted([face[i], face[(i + 1) % len(face)]]))
            edges[e] = edges.get(e, 0) + 1
    
    # Manifold: each edge shared by exactly 2 faces
    non_manifold = sum(1 for count in edges.values() if count != 2)
    boundary = sum(1 for count in edges.values() if count == 1)
    
    return {
        "is_manifold": non_manifold == 0,
        "is_watertight": boundary == 0,
        "non_manifold_edges": non_manifold,
        "boundary_edges": boundary,
        "total_edges": len(edges),
    }


def _check_normal_consistency(mesh: MeshData) -> dict:
    """Check if normals are consistent (outward-facing)."""
    if mesh.normals is None:
        return {"consistent": None}
    
    # Simple check: average normal direction relative to face center
    verts = mesh.vertices
    faces = mesh.faces
    normals = mesh.normals
    
    # Face centers
    centers = verts[faces].mean(axis=1)
    
    # Average normal per face (average of vertex normals)
    face_normals = normals[faces].mean(axis=1)
    face_normals = face_normals / (np.linalg.norm(face_normals, axis=1, keepdims=True) + 1e-10)
    
    # Dot product with face center direction (should be positive for outward normals)
    center_dirs = centers / (np.linalg.norm(centers, axis=1, keepdims=True) + 1e-10)
    dots = np.sum(face_normals * center_dirs, axis=1)
    
    consistent_ratio = np.mean(dots > 0)
    
    return {
        "consistent": consistent_ratio > 0.5,
        "outward_ratio": float(consistent_ratio),
    }
