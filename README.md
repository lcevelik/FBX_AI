# FBX_AI — AI-Powered FBX 3D Model Intelligence

**Status:** 🚀 Active
**Tags:** #fbx #ai #3d-models #virtual-production #unreal-engine

## What Is This?

A toolkit for using AI/ML with FBX 3D model files — analyzing, generating, optimizing, and rigging 3D assets automatically. FBX is the industry-standard interchange format (Autodesk Filmbox) used across Maya, 3ds Max, MotionBuilder, Blender, and Unreal Engine. This project brings AI capabilities to the FBX pipeline.

---

## Core Modules

### 1. FBX Analyzer — AI-Powered Model Intelligence
Parse FBX files and extract structured data for AI consumption.

**Capabilities:**
- Extract mesh geometry (vertices, faces, normals, UVs)
- Extract skeleton/bone hierarchy and skinning weights
- Extract animation clips and keyframes
- Extract materials and texture references
- Compute mesh quality metrics (poly count, triangle ratio, manifold check, bounding box)
- Detect mesh issues (degenerate faces, non-manifold edges, flipped normals)
- Generate structured JSON summary of FBX contents

**Use Cases:**
- Automated asset auditing before import to game engine
- Quality gate in asset pipeline (reject bad models)
- Catalog large FBX libraries for search/discovery
- Feed 3D data into LLM for natural language queries ("find all character models with more than 50 bones")

### 2. FBX Generator — Text/Image to FBX
Generate 3D models in FBX format from text prompts or reference images.

**Pipeline:**
```
Text Prompt → LLM Enhancement → 3D Generation → FBX Export
Image Input → Feature Extraction → 3D Reconstruction → FBX Export
```

**Tools & Models:**
- **TripoSR** — Single image to 3D mesh (fast, open source)
- **InstantMesh** — Image to 3D with better geometry
- **Shap-E** (OpenAI) — Text/image to 3D
- **Meshy.ai** — Cloud API, text/image to FBX
- **Tripo3D** — Cloud API with FBX export
- **Point-E / Shap-E** — Point cloud / implicit to mesh

**Export:** Convert generated meshes (OBJ, PLY, GLB) → FBX via trimesh or Autodesk FBX SDK

### 3. FBX Optimizer — AI-Driven LOD & Cleanup
Automatically optimize FBX assets for performance.

**Capabilities:**
- **LOD Generation** — Create Level-of-Detail variants (LOD0→LOD1→LOD2) via mesh decimation
- **Smart Decimation** — AI-guided polygon reduction that preserves visual fidelity
- **Mesh Cleanup** — Remove doubles, fix normals, fill holes, triangulate
- **Material Consolidation** — Merge redundant materials, optimize texture references
- **Skeleton Optimization** — Remove unused bones, simplify bone hierarchy
- **Animation Compression** — Reduce keyframe count while preserving motion quality
- **Batch Processing** — Optimize entire asset libraries in parallel

**Tools:**
- `trimesh` — Python mesh processing
- `pyfqmr` — Fast quadric mesh reduction
- Blender CLI — Batch decimation via `bpy`
- Autodesk FBX SDK — Direct FBX manipulation

### 4. FBX Rigger — AI-Assisted Rigging
Automatically add skeletons and skinning to static meshes.

**Capabilities:**
- **Auto-Rigging** — Predict skeleton placement for characters/props
- **Skinning Weight Prediction** — AI-painted vertex weights
- **Animation Retargeting** — Map animations from one skeleton to another
- **Pose Estimation** — Predict rest pose from mesh geometry

**Tools & Research:**
- **SMPL/SMPL-X** — Body model with learned shape space
- **Mixamo** — Auto-rigging API (Adobe)
- **DeepLocal** — Research on neural rigging
- **MotionRetargeting** — Skeleton mapping algorithms

### 5. FBX QA — Automated Quality Assessment
Score and classify FBX assets using ML models.

**Capabilities:**
- **Geometry Quality Score** — Triangle quality, aspect ratio, planarity
- **UV Quality** — Overlap detection, coverage, seam analysis
- **Material Quality** — PBR compliance, missing textures, resolution check
- **Animation Quality** — Jerkiness, foot sliding, interpenetration detection
- **Comparative Scoring** — Rank multiple FBX variants of same asset
- **Benchmark Dataset** — Build labeled dataset of good/bad FBX assets

---

## Tech Stack

| Component | Tool |
|-----------|------|
| FBX Parsing | `fbx` (Autodesk SDK), `trimesh`, `open3d` |
| Mesh Processing | `trimesh`, `pyfqmr`, `open3d`, `pyvista` |
| 3D Generation | TripoSR, InstantMesh, Meshy API, Tripo3D API |
| ML/Deep Learning | PyTorch, ONNX Runtime |
| FBX Export | Autodesk FBX SDK (Python), `trimesh` export |
| CLI Interface | Click / Typer |
| Batch Processing | multiprocessing, async |
| Visualization | Open3D, matplotlib, trimesh viewer |

---

## Quick Start

```bash
# Install
pip install -r requirements.txt

# Analyze an FBX file
python -m fbx_ai analyze path/to/model.fbx

# Generate FBX from text
python -m fbx_ai generate "a medieval sword with ornate handle" -o sword.fbx

# Optimize FBX for game engine
python -m fbx_ai optimize path/to/heavy_model.fbx --target-tris 10000

# Batch QA on a folder
python -m fbx_ai qa path/to/assets/ --report report.json

# Auto-rig a character
python -m fbx_ai rig path/to/character.obj -o character_rigged.fbx
```

---

## Project Structure

```
FBX_AI/
├── fbx_ai/
│   ├── __init__.py
│   ├── cli.py              # CLI entry point
│   ├── analyzer/           # FBX parsing & analysis
│   │   ├── parser.py       # FBX file parsing
│   │   ├── metrics.py      # Mesh quality metrics
│   │   └── reporter.py     # JSON/HTML reports
│   ├── generator/          # Text/Image → FBX
│   │   ├── text_to_fbx.py  # Text prompt pipeline
│   │   ├── image_to_fbx.py # Image input pipeline
│   │   └── exporters.py    # Format conversion
│   ├── optimizer/          # LOD & cleanup
│   │   ├── decimate.py     # Mesh decimation
│   │   ├── cleanup.py      # Mesh repair
│   │   ├── lod.py          # LOD chain generation
│   │   └── batch.py        # Batch processing
│   ├── rigger/             # Auto-rigging
│   │   ├── skeleton.py     # Skeleton prediction
│   │   ├── skinning.py     # Weight painting
│   │   └── retarget.py     # Animation retargeting
│   ├── qa/                 # Quality assessment
│   │   ├── scorer.py       # Quality scoring
│   │   ├── classifier.py   # Good/bad classification
│   │   └── benchmark.py    # Benchmark dataset tools
│   └── utils/
│       ├── fbx_compat.py   # FBX format compatibility
│       └── mesh_utils.py   # Common mesh operations
├── tests/
├── examples/
├── docs/
├── requirements.txt
├── setup.py
└── README.md
```

---

## Roadmap

### Phase 1 — Foundation (Week 1-2)
- [ ] FBX parser using Autodesk FBX SDK + trimesh fallback
- [ ] Mesh extraction (vertices, faces, normals, UVs)
- [ ] Skeleton/bone hierarchy extraction
- [ ] Basic CLI: `analyze` command
- [ ] JSON output format

### Phase 2 — Analysis & QA (Week 3-4)
- [ ] Mesh quality metrics (triangle quality, manifold check, degenerate detection)
- [ ] UV analysis (overlap, coverage, seam detection)
- [ ] Material audit (PBR compliance, missing textures)
- [ ] QA scoring system
- [ ] HTML report generation

### Phase 3 — Optimization (Week 5-6)
- [ ] Mesh decimation with quality preservation
- [ ] LOD chain generation (auto LOD0→LOD1→LOD2)
- [ ] Mesh cleanup (doubles removal, normal fix, hole filling)
- [ ] Material consolidation
- [ ] Batch processing pipeline

### Phase 4 — Generation (Week 7-8)
- [ ] TripoSR integration for image-to-3D
- [ ] Text-to-3D via API (Meshy/Tripo3D)
- [ ] Generated mesh → FBX export pipeline
- [ ] Basic prompt enhancement with LLM

### Phase 5 — Rigging (Week 9-10)
- [ ] Auto-skeleton prediction for bipeds
- [ ] Skinning weight prediction
- [ ] Animation retargeting between skeletons
- [ ] Mixamo API integration

### Phase 6 — Production (Week 11-12)
- [ ] Batch processing with progress tracking
- [ ] Unreal Engine import integration
- [ ] REST API for pipeline integration
- [ ] Documentation & examples

---

## FBX Format Reference

FBX (Filmbox) key data structures:
- **Mesh** — Polygon geometry with vertices, normals, UVs, vertex colors
- **Skeleton** — Bone hierarchy with parent-child relationships
- **Skin** — Deformer connecting mesh vertices to bones (skinning weights)
- **Animation** — Keyframed curves for bone transforms, morph targets
- **Material** — PBR/Blinn/Phong shaders with texture slots
- **Texture** — Image file references with UV mapping
- **AnimationStack/Layer** — Organized animation clips

---

## Related Projects

- **Unreal GSplat Generator** — Text/image to 3DGS in UE editor
- **SplatCloud** — 3DGS pipeline-as-a-service
- **FonixFlow** — AI-powered virtual production platform
- **filesync** — UE file sync tool

---

## License

MIT
