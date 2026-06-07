# PROJECT.md — FBX_AI

## Goals
- AI-powered FBX 3D model analysis, generation, optimization, and rigging
- Toolkit for virtual production pipelines using FBX as the interchange format
- Bridge the gap between AI 3D generation models and production FBX workflows

## In Progress
- [ ] Project scaffolding and repository setup
- [ ] Research phase — mapping FBX + AI landscape

## To Do
- [ ] FBX parser (Autodesk SDK + trimesh fallback)
- [ ] Mesh extraction (vertices, faces, normals, UVs)
- [ ] Skeleton/bone hierarchy extraction
- [ ] Mesh quality metrics
- [ ] UV analysis
- [ ] QA scoring system
- [ ] Mesh decimation / LOD generation
- [ ] Text-to-FBX via TripoSR/Meshy API
- [ ] Image-to-FBX pipeline
- [ ] Auto-rigging (biped skeleton prediction)
- [ ] Batch processing pipeline
- [ ] CLI interface
- [ ] REST API for pipeline integration
- [ ] Unreal Engine import integration

## Done
- [x] GitHub repo created (lcevelik/FBX_AI)
- [x] README.md with full project spec
- [x] PROJECT.md created

## Blocked
(none)

## Releases
(none yet)

## Notes
- FBX is Autodesk's proprietary interchange format — FBX SDK requires license for commercial use
- trimesh can read/write FBX via assimp backend (open source, no SDK needed)
- Open3D provides mesh processing without FBX dependency
- Key Python libs: trimesh, open3d, pyfqmr, pyvista
- 3D generation models (TripoSR, InstantMesh) output OBJ/GLB — need conversion to FBX
- Mixamo provides free auto-rigging API for characters
- Related to existing projects: Unreal GSplat Generator, SplatCloud, FonixFlow
