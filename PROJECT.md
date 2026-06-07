# PROJECT.md — FBX_AI

## Goals
- Extract camera tracking data from FBX files for AI consumption
- Train AI models for camera path prediction, style transfer, and auto-framing
- Write AI-generated camera movements back to production formats (FBX/JSON/WebSocket)
- Bridge virtual production camera tracking with AI-assisted filmmaking

## In Progress
- [ ] Refocusing repo on FBX AI Camera Pipeline (replacing generic FBX+AI scaffold)

## To Do
- [ ] FBX SDK Python bindings — install and test
- [ ] Camera transform extraction from FBX files
- [ ] Data normalization (coordinate alignment, framerate resampling, relative motion)
- [ ] Dataset class for camera movement recordings
- [ ] LSTM/TCN path prediction model
- [ ] 1D Conv Autoencoder style transfer model
- [ ] PPO RL framing agent
- [ ] FBX SDK write-back (create animated camera)
- [ ] JSON/CSV export for Unreal
- [ ] WebSocket streaming to Unreal Live Link
- [ ] Unreal Blueprint / Python Editor Utility for import
- [ ] CLI interface

## Done
- [x] GitHub repo created (lcevelik/FBX_AI)
- [x] Research completed (FBX parsing, normalization, AI architectures, write-back)
- [x] README.md with full pipeline spec
- [x] PROJECT.md created
- [x] Initial idea documented in ideas repo

## Blocked
- FBX SDK installation (requires manual download from Autodesk)
- Training data availability (hours of camera tracking recordings needed)

## Releases
(none yet)

## Notes
- Original idea at: /media/server/Storage/Codebase/ideas/projects/fbx-ai-camera-pipeline.md
- Deep research at: /media/server/Storage/Codebase/ideas/research/2026-06-06-fbx-ai-camera-pipeline-research.md
- FBX SDK NOT on PyPI — must download from Autodesk and install manually
- Quaternions preferred over Euler for AI input (avoid gimbal lock)
- FBX2glTF + pygltflib is a viable open-source fallback
- Key libraries: torch, stable-baselines3, websockets, scipy, open3d
