# FBX_AI — AI Camera Pipeline for Virtual Production

**Status:** 🚀 Active
**Tags:** #fbx #ai #camera-tracking #virtual-production #lstm #reinforcement-learning #motion-capture

## What Is This?

A pipeline that extracts camera tracking data from FBX files, normalizes it for AI consumption, trains models to predict/style-transfer/compose camera movements, and writes results back to production formats (FBX/JSON/CSV/WebSocket).

## Why

Live tracking data from camera systems (Mo-Sys, Stype, Ncam) produces rich motion patterns. An AI trained on this data can:
- **Autocomplete** camera paths from partial input
- **Add organic human imperfections** to robotic camera moves
- **Automatically frame and track subjects** using reinforcement learning

This bridges the gap between manual camera operation and AI-assisted virtual production.

---

## Pipeline Architecture

```
FBX Files (tracking data)
    │
    ▼
┌─────────────────────────┐
│  1. Parse & Extract     │  FBX SDK → camera transforms per frame
│  2. Normalize           │  Coordinate align, resample, relative motion
│  3. AI Models           │  LSTM/TCN, Autoencoder, PPO
│  4. Write Back          │  FBX / JSON / CSV / WebSocket → Unreal
└─────────────────────────┘
```

---

## Core Modules

### 1. FBX Parser — Camera Data Extraction
Extract animated camera transforms from FBX files using Autodesk FBX SDK.

**Extract per frame (t):**
- Position: Translation vectors (X, Y, Z)
- Rotation: Quaternion (W, X, Y, Z) — preferred over Euler to avoid gimbal lock
- Lens: Focal Length, FOV, Aperture

**Tools:** Autodesk FBX Python SDK, FBX2glTF + pygltflib (fallback)

### 2. Data Normalization
- **Coordinate Alignment** — Maya Y-up → Unreal Z-up
- **Framerate Resampling** — Resample to fixed FPS (24/30/60) for uniform Δt
- **Relative Positioning** — Convert absolute world-space to relative velocity vectors (ΔX, ΔY, ΔZ)

### 3. AI Models

#### A. Camera Motion Autocomplete (LSTM/TCN)
Feed first 50 frames → generate next 200 frames.
- Input: (Batch, Seq_Length, 11 features) — [X, Y, Z, Qx, Qy, Qz, Qw, FOV, focal_length, velocity_xyz]
- Loss: MSE against ground-truth FBX path

#### B. Style Transfer (1D Conv Autoencoder / Diffusion)
"Make this robotic move look handheld"
- Add realistic high-frequency noise profiles from real tracker logs
- Train on pristine vs handheld motion pairs

#### C. Framing & Composition Agent (PPO RL)
Auto-track actor within 3D scene.
- Input: Actor position + camera's current transform matrix
- Reward: Keep actor in "Rule of Thirds" bounding box + minimize erratic accelerations

### 4. Write Back to Production
- **JSON/CSV** — Parse in Unreal via Blueprint/Python
- **FBX SDK** — Create FbxCamera, bind FbxAnimCurve, inject keyframes
- **WebSocket** — Real-time streaming to Unreal Live Link
- **Unreal Python** — Editor Utility for Level Sequence import

---

## Tech Stack

| Component | Tool |
|-----------|------|
| FBX Parsing | Autodesk FBX SDK (Python), FBX2glTF + pygltflib |
| Normalization | NumPy, SciPy (interpolation) |
| Path Prediction | PyTorch LSTM/TCN |
| Style Transfer | PyTorch 1D Conv Autoencoder / DDPM |
| Framing Agent | Stable-Baselines3 PPO + Gymnasium |
| Streaming | websockets (asyncio) |
| UE Integration | Live Link, Level Sequence, Blueprint, Python Editor Utility |
| Visualization | OpenCV, matplotlib |

---

## Project Structure

```
FBX_AI/
├── fbx_ai/
│   ├── __init__.py
│   ├── cli.py                  # CLI entry point
│   ├── parser/                 # FBX camera extraction
│   │   ├── fbx_sdk.py          # Autodesk FBX SDK parser
│   │   ├── gltf_fallback.py    # FBX2glTF + pygltflib fallback
│   │   └── models.py           # Dataclasses for camera data
│   ├── normalize/              # Data normalization
│   │   ├── coordinates.py      # Coordinate system conversion
│   │   ├── resample.py         # Framerate resampling
│   │   ├── relative.py         # Relative motion vectors
│   │   └── features.py         # Feature vector assembly
│   ├── models/                 # AI models
│   │   ├── path_predictor.py   # LSTM/TCN camera path prediction
│   │   ├── style_transfer.py   # 1D Conv Autoencoder / Diffusion
│   │   └── framing_agent.py    # PPO RL framing agent
│   ├── export/                 # Write back to production
│   │   ├── fbx_write.py        # FBX SDK write-back
│   │   ├── json_export.py      # JSON/CSV export
│   │   ├── websocket_stream.py # Real-time WebSocket streaming
│   │   └── unreal_import.py    # Unreal Engine import helpers
│   ├── training/               # Training pipeline
│   │   ├── dataset.py          # Dataset loading & splitting
│   │   ├── train_predictor.py  # Train path prediction model
│   │   ├── train_style.py      # Train style transfer model
│   │   └── train_framing.py    # Train RL framing agent
│   └── utils/
│       └── visualization.py    # Plot camera paths, compare motions
├── tests/
├── examples/
├── data/                       # Sample FBX files, training data
├── docs/
├── requirements.txt
├── setup.py
├── PROJECT.md
└── README.md
```

---

## Roadmap

### Phase 1 — Foundation (Week 1-2)
- [ ] Install FBX SDK, test Python bindings
- [ ] FBX parser that extracts camera transforms
- [ ] Data normalization pipeline (coordinate align, resample, relative motion)
- [ ] Export to JSON/CSV
- [ ] CLI: `fbx_ai extract camera.fbx`

### Phase 2 — Data Collection (Week 3-4)
- [ ] Record training data from tracking system
- [ ] Build dataset of camera movements (label: handheld, crane, dolly, etc.)
- [ ] Create train/val/test splits
- [ ] Dataset class for PyTorch DataLoader

### Phase 3 — Model Training (Week 5-8)
- [ ] Train path prediction model (LSTM/TCN)
- [ ] Train style transfer model (Autoencoder or Diffusion)
- [ ] Evaluate on held-out test sequences
- [ ] Training metrics dashboard

### Phase 4 — Integration (Week 9-10)
- [ ] Inference pipeline (input partial path → output full path)
- [ ] WebSocket streaming to Unreal
- [ ] Unreal Blueprint for real-time camera control
- [ ] Level Sequence import script

### Phase 5 — Refinement (Week 11-12)
- [ ] RL framing agent training
- [ ] A/B testing with human operators
- [ ] Performance optimization for real-time
- [ ] Documentation & examples

---

## Open Questions

- Which tracking system produces the input FBX files? (Mo-Sys, Stype, tracked lens encoders?)
- Target production environment — Unreal, Unity, or DCC tools?
- Real-time inference or offline batch processing?
- Training dataset size — how many hours of tracking data are available?
- Should the model output be validated against cinematographic rules automatically?
- Integration with existing virtual production stages (LED walls, genlock)?

---

## Related Projects

- **FonixFlow** — AI-powered virtual production platform
- **FonixFlow Tracker Setup** — UE plugin for camera tracking (Live Link)
- **Ultimatte** — BMD Ultimatte 12 control

## References

- Autodesk FBX SDK Documentation
- LSTM/TCN papers on motion prediction
- PPO implementations for camera control
- Diffusion models for motion style transfer
- Mo-Sys StarTracker, Stype RedSpy, Ncam Reality
