# AeroTwin: Physics-Informed Neural Network Digital Twin Platform

## 1. Abstract & Motivation
AeroTwin is a scientific machine learning and digital twin platform for 3D transient heat conduction in gas-turbine blades. By embedding the governing partial differential equation (PDE), boundary operators, and thermophysical material laws directly into PyTorch neural networks, AeroTwin enables geometry-aware forward thermal prediction, inverse parameter discovery with uncertainty quantification, and GPU-accelerated inference on consumer CUDA hardware (NVIDIA GeForce RTX 2050, 4 GB VRAM).

## 2. Mathematical Formulation
The platform models 3D transient heat conduction over a validated watertight turbine blade domain $\Omega \subset \mathbb{R}^3$:

$$\nabla \cdot \left( k(\mathbf{x}, T) \nabla T \right) + Q(\mathbf{x}, t, T) = \rho c_p(T) \frac{\partial T}{\partial t}$$

Supported boundary conditions on $\partial \Omega$ (classified into `blade_root`, `blade_tip`, `leading_edge`, `trailing_edge`, `pressure_surface`, `suction_surface`, and `cooling_channel`):
- **Dirichlet:** $T = T_D$
- **Neumann:** $-k \frac{\partial T}{\partial n} = q''$
- **Robin (Convective):** $-k \frac{\partial T}{\partial n} = h (T - T_\infty)$
- **Radiative:** $-k \frac{\partial T}{\partial n} = \varepsilon \sigma (T^4 - T_{\text{surr}}^4)$

## 3. System Architecture & Diagrams

### 3.1 System Architecture
```mermaid
flowchart LR
    UI["React + Three.js Frontend"] -->|REST / Binary zlib / SSE| API["FastAPI Backend"]
    API --> Queue["Bounded GPU Job Queue (max_workers=1)"]
    Queue --> Geo["Geometry Pipeline (Trimesh / Meshio)"]
    Queue --> PINN["AdvancedThermalPINN + Physics"]
    API --> DB["SQLite MetadataStore"]
    API --> Art["Artefact Storage (.pth, .stl, .npz)"]
```

### 3.2 PINN Training & Validation Pipeline
```mermaid
flowchart TD
    G["Watertight Blade Mesh"] --> S["Adaptive Interior + Boundary Sampling"]
    M["Material Library (Inconel 718, Ti-6Al-4V, ...)"] --> L["Dimensionless PDE + BC Residuals"]
    S --> L
    L --> T["Adam + CosineLR + GradClip + RAR + L-BFGS"]
    T --> V["3-Level Validation: Analytical / 3D Tet FVM / Generalisation"]
```

### 3.3 Data Model (SQLite Entity Relationship)
```mermaid
erDiagram
    GEOMETRIES ||--o{ SIMULATIONS : defines
    SIMULATIONS ||--o{ JOBS : executes
    SIMULATIONS ||--o{ SENSOR_READINGS : monitors
```

## 4. Hardware & Software Environment
- **GPU:** NVIDIA GeForce RTX 2050 (4 GB VRAM), CUDA 12.8 (`torch 2.11.0+cu128`)
- **Python:** 3.11.9 (`backend/venv`)
- **Frontend:** React 19.3, Vite 8.4, Three.js 0.187, React Three Fiber 9.8, Recharts 3.11

## 5. Development & Production Execution (Windows PowerShell)

### Backend API
```powershell
cd "D:\New folder\infotech\AeroTwin\backend"
.\venv\Scripts\uvicorn.exe api.main:app --host 0.0.0.0 --port 8000
```

### Frontend Workspace
```powershell
cd "D:\New folder\infotech\AeroTwin\frontend"
npm run dev
```

### Automated Test Suite
```powershell
cd "D:\New folder\infotech\AeroTwin\backend"
.\venv\Scripts\python.exe -m pytest -v

cd "D:\New folder\infotech\AeroTwin\frontend"
npm run build
node src/utils/thermal.test.mjs
```

## 6. Known Limitations & Scientific Scope
1. **No Thermoelastic Stress:** AeroTwin solves thermal conduction only; mechanical stress/strain is not claimed or computed.
2. **No Full CFD:** Convective heat transfer uses prescribed heat transfer coefficients ($h$) rather than coupled Navier-Stokes fluid flow.
3. **Synthetic / Replayed Sensors:** Sensor streams are explicitly tagged as `synthetic_stream` or `csv_replay` until connected to physical instrumentation.
4. **STEP CAD Support:** `.step`/`.stp` ingestion requires an external OpenCASCADE/Gmsh installation (`pip install gmsh`); `.stl`, `.obj`, `.vtk`, and `.ply` work out of the box.
5. **Not Industrially Certified:** This platform is a research and engineering digital twin prototype, not safety-critical certified software.
