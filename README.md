# Edge AI Security - Anomaly Detection for Surveillance

Real-time security monitoring dengan motion detection, intrusion detection, dan loitering detection untuk surveillance applications.

## Current Status (Updated: 2025-12-30)

| Component | Status | Details |
|-----------|--------|---------|
| Person Detection | **COMPLETED** | yolov8n_person.pt |
| ONNX Export | **PENDING** | Need to export to ONNX |
| INT8 Compression | **COMPLETED** | yolov8n_security_int8.onnx (3.4 MB) |
| FP16 Compression | **COMPLETED** | yolov8n_security_fp16.onnx (6.2 MB) |
| DeepSort Tracking | **READY** | Tracker models available |
| TensorRT Conversion | **PENDING** | To be done on Jetson Nano |
| Jetson Deployment | **READY** | Scripts available |

### Model Files
```
models/
├── weights/
│   └── yolov8n_person.pt (6.3 MB) - Person detector
└── deepsort/ - Tracking models

# Compressed versions in edge-ai-deployment/models/compressed/
├── fp16/yolov8n_security_fp16.onnx (6.2 MB)
└── int8/yolov8n_security_int8.onnx (3.4 MB)
```

## Features

- **Motion Detection**: Background subtraction untuk mendeteksi gerakan
- **Intrusion Detection**: Zone-based alert untuk area terlarang
- **Loitering Detection**: Tracking orang yang tinggal terlalu lama
- **Multi-person Tracking**: Centroid-based tracking
- **Real-time Alerts**: Visual dan logging alerts

## Quick Start

```bash
# 1. Setup environment
./scripts/setup.sh

# 2. Download models
./scripts/download_models.sh

# 3. Run monitoring
./scripts/run_inference.sh
```

## Project Structure

```
edge-ai-security/
├── src/
│   ├── models/
│   │   └── anomaly_detection/
│   │       ├── motion_detector.py    # Motion detection
│   │       ├── intrusion_detector.py # Zone intrusion
│   │       └── loitering_detector.py # Loitering detection
│   └── inference/
│       └── security_pipeline.py      # Combined pipeline
├── scripts/
│   ├── setup.sh                      # Environment setup
│   ├── download_models.sh            # Download models
│   ├── export_onnx.sh                # Export to ONNX
│   ├── convert_tensorrt.sh           # Convert to TensorRT
│   └── run_inference.sh              # Run monitoring
└── README.md
```

## Detection Types

### Motion Detection
- Background subtraction (MOG2/KNN)
- Sensitivity levels: None, Low, Medium, High
- Configurable min area threshold

### Intrusion Detection
- Define polygon zones
- Alert when person enters zone
- Configurable alert delay

### Loitering Detection
- Track individuals over time
- Alert when staying too long (default: 30s)
- Movement threshold to determine loitering

## Scripts Usage

### Setup
```bash
./scripts/setup.sh
```

### Download Models
```bash
./scripts/download_models.sh
```

### Run Monitoring
```bash
# Webcam
./scripts/run_inference.sh

# Video file
./scripts/run_inference.sh --source video.mp4

# Disable specific detection
./scripts/run_inference.sh --no-loitering

# Custom loiter time
./scripts/run_inference.sh --loiter-time 60
```

## Controls

| Key | Action |
|-----|--------|
| `q` | Quit |
| `r` | Reset background model |
| `z` | Add zone (click 4 points) |
| `c` | Clear all zones |
| `s` | Screenshot |

## Zone Setup

1. Press `z` to start adding zone
2. Click 4 points to define polygon
3. Zone will be automatically added
4. Press `c` to clear zones

## Configuration

Edit `configs/default.yaml`:

```yaml
motion:
  algorithm: "MOG2"
  min_area: 500

intrusion:
  alert_threshold: 2.0

loitering:
  threshold_seconds: 30
```

## Algorithms

### Background Subtraction (MOG2)
- Gaussian Mixture Model
- Good for outdoor/changing light
- Automatic shadow detection

### Centroid Tracking
- Simple distance-based matching
- Tracks position history
- Movement analysis for loitering

## Workflow

```
┌─────────────────────────────────────────────────────┐
│                    SETUP                             │
├─────────────────────────────────────────────────────┤
│  1. Setup: ./scripts/setup.sh                       │
│  2. Download: ./scripts/download_models.sh          │
│  3. Export: ./scripts/export_onnx.sh (optional)     │
└─────────────────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────┐
│                  MONITORING                          │
├─────────────────────────────────────────────────────┤
│  4. Run: ./scripts/run_inference.sh                 │
│  5. Add zones with 'z' key                          │
│  6. Monitor alerts                                  │
└─────────────────────────────────────────────────────┘
```

## Alert Types

| Alert | Severity | Trigger |
|-------|----------|---------|
| High Motion | High | Large movement detected |
| Intrusion | High | Person in restricted zone |
| Loitering | Medium | Person stationary > 30s |

## Requirements

- Python 3.8+
- OpenCV
- YOLOv8 (optional, for person detection)

### For Jetson
- JetPack 4.6+
- TensorRT 8.x

## License

MIT License
