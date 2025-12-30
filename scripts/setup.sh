#!/bin/bash
# =============================================================================
# Setup Edge AI Security Environment
# =============================================================================
# Deskripsi: Setup environment untuk security anomaly detection
# Penggunaan: ./scripts/setup.sh
# =============================================================================

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${GREEN}=== Setting up Edge AI Security ===${NC}"
echo ""

# Create virtual environment
if [ ! -d "venv" ]; then
    echo -e "${YELLOW}Creating virtual environment...${NC}"
    python3 -m venv venv
fi

source venv/bin/activate

echo -e "${YELLOW}Installing dependencies...${NC}"

pip install --upgrade pip

# ML dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu 2>/dev/null || \
    pip install torch torchvision

pip install ultralytics
pip install opencv-python-headless
pip install numpy
pip install onnxruntime
pip install tqdm
pip install pyyaml

# Create directories
echo -e "${YELLOW}Creating directories...${NC}"

mkdir -p models/{onnx,tensorrt}
mkdir -p data/{videos,images}
mkdir -p runs
mkdir -p outputs
mkdir -p configs

# Create config
cat > configs/default.yaml << 'EOF'
# Security Monitoring Configuration

detection:
  model: "yolov8n.pt"
  conf_threshold: 0.5
  classes: [0]  # Person only

motion:
  algorithm: "MOG2"
  history: 500
  min_area: 500

intrusion:
  alert_threshold: 2.0
  zones: []

loitering:
  threshold_seconds: 30
  movement_threshold: 50

camera:
  source: 0
  width: 640
  height: 480
EOF

# Create requirements.txt
cat > requirements.txt << 'EOF'
torch>=2.0.0
torchvision>=0.15.0
ultralytics>=8.0.0
opencv-python-headless>=4.8.0
numpy>=1.24.0
onnxruntime>=1.15.0
tqdm>=4.65.0
pyyaml>=6.0
EOF

echo ""
echo -e "${GREEN}=== Setup Complete! ===${NC}"
echo ""
echo "Next steps:"
echo "  1. Download model: ./scripts/download_models.sh"
echo "  2. Run monitoring: ./scripts/run_inference.sh"
