#!/bin/bash
# =============================================================================
# Download Security Models
# =============================================================================
# Deskripsi: Download pretrained models untuk security monitoring
# Penggunaan: ./scripts/download_models.sh
# =============================================================================

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

OUTPUT_DIR="models"

echo -e "${GREEN}=== Downloading Security Models ===${NC}"
echo ""

mkdir -p "$OUTPUT_DIR"/{pytorch,onnx}

# Download YOLOv8 for person detection
echo -e "${YELLOW}Downloading YOLOv8 for person detection...${NC}"

python << PYTHON_SCRIPT
from ultralytics import YOLO

# Download YOLOv8 models
models = ['yolov8n', 'yolov8s']

for model_name in models:
    print(f"Downloading {model_name}...")
    model = YOLO(f'{model_name}.pt')
    print(f"  Saved: {model_name}.pt")

print("\nModels ready for person detection!")
PYTHON_SCRIPT

# Move to models directory
mv yolov8*.pt "$OUTPUT_DIR/pytorch/" 2>/dev/null || true

echo ""
echo -e "${GREEN}=== Download Complete! ===${NC}"
echo ""
echo "Models:"
ls -lh "$OUTPUT_DIR/pytorch/"*.pt 2>/dev/null || echo "No models found"
echo ""
echo "Note: Security monitoring primarily uses:"
echo "  - Background subtraction (OpenCV) for motion"
echo "  - YOLOv8 for person detection"
echo "  - Custom algorithms for intrusion/loitering"
echo ""
echo "Next: ./scripts/run_inference.sh"
