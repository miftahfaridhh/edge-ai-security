#!/bin/bash
# =============================================================================
# Export Security Model to ONNX
# =============================================================================
# Deskripsi: Export YOLOv8 person detector ke ONNX
# Penggunaan: ./scripts/export_onnx.sh
# =============================================================================

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

WEIGHTS="models/pytorch/yolov8n.pt"
OUTPUT_DIR="models/onnx"

while [[ $# -gt 0 ]]; do
    case $1 in
        --weights)
            WEIGHTS="$2"
            shift 2
            ;;
        --output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [--weights PATH] [--output DIR]"
            exit 0
            ;;
        *)
            shift
            ;;
    esac
done

mkdir -p "$OUTPUT_DIR"

echo -e "${GREEN}=== Exporting to ONNX ===${NC}"
echo ""

if [ ! -f "$WEIGHTS" ]; then
    # Try to find any yolo weights
    WEIGHTS=$(find models -name "yolov8*.pt" | head -1)
fi

if [ -z "$WEIGHTS" ] || [ ! -f "$WEIGHTS" ]; then
    echo -e "${RED}No weights found. Run ./scripts/download_models.sh first${NC}"
    exit 1
fi

echo "Exporting: $WEIGHTS"

python << PYTHON_SCRIPT
from ultralytics import YOLO

model = YOLO("$WEIGHTS")
model.export(format="onnx", opset=12, simplify=True)
print("Export complete!")
PYTHON_SCRIPT

# Move to output
ONNX_FILE="${WEIGHTS%.*}.onnx"
if [ -f "$ONNX_FILE" ]; then
    mv "$ONNX_FILE" "$OUTPUT_DIR/person_detector.onnx"
    echo -e "${GREEN}Saved: $OUTPUT_DIR/person_detector.onnx${NC}"
fi

echo ""
echo -e "${GREEN}=== Export Complete! ===${NC}"
echo ""
ls -lh "$OUTPUT_DIR"/*.onnx 2>/dev/null
