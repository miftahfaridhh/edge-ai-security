#!/bin/bash
# =============================================================================
# Convert to TensorRT
# =============================================================================
# Deskripsi: Convert ONNX ke TensorRT untuk Jetson
# PENTING: Jalankan di Jetson!
# =============================================================================

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

ONNX_PATH="models/onnx/person_detector.onnx"
OUTPUT_DIR="models/tensorrt"
PRECISION="fp16"

while [[ $# -gt 0 ]]; do
    case $1 in
        --onnx)
            ONNX_PATH="$2"
            shift 2
            ;;
        --precision)
            PRECISION="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [--onnx PATH] [--precision fp16|fp32]"
            echo "NOTE: Run on Jetson!"
            exit 0
            ;;
        *)
            shift
            ;;
    esac
done

mkdir -p "$OUTPUT_DIR"

# Check Jetson
if [ ! -f "/etc/nv_tegra_release" ]; then
    echo -e "${YELLOW}Warning: Not on Jetson${NC}"
    read -p "Continue? (y/n) " -n 1 -r
    echo
    [[ ! $REPLY =~ ^[Yy]$ ]] && exit 0
fi

echo -e "${GREEN}=== Convert to TensorRT ===${NC}"
echo ""

if [ ! -f "$ONNX_PATH" ]; then
    echo -e "${RED}ONNX not found: $ONNX_PATH${NC}"
    exit 1
fi

OUTPUT_PATH="$OUTPUT_DIR/person_detector_${PRECISION}.engine"

python << PYTHON_SCRIPT
import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

builder = trt.Builder(TRT_LOGGER)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, TRT_LOGGER)

print(f"Parsing: $ONNX_PATH")
with open("$ONNX_PATH", 'rb') as f:
    if not parser.parse(f.read()):
        for i in range(parser.num_errors):
            print(f"Error: {parser.get_error(i)}")
        exit(1)

config = builder.create_builder_config()
config.max_workspace_size = 1024 * 1024 * 1024

if "$PRECISION" == "fp16" and builder.platform_has_fast_fp16:
    config.set_flag(trt.BuilderFlag.FP16)
    print("Using FP16")

print("Building engine...")
engine = builder.build_engine(network, config)

if engine:
    with open("$OUTPUT_PATH", 'wb') as f:
        f.write(engine.serialize())
    print(f"Saved: $OUTPUT_PATH")
PYTHON_SCRIPT

echo ""
echo -e "${GREEN}=== Conversion Complete! ===${NC}"
ls -lh "$OUTPUT_DIR"/*.engine 2>/dev/null
