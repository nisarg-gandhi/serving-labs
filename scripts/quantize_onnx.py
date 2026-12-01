import os
from onnxruntime.quantization import QuantType, quantize_dynamic

SRC = "models/distilbert-sst2.onnx"
DEST = "models/distilbert-sst2-int8.onnx"

quantize_dynamic(SRC, DEST, weight_type=QuantType.QInt8)

for path in (SRC, DEST):
    print(f"{path}: {os.path.getsize(path) / 1e6:.1f} MB")