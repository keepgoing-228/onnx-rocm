import argparse
import time

import numpy as np
import onnxruntime as ort

parser = argparse.ArgumentParser()
parser.add_argument("--device", type=int, default=0, help="MIGraphX GPU device_id (0-3)")
args = parser.parse_args()

sess = ort.InferenceSession(
    "resnet18.onnx",
    providers=[
        ("MIGraphXExecutionProvider", {"device_id": args.device}),
        "CPUExecutionProvider",
    ],
)
print("實際生效 EP:", sess.get_providers())
print("MIGraphX 選項:", sess.get_provider_options().get("MIGraphXExecutionProvider"))

name = sess.get_inputs()[0].name
x = np.random.rand(1, 3, 224, 224).astype(np.float32)

for i in range(6):
    t = time.perf_counter()
    sess.run(None, {name: x})
    print(f"run {i}: {(time.perf_counter() - t) * 1000:.3f} ms")
