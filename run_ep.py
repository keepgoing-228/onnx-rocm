import argparse
import time

import numpy as np
import onnxruntime as ort

parser = argparse.ArgumentParser()
parser.add_argument(
    "--device", type=int, default=0, help="MIGraphX GPU device_id (0-3)"
)
parser.add_argument("--fp16", action="store_true", help="enable MIGraphX FP16 mode")
parser.add_argument("--batch", type=int, default=1, help="input batch size")
parser.add_argument("--runs", type=int, default=10, help="number of timed iterations")
args = parser.parse_args()

sess = ort.InferenceSession(
    "resnet18.onnx",
    providers=[
        (
            "MIGraphXExecutionProvider",
            {"device_id": args.device, "migraphx_fp16_enable": int(args.fp16)},
        ),
        "CPUExecutionProvider",
    ],
)
print("實際生效 EP:", sess.get_providers())
print(f"精度: {'FP16' if args.fp16 else 'FP32'} | device_id={args.device} | batch={args.batch}")

name = sess.get_inputs()[0].name
x = np.random.rand(args.batch, 3, 224, 224).astype(np.float32)

times = []
for i in range(args.runs):
    t = time.perf_counter()
    sess.run(None, {name: x})
    dt = (time.perf_counter() - t) * 1000
    times.append(dt)
    print(f"run {i}: {dt:.3f} ms")

# 跳過第 0 次(編譯/暖機)後取平均
steady = times[1:]
avg = sum(steady) / len(steady)
throughput = args.batch * 1000 / avg  # images/sec
print(f"穩定平均 (跳過 run 0, {len(steady)} runs): {avg:.3f} ms")
print(f"吞吐量: {throughput:.1f} images/sec")
