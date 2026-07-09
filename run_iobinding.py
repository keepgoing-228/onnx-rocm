# run_iobinding.py
# Same benchmark as run_ep.py, but uses IOBinding to keep data on the GPU.
#
# run_ep.py        : sess.run(None, {name: x_numpy})
#     -> every call copies input host->device (H2D) and output device->host
#        (D2H). Measures realistic end-to-end latency INCLUDING data movement.
#
# run_iobinding.py : input pre-staged on the GPU, output kept on the GPU.
#     -> NO host<->device copies inside the timed loop.
#        Measures pure GPU compute. The gap vs run_ep.py is the copy overhead.
import argparse
import time

import numpy as np
import onnxruntime as ort

parser = argparse.ArgumentParser()
parser.add_argument("--device", type=int, default=0, help="MIGraphX GPU device_id (0-3)")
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
print("active EP:", sess.get_providers())
print(
    f"Accuracy: {'FP16' if args.fp16 else 'FP32'} | device_id={args.device} | batch={args.batch}"
)

name = sess.get_inputs()[0].name
out_name = sess.get_outputs()[0].name
x = np.random.rand(args.batch, 3, 224, 224).astype(np.float32)

# Stage the input on the GPU once and keep the output on the GPU, so the timed
# loop does NO host<->device copies (unlike run_ep.py).
x_gpu = ort.OrtValue.ortvalue_from_numpy(x, "gpu", args.device)
io = sess.io_binding()
io.bind_ortvalue_input(name, x_gpu)
io.bind_output(out_name, "gpu", args.device)

times = []
for i in range(args.runs):
    t = time.perf_counter()
    sess.run_with_iobinding(io)
    dt = (time.perf_counter() - t) * 1000
    times.append(dt)
    print(f"run {i}: {dt:.3f} ms")

# skip run 0 (compile/warmup), then calculate average
steady = times[1:]
avg = sum(steady) / len(steady)
throughput = args.batch * 1000 / avg  # images/sec
print(f"Average (skip run 0, {len(steady)} runs): {avg:.3f} ms")
print(f"throughput: {throughput:.1f} images/sec")

outputs = io.copy_outputs_to_cpu()  # copy back to host only when actually needed
print("output shape:", outputs[0].shape)
