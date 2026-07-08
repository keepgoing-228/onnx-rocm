# inspect_model.py
import onnx

m = onnx.load("resnet18.onnx")
onnx.checker.check_model(m)
print("opset:", m.opset_import)
print("inputs:", [(i.name) for i in m.graph.input])
print("outputs:", [(o.name) for o in m.graph.output])
print("nodes numbers:", len(m.graph.node))
