"""models/migan.onnx (published pipeline) -> models/migan_core.onnx: only the network, fixed 512x512, so it can run on the GPU.
The pipeline's own pre/post-processing is what makes it slow and breaks CoreML."""
import onnx, sys
from pathlib import Path
M = Path(__file__).resolve().parent.parent/'models'; IN, OUT = '/Concat_23_output_0', '/model/synthesis/b512/Add_1_output_0'
m = onnx.load(M/'migan.onnx'); del m.graph.value_info[:]
for n in m.graph.node: n.input[:] = ['x' if i == IN else i for i in n.input]; n.output[:] = ['x_unused' if i == IN else 'y' if i == OUT else i for i in n.output]
for n in m.graph.node: n.input[:] = ['y' if i == OUT else i for i in n.input]
g = m.graph; need = {'y'}; keep = []
for n in reversed(g.node):
    if any(o in need for o in n.output): keep.append(n); need |= set(n.input)
ini = [t for t in g.initializer if t.name in need]
F = onnx.TensorProto.FLOAT; vi = onnx.helper.make_tensor_value_info
g2 = onnx.helper.make_graph(keep[::-1], 'migan_core', [vi('x', F, [1, 4, 512, 512])], [vi('y', F, [1, 3, 512, 512])], ini)
o = onnx.helper.make_model(g2, opset_imports=m.opset_import, ir_version=m.ir_version)
try:
    import onnxruntime as ort                       # fold the constant shape arithmetic away
    s = ort.SessionOptions(); s.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC; s.optimized_model_filepath = str(M/'migan_core.onnx')
    ort.InferenceSession(o.SerializeToString(), s, providers=['CPUExecutionProvider'])
except Exception as e: print(e); onnx.save(o, M/'migan_core.onnx')
print('ok', (M/'migan_core.onnx').stat().st_size)
