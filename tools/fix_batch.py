"""Freeze the batch dimension to 1: GPU and NPU runtimes want static shapes. usage: fix_batch.py in.onnx out.onnx"""
import sys, onnx
from onnxruntime.tools.onnx_model_utils import make_dim_param_fixed, fix_output_shapes
m = onnx.load(sys.argv[1]); p = m.graph.input[0].type.tensor_type.shape.dim[0].dim_param
if p: make_dim_param_fixed(m.graph, p, 1); fix_output_shapes(m)
onnx.save(m, sys.argv[2])
