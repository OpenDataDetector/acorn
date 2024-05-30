#!/usr/bin/env python

import torch
import time
import numpy as np

# define a floating point model
class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(4, 4)

    def forward(self, x):
        x = self.fc(x)
        return x


device = torch.device("cpu")
# device = torch.device("cuda")
print(f"testing on {device}")
# create a model instance
model_fp32 = M().to(device)
# create a quantized model instance
model_int8 = torch.ao.quantization.quantize_dynamic(
    model_fp32,  # the original model
    {torch.nn.Linear},  # a set of layers to dynamically quantize
    dtype=torch.qint8,
).to(
    device
)  # the target dtype for quantized weights

# run the model
input_fp32 = torch.randn(4, 4, 4, 4).to(device)
num_loops = 10_000
time_fp32 = []
time_int8 = []
for i in range(num_loops):
    start = time.time()
    res_int8 = model_int8(input_fp32)
    time_int8.append(time.time() - start)

    start = time.time()
    res_fp32 = model_fp32(input_fp32)
    time_fp32.append(time.time() - start)

time_int8 = np.array(time_int8[20:])
time_fp32 = np.array(time_fp32[20:])
print(f"INT8: {time_int8.mean():.6f} +/- {time_int8.std():.6f} seconds.")
print(f"FP32: {time_fp32.mean():.6f} +/- {time_fp32.std():.6f} seconds.")
