"""Evaluate new cut coordinates with the native trainer's C++ implementation."""

import ctypes

import numpy as np


class NativePhysics:
    def __init__(self, library):
        self.library = ctypes.CDLL(str(library))
        self.function = self.library.mmg_triplet_physics_batch
        self.function.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64, ndim=3, flags="C_CONTIGUOUS"),
            ctypes.c_size_t,
            np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS"),
        ]
        self.function.restype = None

    def __call__(self, coordinates):
        coordinates = np.ascontiguousarray(coordinates, dtype=np.float64)
        if coordinates.ndim != 3 or coordinates.shape[1:] != (3, 3):
            raise ValueError("Triplet coordinates must have shape (N, 3, 3)")
        output = np.empty((len(coordinates), 4), dtype=np.float64)
        self.function(coordinates, len(coordinates), output)
        return output
