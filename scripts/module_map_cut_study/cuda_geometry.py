"""Reuse the installed PyMMG kernels to preserve their boundary arithmetic."""

from pathlib import Path
import numpy as np


class InstalledGeometry:
    def __init__(self, ptx):
        import cupy as cp

        self.cp = cp
        self.module = cp.RawModule(path=str(Path(ptx).resolve()))
        self.constants = self.module.get_function(
            "_Z14hits_constantsIdEvPT_S1_S1_S1_S1_S1_i"
        )
        self.pairs = self.module.get_function(
            "_Z19hits_geometric_cutsIdEvPT_S1_S1_S1_PiS2_S1_S1_S1_S1_dS0_i"
        )

    def __call__(self, xyz, edges):
        cp = self.cp
        xyz = np.asarray(xyz, dtype=np.float64)
        if (
            len(xyz) >= np.iinfo(np.int32).max
            or edges.shape[1] >= np.iinfo(np.int32).max
        ):
            raise ValueError("original CUDA kernels require int32 indices")
        x, y, z = [cp.asarray(np.ascontiguousarray(column)) for column in xyz.T]
        r, eta, phi = [cp.empty(len(xyz), dtype=cp.float64) for _ in range(3)]
        self.constants(
            ((len(xyz) + 255) // 256,),
            (256,),
            (r, eta, phi, x, y, z, np.int32(len(xyz))),
        )
        src, dst = [
            cp.asarray(np.ascontiguousarray(row, dtype=np.int32)) for row in edges
        ]
        n = edges.shape[1]
        z0, slope, deta, dphi = [cp.empty(n, dtype=cp.float64) for _ in range(4)]
        if n:
            self.pairs(
                ((n + 255) // 256,),
                (256,),
                (
                    z0,
                    slope,
                    deta,
                    dphi,
                    src,
                    dst,
                    r,
                    z,
                    eta,
                    phi,
                    np.float64(np.pi),
                    np.float64(1e-12),
                    np.int32(n),
                ),
            )
        return cp.asnumpy(r), cp.asnumpy(cp.column_stack((z0, dphi, slope, deta)))
