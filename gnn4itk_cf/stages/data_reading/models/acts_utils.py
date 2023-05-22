# Copyright (C) 2023 CERN for the benefit of the ATLAS collaboration

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import pandas as pd


# Function applied to groups in the case of noise or remove mode
class NoiseFunctor:
    def __init__(self, simhits):
        self.particle_id_loc = simhits.columns.get_loc("particle_id")

    def __call__(self, df):
        (idxs,) = np.nonzero(df.dr_dt.to_numpy() < 0)

        if len(idxs) == 0:
            return df

        df.iloc[idxs[0] :, self.particle_id_loc] = 0

        return df


# Function applied to groups in the case of pseudo particles
class PseudoFunctor:
    def __init__(self, simhits):
        self.particle_id_loc = simhits.columns.get_loc("particle_id")

        self.start_pid = max(simhits.particle_id) + 1
        self.current_pid = self.start_pid
        self.max_pid = np.iinfo(np.uint64).max

    def __call__(self, df):
        a = df.dr_dt.to_numpy() < 0
        a = np.concatenate(
            (
                [a[0]],
                a,
            )
        )

        b = df.dr_dt.to_numpy() > 0
        b = np.concatenate(
            (
                b,
                [b[-1]],
            )
        )

        # we want to get (false, false) AND (true, true)
        c = np.logical_not(np.logical_xor(a, b))

        (idxs,) = np.nonzero(c)
        idxs = np.append(idxs, len(df))

        if len(idxs) == 1:
            return df

        for lo, hi in zip(idxs[:-1], idxs[1:]):
            assert self.current_pid < self.max_pid
            df.iloc[lo:hi, self.particle_id_loc] = self.current_pid
            self.current_pid += 1

        return df


def loop_protection(simhits: pd.DataFrame, particles: pd.DataFrame, mode="noise"):
    """
    Do loop protection by calculating dr/dt, and assign particle_id 0
    """

    # Sort the simhits beforehand to speed up apply a bit
    simhits.sort_values(["particle_id", "hit_index"], inplace=True)
    simhits.reset_index(drop=True, inplace=True)

    hits_no_particle = simhits[simhits.particle_id == 0]
    hits_loop_protected = simhits[simhits.particle_id != 0]

    # Actually, dr/dt is (x * v_x + y * v_y) / r, but we only care about the sign here, so we omit all constants
    # TODO Take vertex position into account and do not assume (0,0)
    hits_loop_protected["dr_dt"] = (
        hits_loop_protected["tx"] * hits_loop_protected["tpx"]
        + hits_loop_protected["ty"] * hits_loop_protected["tpy"]
    )

    if mode == "noise" or mode == "remove":
        hits_loop_protected = hits_loop_protected.groupby("particle_id").apply(
            NoiseFunctor(simhits)
        )

        if mode == "remove":
            index = hits_loop_protected[hits_loop_protected.particle_id == 0].index
            hits_loop_protected.drop(index, axis="index", inplace=True)

    if mode == "pseudo":
        f_pseudo = PseudoFunctor(simhits)
        hits_loop_protected = hits_loop_protected.groupby("particle_id").apply(f_pseudo)

        pseudo_particles = pd.DataFrame()
        pseudo_particles["particle_id"] = np.arange(
            f_pseudo.start_pid, f_pseudo.current_pid + 1
        )

        cols = list(particles.columns)
        cols.remove("particle_id")

        for col in [c for c in particles.columns if c != "particle_id"]:
            pseudo_particles[col] = np.zeros(len(pseudo_particles))

        pseudo_particles = pseudo_particles.astype(particles.dtypes)

        particles = pd.concat((particles, pseudo_particles), ignore_index=True)

    simhits = (
        pd.concat((hits_no_particle, hits_loop_protected)).reset_index(drop=True)
        # .drop(columns="dr_dt")
    )

    return simhits, particles
