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

from scipy.spatial import distance_matrix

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
    def __init__(self, particles, simhits):
        self.particle_id_loc = simhits.columns.get_loc("particle_id")

        self.start_pid = max(particles.particle_id) + 1
        self.current_pid = self.start_pid
        self.max_pid = np.iinfo(np.uint64).max

    def __call__(self, df):
        # To only cut in at the sign change of dR/dt +1 -> -1 (at the edge of the detector),
        # but not when a particle goes through the origin (-1 -> +1):
        #
        # Assume dR/dt for 7 hit particle
        # +1|---  --
        #   |
        # -1|   --
        #
        # dR/dt < 0:    [ F   F   F   T   T   F   F ](F)
        # dR/dt > 0:     (T)[ T   T   T   F   F   T   T ]
        #                             ^
        #                    Here we want to cut
        #

        pid = df.particle_id.to_numpy()[0]

        # if pid == 468374361313771524:
        # print(df)
        # print("=============================")

        a = df.dr_dt.to_numpy() > 0
        a = np.concatenate(
            (
                [a[0]],
                a,
            )
        )

        b = df.dr_dt.to_numpy() < 0
        b = np.concatenate(
            (
                b,
                [b[-1]],
            )
        )

        # With this wie get only (true, true)
        c = np.logical_and(a, b)

        # If we also want to cut particles passing through the origin, we need to get (false, false) AND (true, true)
        # c = np.logical_not(np.logical_xor(a, b))

        (idxs,) = np.nonzero(c)
        idxs = np.append(idxs, len(df))

        if len(idxs) == 1:
            return df

        for lo, hi in zip(idxs[:-1], idxs[1:]):
            # if pid == 468374361313771524:
            #     print(self.current_pid)
            #     print(df.iloc[lo:hi])
            #     print("-------------------")

            assert self.current_pid < self.max_pid

            df.iloc[lo:hi, self.particle_id_loc] = self.current_pid
            self.current_pid += 1

        # if pid == 468374361313771524:
        #     exit()

        return df


def loop_protection(
    simhits: pd.DataFrame, particles: pd.DataFrame, mode="noise", min_track_extent=None
):
    """
    Do loop protection by calculating dr/dt, and assign particle_id 0
    """

    # Sort the simhits beforehand to speed up apply a bit
    simhits.sort_values(["particle_id", "hit_index"], inplace=True)
    simhits.reset_index(drop=True, inplace=True)

    # Which hits to exclude from loop protection. In any case, exclude hits with pid=0
    ignore = simhits.particle_id == 0

    # Add track extent criterion if given
    if not min_track_extent is None:

        def g(df):
            x = df[["tx", "ty", "tz"]].to_numpy()
            return distance_matrix(x, x).flatten().max()

        extents = simhits.groupby("particle_id").apply(g)
        particles_small_extent = extents[extents < 30].index

        ignore = ignore | simhits.particle_id.isin(particles_small_extent)

    hits_ignore = simhits[ignore]
    hits_loop_protected = simhits[~ignore]

    # Add vertex info
    hits_loop_protected = hits_loop_protected.merge(
        particles[["particle_id", "vx", "vy", "vz"]],
        on="particle_id",
        how="left",
    )

    # Actually, dr/dt is (x * p_x/m + y * p_y/m) / r, but we only care about the sign here,
    # so we omit all constants. Also translate the position by the vertex position.
    hits_loop_protected["dr_dt"] = (
        (hits_loop_protected.tx - hits_loop_protected.vx) * hits_loop_protected.tpx
        + (hits_loop_protected.ty - hits_loop_protected.vy) * hits_loop_protected.tpy
        # + (hits_loop_protected.tz - hits_loop_protected.vz) * hits_loop_protected.tpz
    )

    if mode == "noise" or mode == "remove":
        hits_loop_protected = hits_loop_protected.groupby(
            "particle_id", sort=False
        ).apply(NoiseFunctor(simhits))

        if mode == "remove":
            index = hits_loop_protected[hits_loop_protected.particle_id == 0].index
            hits_loop_protected.drop(index, axis="index", inplace=True)

    if mode == "pseudo":
        f_pseudo = PseudoFunctor(particles, simhits)
        hits_loop_protected = hits_loop_protected.groupby(
            "particle_id", group_keys=False, sort=False
        ).apply(f_pseudo)

        pseudo_particles = pd.DataFrame()
        pseudo_particles["particle_id"] = np.arange(
            f_pseudo.start_pid, f_pseudo.current_pid, dtype=np.uint64
        )

        vertex_info = (
            hits_loop_protected.loc[
                hits_loop_protected.particle_id.isin(pseudo_particles.particle_id),
                ["particle_id", "tx", "ty", "tz", "tt"],
            ]
            .groupby("particle_id", sort=False)
            .nth(0)
        )

        for c in ["x", "y", "z", "t"]:
            v = "v" + c
            t = "t" + c
            pseudo_particles[v] = pseudo_particles.particle_id.map(
                dict(zip(vertex_info.particle_id, vertex_info[t]))
            )

        for col in [
            c for c in particles.columns if c not in ["particle_id", "vx", "vy", "vz"]
        ]:
            pseudo_particles[col] = np.zeros(len(pseudo_particles))

        pseudo_particles = pseudo_particles.astype(particles.dtypes)

        particles = pd.concat((particles, pseudo_particles), ignore_index=True)

    # Drop columns that we created
    hits_loop_protected.drop(columns=["vx", "vy", "vz", "dr_dt"], inplace=True)

    simhits = pd.concat((hits_ignore, hits_loop_protected)).reset_index(drop=True)

    return simhits, particles
