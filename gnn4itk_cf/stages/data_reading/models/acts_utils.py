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


def loop_protection(simhits, remove=False):
    """
    Do loop protection by calculating dr/dt, and assign particle_id 0
    """
    particle_id_loc = simhits.columns.get_loc("particle_id")

    def f(df):
        # TODO check if we can get rid of the sort by setting a index (particle_id, hit_index) or something like that
        df = df.sort_values("hit_index", axis=0)
        (idxs,) = np.nonzero(df.dr_dt.to_numpy() < 0)

        if len(idxs) == 0:
            return df

        df.iloc[idxs[0] :, particle_id_loc] = 0

        return df

    hits_no_particle = simhits[simhits.particle_id == 0]
    hits_loop_protected = simhits[simhits.particle_id != 0]

    # Actually, dr/dt is (x * v_x + y * v_y) / r, but we only care about the sign here, so we omit all constants
    # TODO Take vertex position into account and do not assume (0,0)
    hits_loop_protected["dr_dt"] = (
        hits_loop_protected["tx"] * hits_loop_protected["tpx"]
        + hits_loop_protected["ty"] * hits_loop_protected["tpy"]
    )
    hits_loop_protected = hits_loop_protected.groupby("particle_id").apply(f)

    if remove:
        print("remove {} hits during loop protection".format(sum(hits_loop_protected.particle_id == 0)))
        hits_loop_protected = hits_loop_protected[ hits_loop_protected.particle_id == 0 ]
    else:
        print("{} hits to particle_id=0 during loop protection".format(sum(hits_loop_protected.particle_id == 0)))


    return (
        pd.concat((hits_no_particle, hits_loop_protected))
        .reset_index(drop=True)
        .drop(columns="dr_dt")
    )
