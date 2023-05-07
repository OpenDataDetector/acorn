# Copyright (C) 2023 CERN for the benefit of the ATLAS collaboration

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
#distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import pandas as pd

def loop_protection(simhits):
    """
    Do loop protection
    """
    
    def f(df):
        df = df.sort_values("hit_index", axis=0)
        idxs = np.nonzero(np.diff(df.tr) < 0)[0]
        
        if len(idxs) == 0:
            return df
        
        df.loc[ df.hit_index > idxs[0], "particle_id" ] = 0
        return df
        
    
    hits_no_particle = simhits[ simhits.particle_id == 0 ]
    hits_loop_protected = simhits[simhits.particle_id != 0].groupby("particle_id").apply(f)
    
    return pd.concat((hits_no_particle, hits_loop_protected)).reset_index(drop=True)
    
