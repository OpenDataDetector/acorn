# Guide to Datasets and Data Formats

## ATLAS Athena Data

### Event Features

Once processed by the `AthenaDataReader` stage, the data is stored in both `.csv` format (for readability by the `ModuleMap` stage) and `.pyg` format (which is used in all other stages). An event has many features that can be used for training and calculating other features. Here is an example `Data` object:

```
DataBatch(lengthDir1_1=[15601], localDir1_2=[15601], x=[15601], cluster_z_2=[15601], norm_z_1=[15601], lengthDir2_1=[15601], loc_phi_2=[15601], loc_eta_1=[15601], eta_angle_2=[15601], count_2=[15601], glob_phi_1=[15601], r=[15601], cluster_y_1=[15601], localDir1_1=[15601], norm_y_2=[15601], norm_x_2=[15601], localDir2_2=[15601], charge_count_2=[15601], hit_id=[15601], count_1=[15601], loc_eta_2=[15601], lengthDir0_2=[15601], cluster_x_2=[15601], lengthDir0_1=[15601], phi_angle_2=[15601], lengthDir1_2=[15601], glob_eta_2=[15601], phi=[15601], glob_eta_1=[15601], loc_phi_1=[15601], eta_angle_1=[15601], cluster_x_1=[15601], y=[73196], localDir0_2=[15601], eta=[15601], norm_z_2=[15601], phi_angle_1=[15601], lengthDir2_2=[15601], cluster_z_1=[15601], cluster_y_2=[15601], norm_y_1=[15601], localDir0_1=[15601], region=[15601], localDir2_1=[15601], glob_phi_2=[15601], norm_x_1=[15601], charge_count_1=[15601], z=[15601], track_edges=[2, 14199], pt=[14199], particle_id=[14199], redundant_split_edges=[14199], primary=[14199], radius=[14199], nhits=[14199], pdgId=[14199], config=[2], event_id=[1], num_nodes=15601, batch=[15601], ptr=[2], edge_index=[2, 73196], truth_map=[14199])
```

The following is a list of all features that are currently available in the data:

| Feature Label | Description | Type |
| --- | --- | --- |
| `hit_id` | unique ID of the hit | `node-like` |
| `x` | x position of spacepoint in metres | `node-like` |
| `y` | **Important**: Edge truth label. NOT the y position | `edge-like` |
| `z` | z position of spacepoint in metres | `node-like` |
| `r` | radial position of spacepoint in metres | `node-like` |
| `eta` | pseudorapidity of spacepoint | `node-like` |
| `phi` | aximuthal angle of spacepoint | `node-like` |
| `region` | region of spacepoint (0 = pixel left-endcap, 1 = strip left-endcap, 2 = pixel barrel, etc.) | `node-like` |
| `cluster_x_1` | x position of the spacepoint's first cluster in metres | `node-like` |
| `cluster_y_1` | y position of the spacepoint's first cluster in metres | `node-like` |
| `cluster_z_1` | z position of the spacepoint's first cluster in metres | `node-like` |
| `cluster_x_2` | x position of the spacepoint's second cluster in metres | `node-like` |
| `cluster_y_2` | y position of the spacepoint's second cluster in metres | `node-like` |
| `cluster_z_2` | z position of the spacepoint's second cluster in metres | `node-like` |
| `count_1` | number of energy deposits in the first cluster | `node-like` |
| `count_2` | number of energy deposits in the second cluster | `node-like` |
| `charge_count_1` | sum of deposited charge in first cluster | `node-like` |
| `charge_count_2` | sum of deposited charge in second cluster | `node-like` |
| `localDir[0,1,2]_[1,2]` | shape of the cluster: the length of the spacepoint's [first,second] cluster in the local [0,1,2] direction | `node-like` |
| `loc_eta_[1,2]` | shape of the [first,second] cluster in the local eta direction | `node-like` |
| `loc_phi_[1,2]` | shape of the [first,second] cluster in the local phi direction | `node-like` |
| `glob_eta_[1,2]` | shape of the [first,second] cluster in the global eta direction | `node-like` |
| `glob_phi_[1,2]` | shape of the [first,second] cluster in the global phi direction | `node-like` |
| `lengthDir[0,1,2]_[1,2]` | dimensions of the module on which the [first,second] cluster is located, in the local [0,1,2] direction | `node-like` |
| `norm_[x,y,z]_[1,2]` | normal vector of the module on which the [first,second] cluster is located, in the [x,y,z] direction | `node-like` |
| `eta_angle_[1,2]` | eta angle of the [first,second] cluster relative to the normal of the module on which it is located | `node-like` |
| `phi_angle_[1,2]` | phi angle of the [first,second] cluster relative to the normal of the module on which it is located | `node-like` |
| `edge_index` | 2 x N list of hit ID pairs that represent the current predicted graph | `edge-like` |
| `track_edges` | 2 x M list of hit ID pairs that represent the true graph | `track-like` |
| `truth_map` | mapping from track_edges to edge_index, set to -1 if true edge not constructed in graph  | `track-like` |
| `particle_id` | unique ID of the particle that created the hit (may be shared by hits) | `track-like` |
| `primary` | whether the particle is a primary particle (i.e. not a decay product) | `track-like` |
| `pdgId` | PDG ID of the particle that created the hit | `track-like` |
| `pt` | transverse momentum of the particle that created the hit (in MeV) | `track-like` |
| `nhits` | number of hits created by the particle | `track-like` |
| `radius` | radius of the particle's creation vertex | `track-like` |
| `redundant_split_edges` | list of booleans of whether that truth edge is the second or later edge created in a "split" spacepoint | `track-like` |
| `config` | list of configurations - one for each stage that has contributed to the event | `event-like` |
| `event_id` | unique ID of the event | `event-like` |
| `num_nodes` | number of nodes in the event | `event-like` |








