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

import torch
import pandas as pd
import numpy as np
import math
from atlasify import atlasify

from tqdm import tqdm

import matplotlib.pyplot as plt

from torch_scatter import scatter_add
from torch.utils.checkpoint import checkpoint
from cugraph.structure.symmetrize import symmetrize
import cudf
import cupy as cp
import frnn
import torch.nn as nn
from gnn4itk_cf.utils import make_mlp

# ------------- MATCHING UTILS ----------------

def load_reconstruction_df(graph):
    """Load the reconstructed tracks from a file."""
    if hasattr(graph, "hit_id"):
        hit_id = graph.hit_id
    else:
        hit_id = torch.arange(graph.num_nodes)
    pids = torch.zeros(hit_id.shape[0], dtype=torch.int64)
    pids[graph.track_edges[0]] = graph.particle_id
    pids[graph.track_edges[1]] = graph.particle_id

    return pd.DataFrame({"hit_id": hit_id, "track_id": graph.labels, "particle_id": pids})

def load_particles_df(graph):
    """Load the particles from a file."""
    # Get the particle dataframe
    particles_df = pd.DataFrame({"particle_id": graph.particle_id, "pt": graph.pt})

    # Reduce to only unique particle_ids
    particles_df = particles_df.drop_duplicates(subset=['particle_id'])

    return particles_df

def get_matching_df(reconstruction_df, particles_df, min_track_length=1, min_particle_length=1):

    # Get track lengths
    candidate_lengths = reconstruction_df.track_id.value_counts(sort=False)\
        .reset_index().rename(
            columns={"index": "track_id", "track_id": "n_reco_hits"})

    # Get true track lengths
    particle_lengths = reconstruction_df.drop_duplicates(subset=['hit_id']).particle_id.value_counts(sort=False)\
        .reset_index().rename(
            columns={"index": "particle_id", "particle_id": "n_true_hits"})

    spacepoint_matching = reconstruction_df.groupby(['track_id', 'particle_id']).size()\
        .reset_index().rename(columns={0: "n_shared"})

    spacepoint_matching = spacepoint_matching.merge(candidate_lengths, on=['track_id'], how='left')
    spacepoint_matching = spacepoint_matching.merge(particle_lengths, on=['particle_id'], how='left')
    spacepoint_matching = spacepoint_matching.merge(particles_df, on=['particle_id'], how='left')

    # Filter out tracks with too few shared spacepoints
    spacepoint_matching["is_matchable"] = spacepoint_matching.n_reco_hits >= min_track_length
    spacepoint_matching["is_reconstructable"] = spacepoint_matching.n_true_hits >= min_particle_length

    return spacepoint_matching

def calculate_matching_fraction(spacepoint_matching_df):
    spacepoint_matching_df = spacepoint_matching_df.assign(
        purity_reco=np.true_divide(spacepoint_matching_df.n_shared, spacepoint_matching_df.n_reco_hits))
    spacepoint_matching_df = spacepoint_matching_df.assign(
        eff_true=np.true_divide(spacepoint_matching_df.n_shared, spacepoint_matching_df.n_true_hits))

    return spacepoint_matching_df

def evaluate_labelled_graph(graph, matching_fraction=0.5, matching_style="ATLAS", min_track_length=1, min_particle_length=1):

    if matching_fraction < 0.5:
        raise ValueError("Matching fraction must be >= 0.5")

    if matching_fraction == 0.5:
        # Add a tiny bit of noise to the matching fraction to avoid double-matched tracks
        matching_fraction += 1e-6

    # Load the labelled graphs as reconstructed dataframes
    reconstruction_df = load_reconstruction_df(graph)
    particles_df = load_particles_df(graph)

    # Get matching dataframe
    matching_df = get_matching_df(reconstruction_df, particles_df, min_track_length=min_track_length, min_particle_length=min_particle_length)
    # Flatten event_id if it's a list
    event_id = graph.event_id
    while type(event_id) == list:
        event_id = event_id[0]
    matching_df["event_id"] = int(event_id)

    # calculate matching fraction
    matching_df = calculate_matching_fraction(matching_df)

    # Run matching depending on the matching style
    if matching_style == "ATLAS":
        matching_df["is_matched"] = matching_df["is_reconstructed"] = matching_df.purity_reco >= matching_fraction
    elif matching_style == "one_way":
        matching_df["is_matched"] = matching_df.purity_reco >= matching_fraction
        matching_df["is_reconstructed"] = matching_df.eff_true >= matching_fraction
    elif matching_style == "two_way":
        matching_df["is_matched"] = matching_df["is_reconstructed"] = (matching_df.purity_reco >= matching_fraction) & (matching_df.eff_true >= matching_fraction)

    return matching_df

# ------------- PLOTTING UTILS ----------------


default_eta_bins = np.arange(-4., 4.4, step=0.4)
default_eta_configs = {
    'bins': default_eta_bins,
    'histtype': 'step',
    'lw': 2,
    'log': False
}

def plot_pt_eff(particles, pt_units, save_path="track_reconstruction_eff_vs_pt.png"):

    pt = particles.pt.values

    true_pt = pt[particles["is_reconstructable"]]
    reco_pt = pt[particles["is_reconstructable"] & particles["is_reconstructed"]]

    pt_min, pt_max = 1, 20
    if pt_units == "MeV":
        pt_min, pt_max = pt_min * 1000, pt_max * 1000
    pt_bins = np.logspace(np.log10(pt_min), np.log10(pt_max), 10)

    # Get histogram values of true_pt and reco_pt
    true_vals, true_bins = np.histogram(true_pt, bins=pt_bins)
    reco_vals, reco_bins = np.histogram(reco_pt, bins=pt_bins)

    # Plot the ratio of the histograms as an efficiency
    eff, err = get_ratio(reco_vals, true_vals)


    xvals = (true_bins[1:] + true_bins[:-1]) / 2
    xerrs = (true_bins[1:] - true_bins[:-1]) / 2

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.errorbar(xvals, eff, xerr=xerrs, yerr=err, fmt='o', color='black', label='Efficiency')
    # Add x and y labels
    ax.set_xlabel(f'$p_T [{pt_units}]$', fontsize=16)
    ax.set_ylabel('Efficiency', fontsize=16)

    atlasify("Internal",
             r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$, primaries $t \bar{t}$ and soft interactions) " + "\n"
             r"$p_T > 1$GeV, $|\eta < 4$")

    # Save the plot
    fig.savefig(save_path)

def get_ratio(x_vals, y_vals):
    res = [x/y if y!=0 else 0.0 for x,y in zip(x_vals, y_vals)]
    err = [x/y * math.sqrt((x+y)/(x*y)) if y!=0 and x!=0 else 0.0 for x,y in zip(x_vals, y_vals)]
    return res, err

# ---------------GNN utils---------------------

def checkpointing(func):
    return lambda *x: checkpoint(func, *x)

class InteractionGNNCell(nn.Module):
    def __init__(self, hparams):
        super().__init__()
        
        # The edge network computes new edge features
        self.edge_network = make_mlp(
            3 * hparams["latent"],
            [hparams["hidden"]]*(hparams["nb_edge_layer"]-1) + [hparams["latent"]],
            layer_norm=hparams["layernorm"],
            output_activation="Tanh",
            hidden_activation=hparams["hidden_activation"],
            affine_param=True,
        )

        # The node network computes new node features
        self.node_network = make_mlp(
            2 * hparams["latent"],
            [hparams["hidden"]]*(hparams["nb_node_layer"]-1) + [hparams["latent"]],
            layer_norm=hparams["layernorm"],
            output_activation=hparams["hidden_activation"],
            hidden_activation=hparams["hidden_activation"],
            affine_param=True,
        )
        
        self.hparams = hparams
    
    @checkpointing
    def node_update(self, nodes, edges, graph):
        """
        Calculate node update with checkpointing
        """
        edge_messages = scatter_add(edges, graph[1], dim=0, dim_size=nodes.shape[0])
        node_input = torch.cat([nodes, edge_messages], dim=-1)
        nodes = self.node_network(node_input) + nodes # Skip connection
        
        return nodes
    
    @checkpointing
    def edge_update(self, nodes, edges, graph):
        """
        Calculate edge update with checkpointing
        """
        edge_input = torch.cat([nodes[graph[0]], nodes[graph[1]], edges], dim=-1)
        edges = self.edge_network(edge_input) + edges # Skip connection
        
        return edges  
    
    # @checkpointing
    def forward(self, nodes, edges, graph):

        nodes = self.node_update(nodes, edges, graph)
        edges = self.edge_update(nodes, edges, graph)

        return nodes, edges

class HierarchicalGNNCell(nn.Module):
    def __init__(self, hparams):
        super().__init__()  
        
        self.edge_network = make_mlp(
            3 * hparams["latent"],
            [hparams["hidden"]]*(hparams["nb_edge_layer"]-1) + [hparams["latent"]],
            layer_norm=hparams["layernorm"],
            output_activation="Tanh",
            hidden_activation=hparams["hidden_activation"],
            affine_param=True,
        )

        self.node_network = make_mlp(
            3 * hparams["latent"],
            [hparams["hidden"]]*(hparams["nb_node_layer"]-1) + [hparams["latent"]],
            layer_norm=hparams["layernorm"],
            output_activation=hparams["hidden_activation"],
            hidden_activation=hparams["hidden_activation"],
            affine_param=True,
        )
        
        self.supernode_network = make_mlp(
            3 * hparams["latent"],
            [hparams["hidden"]]*(hparams["nb_node_layer"]-1) + [hparams["latent"]],
            layer_norm=hparams["layernorm"],
            output_activation=hparams["hidden_activation"],
            hidden_activation=hparams["hidden_activation"],
            affine_param=True,
        )
        
        self.superedge_network = make_mlp(
            3 * hparams["latent"],
            [hparams["hidden"]]*(hparams["nb_edge_layer"]-1) + [hparams["latent"]],
            layer_norm=hparams["layernorm"],
            output_activation="Tanh",
            hidden_activation=hparams["hidden_activation"],
            affine_param=True,
        )
        
        self.hparams = hparams
    
    @checkpointing 
    def node_update(self, nodes, edges, supernodes, graph, bipartite_graph, bipartite_edge_weights):
        """
        Calculate node updates with checkpointing
        """
        supernode_messages = scatter_add(bipartite_edge_weights*supernodes[bipartite_graph[1]], bipartite_graph[0], dim=0, dim_size=nodes.shape[0])
        edge_messages = scatter_add(edges, graph[1], dim=0, dim_size=nodes.shape[0])
        nodes = self.node_network(torch.cat([nodes, edge_messages, supernode_messages], dim=-1)) + nodes
        return nodes
    
    @checkpointing 
    def edge_update(self, nodes, edges, graph):
        """
        Calculate edge updates with checkpointing
        """
        edges = self.edge_network(torch.cat([nodes[graph[0]], nodes[graph[1]], edges], dim=-1)) + edges
        return edges
    
    @checkpointing 
    def supernode_update(self, nodes, supernodes, superedges, bipartite_graph, bipartite_edge_weights, super_graph, super_edge_weights):
        """
        Calculate supernode updates with checkpointing
        """
        node_messages = scatter_add(bipartite_edge_weights*nodes[bipartite_graph[0]], bipartite_graph[1], dim=0, dim_size=supernodes.shape[0])
        attention_messages = scatter_add(superedges*super_edge_weights, super_graph[1], dim=0, dim_size=supernodes.shape[0])
        supernodes = self.supernode_network(torch.cat([supernodes, attention_messages, node_messages], dim=-1)) + supernodes
        return supernodes
    
    @checkpointing
    def superedge_update(self, supernodes, superedges, super_graph, super_edge_weights):
        """
        Calculate superedge updates with checkpointing
        """
        superedges = self.superedge_network(torch.cat([supernodes[super_graph[0]], supernodes[super_graph[1]], superedges], dim=-1)) + superedges
        return superedges
    
    # @checkpointing
    def forward(self, nodes, edges, supernodes, superedges, graph, bipartite_graph, bipartite_edge_weights, super_graph, super_edge_weights):
        """
        Whereas the message passing in the original/super graphs is implemented by interaction network, the one in between them (bipartite message 
        passing is descirbed by weighted graph convolution (vanilla aggregation without attention)
        """
        
        # Compute new node features
        supernodes = self.supernode_update(nodes, supernodes, superedges, bipartite_graph, bipartite_edge_weights, super_graph, super_edge_weights)
        nodes = self.node_update(nodes, edges, supernodes, graph, bipartite_graph, bipartite_edge_weights)
        
        # Compute new edge features
        superedges = self.superedge_update(supernodes, superedges, super_graph, super_edge_weights)
        edges = self.edge_update(nodes, edges, graph)
        
        return nodes, edges, supernodes, superedges

class DynamicGraphConstruction(nn.Module):
    def __init__(self, weighting_function, hparams):
        """
        weighting function is used to turn dot products into weights
        """
        super().__init__()
        
        self.hparams = hparams
        self.weight_normalization = nn.BatchNorm1d(1)  
        self.weighting_function = getattr(torch, weighting_function)
        self.register_buffer("knn_radius", torch.ones(1), persistent=True)
        
    def forward(self, src_embeddings, dst_embeddings, sym = False, norm = False, k = 10, logits = False, edges = None):
        """
        src embeddings: source nodes' embeddings
        dst embeddings: destination nodes' embeddings
        sym: whether to symmetrize the graph or not
        norm: whether to normalize the sum of weights around each not to 1 or not; empirically using True gives better convergence
        k: the source degree of the output graph
        logits: whether to output logits (dot products) or not
        """
        # Construct the Graph
        with torch.no_grad():            
            graph_idxs = find_neighbors(src_embeddings, dst_embeddings, r_max=self.knn_radius, k_max=k)
            positive_idxs = (graph_idxs >= 0)
            ind = torch.arange(graph_idxs.shape[0], device = src_embeddings.device).unsqueeze(1).expand(graph_idxs.shape)
            if edges is not None:
                graph_df = cudf.DataFrame({"src": cudf.Series(torch.cat([ind[positive_idxs], edges[0]], dim = 0)),
                                           "dst": cudf.Series(torch.cat([graph_idxs[positive_idxs], edges[1]], dim = 0))})
            else:
                graph_df = cudf.DataFrame({"src": cudf.Series(ind[positive_idxs]), 
                                            "dst": cudf.Series(graph_idxs[positive_idxs])})
            src, dst = symmetrize(graph_df, "src", "dst", symmetrize=sym)
            graph = torch.tensor(cp.vstack([src.to_cupy(), dst.to_cupy()]), device=src_embeddings.device).long()
            if self.training:
                maximum_dist = (src_embeddings[graph[0]] - dst_embeddings[graph[1]]).square().sum(-1).sqrt().max()
                self.knn_radius = 0.9*self.knn_radius + 0.11*maximum_dist # Keep track of the minimum radius needed to give right number of neighbors
        
        # Compute bipartite attention
        likelihood = torch.einsum('ij,ij->i', src_embeddings[graph[0]], dst_embeddings[graph[1]]) 
        edge_weights_logits = self.weight_normalization(likelihood.unsqueeze(1)).squeeze() # regularize to ensure variance of weights
        edge_weights = self.weighting_function(edge_weights_logits)
        
        if norm:
            edge_weights = edge_weights/edge_weights.mean()
        edge_weights = edge_weights.unsqueeze(1)
        if logits:
            return graph, edge_weights, edge_weights_logits

        return graph, edge_weights

def find_neighbors(embedding1, embedding2, r_max=1.0, k_max=10):
    embedding1 = embedding1.clone().detach().reshape((1, embedding1.shape[0], embedding1.shape[1]))
    embedding2 = embedding2.clone().detach().reshape((1, embedding2.shape[0], embedding2.shape[1]))
    
    dists, idxs, _, _ = frnn.frnn_grid_points(points1 = embedding1,
                                          points2 = embedding2,
                                          lengths1 = None,
                                          lengths2 = None,
                                          K = k_max,
                                          r = r_max,
                                         )
    return idxs.squeeze(0)

def FRNN_graph(embeddings, r, k):
    """
    build fixed radius KNN graph with embeddings
    """
    idxs = find_neighbors(embeddings, embeddings, r_max=r, k_max=k)

    positive_idxs = (idxs.squeeze() >= 0)
    ind = torch.arange(idxs.shape[0], device = positive_idxs.device).unsqueeze(1).expand(idxs.shape)
    edges = torch.stack([ind[positive_idxs],
                        idxs[positive_idxs]
                        ], dim = 0)     
    return edges
    
