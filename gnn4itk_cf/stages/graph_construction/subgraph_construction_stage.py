import torch
import torch_geometric.utils.subgraph as subgraph
import numpy as np
import time
from skimage.util import map_array

## Subgraph Construction ##
## Takes already produced graphs from the CommonFramework pipeline ##
## Splits the graphs based on hit position (currently phi only) ##
## Collects edges and target track edges between these hits/nodes and saves as a subgraph ##
## Goal is to make this fit into the CF pipeline, perhaps directly into graph_construction_stage.py ##

start_time = time.time() # Timing, not relevant

print_statements = False # If true, will print out information on graph and subgraphs per region
print_report = False     # If true, will print out report on averages for nodes,edges,true edges,construction efficiency and purity
save_subgraphs = True    # If true, will save the subgraphs as .pyg files
num_phi_regions = 32     # Indicates the number of phi regions
phi_vals = np.linspace(-np.pi,np.pi,num_phi_regions+1) # Phi values for each border of a region
overlap_factor = 0.0     # The % that each edge of the region should be increased to make overlap region
overlap_amount = 2.0*np.pi/float(num_phi_regions)*overlap_factor # Computes the actual amount in phi-units of each overlap

# This is the current breakdown of splitting for train/val/test for Example #1 in the CF
# If the event# or dataset classification changes, please update
# TODO: Make this better so that I am not defining which events are in which region
event_graphs = np.arange(100,200,1)
train_graphs = [101,103,104,105,106,107,109,110,111,112,113,115,116,117,118,119,120,121,122,124,127,129,131,132,133,134,135,136,137,138,140,141,142,143,144,145,146,147,148,150,151,152,156,157,158,159,160,161,162,163,165,166,167,168,169,170,171,172,173,174,175,178,179,180,181,182,183,184,185,186,187,188,189,193,194,195,196,197,198,199]
test_graphs = [100,114,125,128,139,149,155,164,177,192]
val_graphs = [102,108,123,126,130,153,154,176,190,191]

# This is the set of hit_features and track_features from the full-detector graphs created by the CF
hit_features = ['hit_id','x','z','r','phi','eta','region','module_id','cluster_x_1','cluster_y_1','cluster_z_1','cluster_x_2','cluster_y_2','cluster_z_2','norm_x_1','norm_y_1','norm_z_1','norm_x_2','norm_y_2','norm_z_2','eta_angle_1','phi_angle_1','eta_angle_2','phi_angle_2']
track_features = ['pt','nhits','primary','radius','pdgId','particle_id','eta_particle','redundant_split_edges','truth_map']
# The truth_map is built separatly to handle the new index values of the true edges

for graph_num in event_graphs:
        if(graph_num in train_graphs):
            file_path = '/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1/module_map/trainset/event000000'+str(graph_num)+'0.pyg'
        elif(graph_num in val_graphs):
            file_path = '/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1/module_map/valset/event000000'+str(graph_num)+'0.pyg'
        elif(graph_num in test_graphs):
            file_path = '/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1/module_map/testset/event000000'+str(graph_num)+'0.pyg'    
        else:
            print('EVENT NUMBER NOT IN ANY DATASET')
            continue
        
        for i in range(num_phi_regions):
            
            graph = torch.load(file_path)
    
            region = (graph.phi >= phi_vals[i]-overlap_amount) & (graph.phi < phi_vals[i+1]+overlap_amount)
            region_np = region.numpy()
            region_nodes = []

            for j in range(len(region)):
                if(region_np[j] == True):
                    region_nodes.append(j)

            subset = torch.tensor(region_nodes)
            edge_attributes_list = []
            track_attributes_list = []

            for j in range(len(graph.y)):
                edge_attributes_list.append(j)
            edge_attributes = torch.tensor(edge_attributes_list)

            for j in range(len(graph.truth_map)):
                track_attributes_list.append(j)
            track_attributes = torch.tensor(track_attributes_list)

            region_edge_index, region_edge_attributes = subgraph(subset, graph.edge_index, edge_attributes, num_nodes=len(graph.x), relabel_nodes=True)
            region_track_edges, region_track_attributes = subgraph(subset, graph.track_edges, track_attributes, num_nodes=len(graph.x), relabel_nodes=True)

            graph.edge_index = region_edge_index
            graph.y = graph.y[region_edge_attributes]
            graph.track_edges = region_track_edges
            graph.region_id = str(i+1)

            for feature in hit_features:
                graph[feature] = graph[feature][region.numpy()]

            for feature in track_features:
                graph[feature] = graph[feature][region_track_attributes.numpy()]
        
            # Re-indexing the graph.truth_map so that the index points to the correct edges            
            old_edge_values = region_edge_attributes.numpy()
            new_edge_values = np.arange(0,len(old_edge_values))
            old_edge_values = np.append(old_edge_values,-1)
            new_edge_values = np.append(new_edge_values,-1)
            
            relabeled_truth_map = map_array(graph.truth_map.numpy(),old_edge_values,new_edge_values)
            graph.truth_map = torch.tensor(relabeled_truth_map)

            if(save_subgraphs):
                if(graph_num in train_graphs):
                    torch.save(graph,'/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split32/module_map/trainset/event'+graph.event_id+graph.region_id+'.pyg')
                elif(graph_num in val_graphs):
                    torch.save(graph,'/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split32/module_map/valset/event'+graph.event_id+graph.region_id+'.pyg')
                elif(graph_num in test_graphs):
                    torch.save(graph,'/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split32/module_map/testset/event'+graph.event_id+graph.region_id+'.pyg')

                print('Successfully saved graph',graph.event_id,'in Region #',graph.region_id)

end_time = time.time()
print('Total Time (sec):',end_time-start_time)
