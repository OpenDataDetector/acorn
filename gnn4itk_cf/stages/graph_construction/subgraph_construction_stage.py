import torch
from torch_geometric.utils import subgraph
import numpy as np
import time
from scipy.sparse import csr_matrix

## Subgraph Construction ##
## Takes already produced graphs from the CommonFramework pipeline ##
## Splits the graphs based on hit position (currently phi only) ##
## Collects edges and target track edges between these hits/nodes and saves as a subgraph ##
## Goal is to make this fit into the CF pipeline, perhaps directly into graph_construction_stage.py ##

# start_time = time.time() # Timing, not relevant

print_statements = False # If true, will print out information on graph and subgraphs per region
print_report = False     # If true, will print out report on averages for nodes,edges,true edges,construction efficiency and purity
save_subgraphs = True    # If true, will save the subgraphs as .pyg files
num_phi_regions = 8      # Indicates the number of phi regions

graph_num_nodes = []
graph_num_edges = []
graph_num_true_edges = []
graph_construction_efficiency = []
graph_construction_purity = []
subgraph_num_nodes = []
subgraph_num_edges = []
subgraph_num_true_edges = []
subgraph_construction_efficiency = []
subgraph_construction_purity = []
sum_graph_construction_efficiency = []
sum_graph_construction_purity = []

# This is the current breakdown of splitting for train/val/test for Example #1 in the CF
# If the event# or dataset classification changes, please update
event_graphs = np.arange(100,200,1)
train_graphs = [101,103,104,105,106,107,109,110,111,112,113,115,116,117,118,119,120,121,122,124,127,129,131,132,133,134,135,136,137,138,140,141,142,143,144,145,146,147,148,150,151,152,156,157,158,159,160,161,162,163,165,166,167,168,169,170,171,172,173,174,175,178,179,180,181,182,183,184,185,186,187,188,189,193,194,195,196,197,198,199]
test_graphs = [100,114,125,128,139,149,155,164,177,192]
val_graphs = [102,108,123,126,130,153,154,176,190,191]

# This is the set of hit_features and track_features from the full-detector graphs created by the CF
hit_features = ['hit_id','x','z','r','phi','eta','region','module_id','cluster_x_1','cluster_y_1','cluster_z_1','cluster_x_2','cluster_y_2','cluster_z_2','norm_x_1','norm_y_1','norm_z_1','norm_x_2','norm_y_2','norm_z_2','eta_angle_1','phi_angle_1','eta_angle_2','phi_angle_2']
track_features = ['pt','nhits','primary','radius','pdgId','particle_id','truth_map']
# The truth_map is built separatly to handle the new index values of the true edges

for graph_num in event_graphs:
        if(graph_num in train_graphs):
            file_path = '/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1/module_map/trainset/event000000'+str(graph_num)+'.pyg'
        elif(graph_num in val_graphs):
            file_path = '/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1/module_map/valset/event000000'+str(graph_num)+'.pyg'
        elif(graph_num in test_graphs):
            file_path = '/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1/module_map/testset/event000000'+str(graph_num)+'.pyg'    
        else:
            print('EVENT NUMBER NOT IN ANY DATASET')

        phi_vals = np.linspace(-np.pi,np.pi,num_phi_regions+1)
        graph = torch.load(file_path)

        if(print_statements):
            print('Event #',graph_num)
            print('Num Phi Regions:',num_phi_regions)
            print('Target Tracks:')
            print('\tpT: [1000., inf]')
            print('\tnHits: [3., inf]')
            print('\tprimary: True')
            print('\tradius: [0., 260.]')
            print('=============================================')
    
            print('Total Graph Stats')
            print('Num Nodes:',len(graph.x))
            print('Num Edges:',len(graph.y))
            print('Num True Edges:',len(graph.y[graph.y == True]))
            print('Num Truth Tracks:',len(graph.pt))

        graph_num_nodes.append(len(graph.x))
        graph_num_edges.append(len(graph.y))
        graph_num_true_edges.append(len(graph.y[graph.y == True]))

        total_graph_edges = len(graph.y)
        global_new_truth_map = graph.truth_map[(graph.pt >= 1000) & (graph.nhits >= 3) & (graph.primary == True) & (graph.radius <= 260.)]
        global_count = 0
        global_region_count = 0
        global_region_tm = 0
        
        for j in range(len(global_new_truth_map)):
            if(global_new_truth_map[j] == -1):
                global_count+=1
        
        if(print_statements):
            print('Num Target Tracks:',len(global_new_truth_map))
            print('Num Target Tracks w/ No True Edge Match:',global_count)
            print('Num Target Tracks w/ True Edge Match:',len(global_new_truth_map)-global_count)
            print('Efficiency in Target Tracks:',(len(global_new_truth_map)-global_count)/len(global_new_truth_map))
            print('Purity in Target Tracks:',(len(global_new_truth_map)-global_count)/total_graph_edges)
            print('=============================================')
    
        graph_construction_efficiency.append((len(global_new_truth_map)-global_count)/len(global_new_truth_map))
        graph_construction_purity.append((len(global_new_truth_map)-global_count)/total_graph_edges)
        
        for i in range(num_phi_regions):
            if(print_statements):
                print('Phi Region: [',phi_vals[i],',',phi_vals[i+1],')')
            
            graph = torch.load(file_path)
    
            total_graph_truth_map = graph.truth_map
            total_graph_track_edges = graph.track_edges

            region = (graph.phi >= phi_vals[i]) & (graph.phi < phi_vals[i+1])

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
            graph.region_id = str(i)

            for feature in hit_features:
                graph[feature] = graph[feature][region.numpy()]

            for feature in track_features:
                graph[feature] = graph[feature][region_track_attributes.numpy()]
        
            # Re-indexing the graph.truth_map so that the index points to the correct edges
            #TODO: Replace this with something faster, this is super slow
            for j in range(len(graph.truth_map)):
                if(graph.truth_map[j] >= 0):
                    graph.truth_map[j] = np.where(region_edge_attributes == graph.truth_map[j])[0][0]
                
            if(print_statements):
                print('Num Nodes:',len(graph.x))
                print('Num Edges:',len(graph.y))
                print('Num True Edges:',len(graph.y[graph.y == True]))
                print('Num Truth Tracks:',len(graph.pt))
        
            new_truth_map = graph.truth_map[(graph.pt >= 1000) & (graph.nhits >= 3) & (graph.primary == True) & (graph.radius <= 260.0)]
            count = 0
            for j in range(len(new_truth_map)):
                if(new_truth_map[j] == -1):
                    count+=1

            global_region_count+=count
            global_region_tm+=len(new_truth_map)
            
            if(print_statements):
                print('Num Target Tracks:',len(new_truth_map))
                print('Num Target Tracks w/ No True Edge Match:',count)
                print('Num Target Tracks w/ True Edge Match:',len(new_truth_map)-count)
                print('Efficiency in Target Tracks Region Only:',(len(new_truth_map)-count)/len(new_truth_map))
                print('Efficiency in Target Tracks Full:',(len(new_truth_map)-count)/len(global_new_truth_map))
                print('=============================================')
            
            subgraph_num_nodes.append(len(graph.x))
            subgraph_num_edges.append(len(graph.y))
            subgraph_num_true_edges.append(len(graph.y[graph.y == True]))
            subgraph_construction_efficiency.append((len(new_truth_map)-count)/len(new_truth_map))
            subgraph_construction_purity.append((len(new_truth_map)-count)/len(global_new_truth_map))

            if(save_subgraphs):
                if(graph_num in train_graphs):
                    torch.save(graph,'/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split/module_map/trainset/event'+graph.event_id+graph.region_id+'.pyg')
                elif(graph_num in val_graphs):
                    torch.save(graph,'/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split/module_map/valset/event'+graph.event_id+graph.region_id+'.pyg')
                elif(graph_num in test_graphs):
                    torch.save(graph,'/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split/module_map/testset/event'+graph.event_id+graph.region_id+'.pyg')

                print('Successfully saved graph',graph.event_id,'in Region #',graph.region_id)
            
        if(print_statements):
            print('Sum Efficiency in Target Track`s Full:',(global_region_tm-global_region_count)/len(global_new_truth_map))
            print('Sum Purity in Target Tracks Full:',(global_region_tm-global_region_count)/total_graph_edges)
        sum_graph_construction_efficiency.append((global_region_tm-global_region_count)/len(global_new_truth_map))
        sum_graph_construction_purity.append((global_region_tm-global_count)/total_graph_edges)

if(print_report):
    print('Events:',test_graphs)
    print('=============================================')
    print('Full Graph Avg Nodes:',sum(graph_num_nodes)/len(event_graphs))
    print('Full Graph Avg Edges:',sum(graph_num_edges)/len(event_graphs))
    print('Full Graph Avg True Edges:',sum(graph_num_true_edges)/len(event_graphs))
    print('Full Graph Avg Construction Efficiency:',sum(graph_construction_efficiency)/len(event_graphs))
    print('Full Graph Avg Construction Purity:',sum(graph_construction_purity)/len(event_graphs))
    print('=============================================')
    print('Subgraph Avg Nodes:',sum(subgraph_num_nodes)/(len(event_graphs)*num_phi_regions))
    print('Subgraph Avg Edges:',sum(subgraph_num_edges)/(len(event_graphs)*num_phi_regions))
    print('Subgraph Avg True Edges:',sum(subgraph_num_true_edges)/(len(event_graphs)*num_phi_regions))
    print('=============================================')
    print('Sum Graph Avg Nodes:',sum(subgraph_num_nodes)/(len(event_graphs)))
    print('Sum Graph Avg Edges:',sum(subgraph_num_edges)/(len(event_graphs)))
    print('Sum Graph Avg True Edges:',sum(subgraph_num_true_edges)/(len(event_graphs)))
    print('Sum Graph Avg Construction Efficiency:',sum(sum_graph_construction_efficiency)/len(event_graphs))
    print('Sum Graph Avg Construction Purity:',sum(sum_graph_construction_purity)/len(event_graphs))
    print('=============================================')

#end_time = time.time()
#print('Total Time (sec):',end_time-start_time)
