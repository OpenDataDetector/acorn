import torch
import numpy as np

event_graphs = np.arange(100,200,1)
train_graphs = [101,103,104,105,106,107,109,110,111,112,113,115,116,117,118,119,120,121,122,124,127,129,131,132,133,134,135,136,137,138,140,141,142,143,144,145,146,147,148,150,151,152,156,157,158,159,160,161,162,163,165,166,167,168,169,170,171,172,173,174,175,178,179,180,181,182,183,184,185,186,187,188,189,193,194,195,196,197,198,199]
test_graphs = [100,114,125,128,139,149,155,164,177,192]
val_graphs = [102,108,123,126,130,153,154,176,190,191]


for graph_num in event_graphs:
        print('Starting Event:',graph_num)
        if(graph_num in train_graphs):
            file_path = '/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_new/module_map_new/trainset/event000000'+str(graph_num)+'.pyg'
        elif(graph_num in val_graphs):
            file_path = '/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_new/module_map_new/valset/event000000'+str(graph_num)+'.pyg'
        elif(graph_num in test_graphs):
            file_path = '/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_new/module_map_new/testset/event000000'+str(graph_num)+'.pyg'
        else:
            print('EVENT NUMBER NOT IN ANY DATASET')
            continue
        
        graph = torch.load(file_path)
        graph.region_id = '0'

        if(graph_num in train_graphs):
            torch.save(graph,'/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_new/module_map/trainset/event'+graph.event_id+graph.region_id+'.pyg')
        elif(graph_num in val_graphs):
            torch.save(graph,'/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_new/module_map/valset/event'+graph.event_id+graph.region_id+'.pyg')
        elif(graph_num in test_graphs):
            torch.save(graph,'/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_new/module_map/testset/event'+graph.event_id+graph.region_id+'.pyg')

        print('Successfully saved graph',graph.event_id,'in Region #',graph.region_id) 


