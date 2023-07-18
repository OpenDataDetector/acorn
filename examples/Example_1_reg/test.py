import torch

file_path = '/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_new_split16/module_map/testset/event0000001000.pyg'
graph = torch.load(file_path)

print(graph)
