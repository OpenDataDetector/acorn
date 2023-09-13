from atlasifyf import atlasify
import matplotlib.pyplot as plt
import numpy as np
from gnn4itk_cf.utils.plotting_utils import get_ratio
import re

# Run this .py file separately from the CF code AFTER running module_map_eval.yaml and gnn_eval.yaml
# Takes the output arrays from the two eval stages (which are stored in .txt files by my own modification to eval_utils.py)
# And then makes combined plots for these eval outputs
# TODO: Add in the combined efficiency plotting

def txt_to_list(file_name,temp_list):
    with open(file_name) as f:
        s = f.read()
        split_string = s.split('\n')
        start = '['
        stop = ']'
        start_index = 0
        stop_index = -1
   
        while((len(s) - start_index) > 2):
            left_index = s.find(start,start_index,stop_index)
            right_index = s.find(stop,start_index,stop_index)
            start_index = right_index+1
            string = s[left_index+1:right_index]
            if(len(string) == 0):
                continue
            if(string[0] == '['):
                string = string[1:]
                temp_list.append(string)
            else:
                temp_list.append(string)
    return temp_list

def str_to_int_array(s):
    s = re.sub("\s+", ",", s.strip())
    s = s.split(",")
    s = list(map(int, s))
    return s

def str_to_float_array(s):
    s = re.sub("\s+", ",", s.strip())
    s = s.split(",")
    s = list(map(float, s))
    return s

graph_file_full = '/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/uncorrelated2023/module_map_testOnly/plot_eval_output.txt'
graph_full = []
graph_full = txt_to_list(graph_file_full,graph_full)

gnn_file_full = '/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/uncorrelated2023/gnn_noCut_1000events_h32/plot_eval_output.txt'
gnn_full = []
gnn_full = txt_to_list(gnn_file_full,gnn_full)

fig, ax = plt.subplots(figsize=(8, 6))
ax.errorbar(x=[(a+b)/2.0 for a,b in zip(str_to_float_array(graph_full[0])[1:], str_to_float_array(graph_full[0])[:-1])], 
            y=str_to_float_array(graph_full[3]), 
            xerr=[(a-b)/2.0 for a,b in zip(str_to_float_array(graph_full[0])[1:], str_to_float_array(graph_full[0])[:-1])], 
            yerr=[str_to_float_array(graph_full[4]),str_to_float_array(graph_full[5])], fmt='o', color='tab:blue')
ax.errorbar(x=[(a+b)/2.0 for a,b in zip(str_to_float_array(gnn_full[0])[1:], str_to_float_array(gnn_full[0])[:-1])],
            y=str_to_float_array(gnn_full[3]),
            xerr=[(a-b)/2.0 for a,b in zip(str_to_float_array(gnn_full[0])[1:], str_to_float_array(gnn_full[0])[:-1])],
            yerr=[str_to_float_array(gnn_full[4]),str_to_float_array(gnn_full[5])], fmt='o', color='tab:red')
ax.legend([f"Graph (Total Eff: {sum(str_to_int_array(graph_full[1]))/sum(str_to_int_array(graph_full[2])):.4f})",
           f"GNN (Total Eff: {sum(str_to_int_array(gnn_full[1]))/sum(str_to_int_array(gnn_full[2])):.4f})"],loc='best')
ax.set_xlabel('$p_T [MeV]$', ha='right', x=0.95, fontsize=14)
ax.set_ylabel('Edge-Wise Efficiency', ha='right', y=0.95, fontsize=14)
ax.set_xscale('log')
ax.set_title('Full Detector Graphs (1000 Events) - Edge-wise Efficiency')
atlasify(atlas="Internal",subtext=r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$" +"\n" + r"primaries $t \bar{t}$ and soft interactions" + "\n" + r"Tracks: $p_T \geq 1$GeV, $|\eta| \leq 4$, $n_{hits} \geq 3$, $r \leq 260$mm, no $e^{\pm}$")
fig.savefig("/u/jareddb2/GNN4ITk/plots/uncorrelated2023_combined_pt_edgewise_efficiency_full.png")

fig, ax = plt.subplots(figsize=(8, 6))
ax.errorbar(x=[(a+b)/2.0 for a,b in zip(str_to_float_array(graph_full[6])[1:], str_to_float_array(graph_full[6])[:-1])],
            y=str_to_float_array(graph_full[9]),
            xerr=[(a-b)/2.0 for a,b in zip(str_to_float_array(graph_full[6])[1:], str_to_float_array(graph_full[6])[:-1])],
            yerr=[str_to_float_array(graph_full[10]),str_to_float_array(graph_full[11])], fmt='o', color='tab:blue')
ax.errorbar(x=[(a+b)/2.0 for a,b in zip(str_to_float_array(gnn_full[6])[1:], str_to_float_array(gnn_full[6])[:-1])],
            y=str_to_float_array(gnn_full[9]),
            xerr=[(a-b)/2.0 for a,b in zip(str_to_float_array(gnn_full[6])[1:], str_to_float_array(gnn_full[6])[:-1])],
            yerr=[str_to_float_array(gnn_full[10]),str_to_float_array(gnn_full[11])], fmt='o', color='tab:red')
ax.legend([f"Graph (Total Eff: {sum(str_to_int_array(graph_full[7]))/sum(str_to_int_array(graph_full[8])):.4f})",
           f"GNN (Total Eff: {sum(str_to_int_array(gnn_full[7]))/sum(str_to_int_array(gnn_full[8])):.4f})"],loc='best')
ax.set_xlabel('$\eta$', ha='right', x=0.95, fontsize=14)
ax.set_ylabel('Edge-Wise Efficiency', ha='right', y=0.95, fontsize=14)
ax.set_title('Full Detector Graphs (1000 Events) - Edge-wise Efficiency')
atlasify(atlas="Internal",subtext=r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$" +"\n" + r"primaries $t \bar{t}$ and soft interactions" + "\n" + r"Tracks: $p_T \geq 1$GeV, $|\eta| \leq 4$, $n_{hits} \geq 3$, $r \leq 260$mm, no $e^{\pm}$")
fig.savefig("/u/jareddb2/GNN4ITk/plots/uncorrelated2023_combined_eta_edgewise_efficiency_full.png")
