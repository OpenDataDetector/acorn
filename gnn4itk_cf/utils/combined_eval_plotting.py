from atlasify import atlasify
import matplotlib.pyplot as plt
import numpy as np
from gnn4itk_cf.utils.plotting_utils import get_ratio
import re

# Run this .py file separately from the CF code AFTER running module_map_eval.yaml and gnn_eval.yaml
# Takes the output arrays from the two eval stages (which are stored in .txt files by my own modification to eval_utils.py)
# And then makes combined plots for these eval outputs
# To make a plot, give it the file path for the bin information, the color, the text for the legend, xlabel, ylabel, title, and save path
# To make multiple plots on a figure, pass the file path, color and legend as a list

def make_plot(file_names,colors,legend,xlabel,ylabel,title,save_path):
    fig, ax = plt.subplots(figsize=(8, 6))
    for i in range(len(file_names)):
        single_error_bar(file_names[i],colors[i],ax)
    ax.legend(legend,loc='best')
    ax.set_xlabel(xlabel, ha='right', x=0.95, fontsize=14)
    ax.set_ylabel(ylabel, ha='right', y=0.95, fontsize=14)
    ax.set_title(title)
    atlasify(atlas="Internal",subtext=r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$" +"\n" + r"primaries $t \bar{t}$ and soft interactions" + "\n" + r"Tracks: $p_T \geq 1$GeV, $|\eta| \leq 4$, $n_{hits} \geq 3$, $r \leq 260$mm, no $e^{\pm}$")
    fig.savefig(save_path,bbox_inches='tight',dpi=500)

def single_error_bar(file_name,color,ax):
    temp_list = txt_to_list(file_name)

    ax.errorbar(x=[(a+b)/2.0 for a,b in zip(str_to_float_array(temp_list[0])[1:], str_to_float_array(temp_list[0])[:-1])],
                y=str_to_float_array(temp_list[3]),
                xerr=[(a-b)/2.0 for a,b in zip(str_to_float_array(temp_list[0])[1:], str_to_float_array(temp_list[0])[:-1])],
                yerr=[str_to_float_array(temp_list[4]),str_to_float_array(temp_list[5])],
                fmt='.', color=color)

def calc_tot_eff(file_name):
    temp_list = txt_to_list(file_name)
    return sum(str_to_float_array(temp_list[1]))/sum(str_to_float_array(temp_list[2]))

def txt_to_list(file_name):
    temp_list = []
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
