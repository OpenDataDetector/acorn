```bash
python scripts/count_node_edges.py

```

```bash
time python scripts/plot_edge_perf.py '/global/home/users/xju/projects/ITk/BugFixed2023Data/full_features/filtering_PermuInv_v2/valset/event[['\''000000006'\'']]
.pyg' -o results/perf_filter_permutation_inv_validation
```


## Results

```bash
(torch) [xju@exalearn5 commonframework]$ python scripts/plot_edge_perf.py /global/home/users/xju/projects/ITk/BugFixed2023Data/full_features/filtering_PermuInv_v3/valset/event\[\[\'000000025\'\]\].pyg -o results/perf_filter_permuinv_v3_validation
                     0.10    0.50    0.80
Accuracy:            0.7106 0.8370 0.9012
Precision (purity):  0.0592 0.0921 0.1345
Recall (efficiency): 0.9098 0.8131 0.7301
AUC: 0.9121
                     0.10    0.50    0.80
Accuracy:            0.7078 0.8382 0.9051
Precision (purity):  0.0148 0.0264 0.0436
Recall (efficiency): 0.9987 0.9957 0.9828
AUC: 0.9839
```

```
python scripts/plot_edge_perf.py  /global/home/users/xju/projects/ITk/BugFixed2023Data/full_features/directionalGNN_v3/valset/event\[\[\[\'000000014\'\]\]\].pyg  -o results/perf_gnn_directionalGNN_v3_validation -t 0.5
```