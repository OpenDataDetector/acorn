# Recursive GAT for Object Condensation

This is the directory that contains examples for the one-shot object condensation for tracking using recursive GAT. Before running these examples, please be sure to MODIFY ALL OUTPUT DIRECTORIES (namely `stage_dir`).

The input data are stored in `/global/cfs/cdirs/m2616/object_condensation/ttbar_gnnml_feature_store`.

To train the recursive GAT, run
```
acorn train gnn_ml_train.yaml
```

To train while saving the checkpoints for each epoch, run
```
acorn train gnn_mn_train_mult_epochs.yaml
```


To run the inference, run
```
acorn infer gnn_ml_infer.yaml -c PATH_TO_CHECKPOINT
```

To run the inference, on n epochs, with one every k epochs being used (i.e. for `n=4`  and `k=3`, infer for epoch 0, 3, 6, 9 which are saved in `[stage_dir]/dataset_epoch_n_[the_epoch]`), run
```
acorn infer gnn_ml_infer.yaml -d PATH_TO_DIRECTORY_CONTAINING_CHECKPOINTS -r n k 
```

To run the evaluation, run
```
acorn eval gnn_ml_eval.yaml -c PATH_TO_CHECKPOINT
```

To run the evaluation with the added plot of the evolution of the latent space over the epochs modify the yaml file to choose the epochs, and run
```
acorn eval gnn_ml_eval_latent_plot.yaml -c PATH_TO_CHECKPOINT
```