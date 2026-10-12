# Training schedules

Schedules default to advancing once per epoch. To make `StepLR` advance once
per optimizer update, configure:

```yaml
scheduler: StepLR
scheduler_interval: step
warmup: null
warmup_steps: 39340
lr: 0.0005
min_lr: 0.000005
patience: 118020
factor: 0.9
max_epochs: 40
val_check_interval: 10000
```

With `scheduler_interval: step`, `patience` counts optimizer updates, including
warmup. For update number `k`, starting at zero, the learning rate is:

```text
max(min_lr, lr * min(1, (k + 1) / warmup_steps) * factor ** (k // patience))
```

Omit `warmup_steps` or set it to zero to disable the warmup multiplier. Set
`warmup: null` to disable the existing epoch warmup. The step interval currently
supports only `StepLR`; other schedulers retain their epoch-based behavior.
The minimum learning rate also applies during warmup.

Lightning advances the scheduler after each optimizer update, so gradient
accumulation does not speed up the schedule. Standard training checkpoints
include the optimizer and scheduler state; resume from the checkpoint with the
same scheduling configuration to continue the learning-rate sequence.
Restoring the LR schedule mid-epoch does not guarantee the same shuffled event
order: exact data continuation also requires a resumable dataloader or sampler.

`val_check_interval` is forwarded to Lightning. An integer counts **training
batches**, while a float specifies a fraction of the training epoch. The default
is `1.0`, which validates once at the end of each epoch. This does not alter the
optimizer-step schedule. With gradient accumulation, a validation interval of
10,000 batches corresponds to fewer than 10,000 optimizer updates.

Learning-rate logging follows the scheduler interval. Step schedules are logged
at the Trainer's logging cadence; epoch schedules remain logged once per epoch.
