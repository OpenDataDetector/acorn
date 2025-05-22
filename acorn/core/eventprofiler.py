import torch
import json
import os
import numpy as np

from pytorch_lightning.callbacks import Callback


class TimerCallback(Callback):
    def __init__(self):
        self.timer = Timer("pruning_score.json")
        #print("callback created")

    def on_train_epoch_start(self, trainer, pl_module):
        #print("train epoch start")
        self.timer.start()

    def on_train_epoch_end(self, trainer, pl_module):
        self.timer.stop()



class Timer:
    def __init__(self, output_file, use_cuda=True, skip_n=10):
        self.use_cuda = use_cuda and torch.cuda.is_available()
        self.timings = []
        self.output_file = output_file
        self.skip_n=skip_n


    def start(self):
        if self.use_cuda:
            self.start_event = torch.cuda.Event(enable_timing=True)
            self.end_event = torch.cuda.Event(enable_timing=True)
            self.start_event.record()
        else:
            self.start_time = torch.cuda.get_sync_time()


    def stop(self):
        if self.use_cuda:
            self.end_event.record()
            torch.cuda.synchronize()
            elapsed_time_ms = self.start_event.elapsed_time(self.end_event)
        else:
            self.end_time = torch.cuda.get_sync_time()
            elapsed_time_ms = (self.end_time - self.start_time) * 1000  # convert to ms

        self.timings.append(elapsed_time_ms)
        return elapsed_time_ms


    def time_function(self, func, *args, **kwargs):
        """Times a single function call and records it."""
        self.start()
        func(*args, **kwargs)
        return self.stop()


    def export(self):
        """Automatically called at program exit to export the timings."""
        print(f"Export - skipping {self.skip_n}")
        self.timings = self.timings[self.skip_n:] # skip the first one
        print(
            round(np.mean(self.timings), 4),
            "±",
            round(np.std(self.timings), 4),
            len(self.timings)
        )
        with open(self.output_file, 'w') as f:
            json.dump(self.timings, f, indent=2)
        print(f"[Timer] Timings automatically saved to: {os.path.abspath(self.output_file)}")