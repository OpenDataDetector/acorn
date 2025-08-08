import torch
import json
import os
import numpy as np

from pytorch_lightning.callbacks import Callback
from pytorch_lightning.profilers import AdvancedProfiler
from typing import  Optional
import cProfile
import io
import time
import pstats
import numpy as np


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
            elapsed_time_ms = self.start_event.elapsed_time(self.end_event) # milliseconds
        else:
            self.end_time = torch.cuda.get_sync_time()
            elapsed_time_ms = (self.end_time - self.start_time) #* 1000  # convert to ms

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



class EventProfiler(AdvancedProfiler):

    def __init__(self, niter, debug=True):
        self.niter = niter
        self.forwardSum=0
        self.forwardPerEvent=[]

        self.catSum=0
        self.catPerEvent=[]

        self.reluSum=0
        self.reluPerEvent=[]

        self.linearSum=0
        self.linearPerEvent=[]

        self.batchSum=0
        self.batchPerEvent=[]

        self.batchSizes=[]

        self.debug = debug

        super().__init__()

    def gatherEventStats(self, batch_size):
        def addValue(ti, forwardSum, forwardPerEvent):
            currentTime = ti - forwardSum
            forwardPerEvent.append(currentTime)
            forwardSum += currentTime
            return forwardSum

        self.batchSizes.append(batch_size)
        for action_name, pr in self.profiled_actions.items():
            #print(action_name)
            if action_name == 'forward_step':
                s = io.StringIO()
                ps = pstats.Stats(pr, stream=s).strip_dirs().sort_stats("cumulative")
                ps.print_stats(self.line_count_restriction)
                o = float(s.getvalue().split(" seconds")[0].split(" ")[-1]) 

                self.forwardSum = addValue(o, self.forwardSum, self.forwardPerEvent)

                o = s.getvalue().split("filename:lineno(function)\n")[1]
                o = o.split("\n")
                for e in o:
                    if "built-in" not in e: continue
                    t = e.split(" ")
                    t = [k for k in t if k]
                    if not t[0].isdigit(): continue
                    t = float(t[1])

                    if "cat" in e:
                        self.catSum = addValue(t, self.catSum, self.catPerEvent)

                    if "relu" in e:
                        self.reluSum = addValue(t, self.reluSum, self.reluPerEvent)

                    if "linear" in e:
                        self.linearSum = addValue(t, self.linearSum, self.linearPerEvent)

                    if "layer_norm" in e:
                        self.batchSum = addValue(t, self.batchSum, self.batchPerEvent)


    def teardown(self, stage: Optional[str]) -> None:
        def getVals(arr):
            arr = arr[5:]
            return (
                round(np.mean(arr)*1e3, 3),
                round(np.std(arr), 3)
            )

        print("Forward step", getVals(self.forwardPerEvent))
        print("cat", getVals(self.catPerEvent))
        print("relu", getVals(self.reluPerEvent))
        print("linear", getVals(self.linearPerEvent))
        print("layer_norm", getVals(self.batchPerEvent))


    def old_teardown(self, stage: Optional[str]) -> None:
        if self.debug:
            print("Number of graph nodes")
            print(self.batchSizes)
            print("Forward time per event [s]")
            print(self.forwardPerEvent)
            print("torch.cat time per event [s]")
            print(self.catPerEvent)
            print("relu time per event [s]")
            print(self.reluPerEvent)
            print("linear time per event [s]")
            print(self.linearPerEvent)
            print("batch time per event [s]")
            print(self.batchPerEvent)

        for action_name, pr in self.profiled_actions.items():
            #print(action_name)
            if action_name == 'forward_step':
                s = io.StringIO()
                ps = pstats.Stats(pr, stream=s).strip_dirs().sort_stats("cumulative")
                ps.print_stats(self.line_count_restriction)
                o = s.getvalue().split(" seconds")[0].split(" ")[-1]

                #print(s.getvalue())
                print("FORWARD_TIME total", o, "[s]")
                o = float(o)/self.niter
                #print("FORWARD_TIME per event", "{0:0.2f}".format(o), "[s]")
                o = o*1e3
                print("FORWARD_TIME per event", "{0:0.2f}".format(o), "[ms]")
                print(f"FORWARD_TIME per event {np.mean(self.forwardPerEvent)} {np.std(self.forwardPerEvent)}")
                print(self.forwardPerEvent)
                #o = o*1e3
                #print("FORWARD_TIME per event", "{0:0.2f}".format(o), "[μs]")

                o = s.getvalue().split("filename:lineno(function)\n")[1]
                o = o.split("\n")
                for e in o:
                    if "built-in" not in e: continue
                    t = e.split(" ")
                    t = [k for k in t if k]
                    if not t[0].isdigit(): continue

                    t1 = float(t[1])/self.niter*1e6
                    t2 = float(t[1])/float(t[0])*1e6
                    if "relu" in e:
                        print("relu per event", "{0:0.2f}".format(t1), "[μs]")
                        print("relu per call", "{0:0.2f}".format(t2), "[μs]")

                    if "linear" in e:
                        print("linear per event", "{0:0.2f}".format(t1), "[μs]")
                        print("linear per call", "{0:0.2f}".format(t2), "[μs]")

                    if "layer_norm" in e:
                        print("layer_norm per event", "{0:0.2f}".format(t1), "[μs]")
                        print("layer_norm per call", "{0:0.2f}".format(t2), "[μs]")

                    if "cat" in e:
                        print("cat per event", "{0:0.2f}".format(t1), "[μs]")
                        print("cat per call", "{0:0.2f}".format(t2), "[μs]")

        super().teardown(stage=stage)

    def summary(self) -> str:
        return ""
