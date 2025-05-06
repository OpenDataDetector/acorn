import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

import os
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pytorch_lightning.profilers import AdvancedProfiler
from typing import  Optional
import cProfile
import io
import time
import pstats
import numpy as np
import pandas as pd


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
            forwardPerEvent.append(round(currentTime, 5))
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

                # o = s.getvalue().split("filename:lineno(function)\n")[1]
                # o = o.split("\n")
                # for e in o:
                #     if "built-in" not in e: continue
                #     t = e.split(" ")
                #     t = [k for k in t if k]
                #     if not t[0].isdigit(): continue
                #     t = float(t[1])

                #     if "cat" in e:
                #         self.catSum = addValue(t, self.catSum, self.catPerEvent)

                #     if "relu" in e:
                #         self.reluSum = addValue(t, self.reluSum, self.reluPerEvent)

                #     if "linear" in e:
                #         self.linearSum = addValue(t, self.linearSum, self.linearPerEvent)

                #     if "batch_norm" in e:
                #         self.batchSum = addValue(t, self.batchSum, self.batchPerEvent)


    def teardown(self, stage: Optional[str]) -> None:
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
                print("FORWARD_TIME per event", "{0:0.2f}".format(o), "[s]")
                o = o*1e3
                print("FORWARD_TIME per event", "{0:0.2f}".format(o), "[ms]")
                o = o*1e3
                print("FORWARD_TIME per event", "{0:0.2f}".format(o), "[μs]")

                # o = s.getvalue().split("filename:lineno(function)\n")[1]
                # o = o.split("\n")
                # for e in o:
                #     if "built-in" not in e: continue
                #     t = e.split(" ")
                #     t = [k for k in t if k]
                #     if not t[0].isdigit(): continue

                #     t1 = float(t[1])/self.niter*1e6
                #     t2 = float(t[1])/float(t[0])*1e6
                #     if "relu" in e:
                #         print("relu per event", "{0:0.2f}".format(t1), "[μs]")
                #         print("relu per call", "{0:0.2f}".format(t2), "[μs]")

                #     if "linear" in e:
                #         print("linear per event", "{0:0.2f}".format(t1), "[μs]")
                #         print("linear per call", "{0:0.2f}".format(t2), "[μs]")

                #     if "batch_norm" in e:
                #         print("batch_norm per event", "{0:0.2f}".format(t1), "[μs]")
                #         print("batch_norm per call", "{0:0.2f}".format(t2), "[μs]")

                #     if "cat" in e:
                #         print("cat per event", "{0:0.2f}".format(t1), "[μs]")
                #         print("cat per call", "{0:0.2f}".format(t2), "[μs]")

        super().teardown(stage=stage)

    def summary(self) -> str:
        return ""
