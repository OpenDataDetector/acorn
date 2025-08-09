import torch
import csv
from pytorch_lightning.callbacks import Callback
    
class MemoryConsumptionCallback(Callback):
    def __init__(self, outputName=""):
        super().__init__()
        self.lastTrace=0
        self.indexToEvent = []
        self.data=[["event_id", "allocated_memory"]]
        self.outputName = outputName

        torch.cuda.memory._record_memory_history()


    def on_predict_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
        torch.cuda.reset_peak_memory_stats()


    def on_predict_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        def memToGb(m):
            return round(m/1e9, 3)

        self.data.append([batch['event_id'][0], memToGb(torch.cuda.max_memory_allocated())])


    def on_predict_end(self, trainer, pl_module):
        #torch.cuda.memory._dump_snapshot(f"memory-snapshot-{self.outputName}.pickle")

        with open(f'memory-summary-{self.outputName}.csv', 'w',) as csvfile:
            writer = csv.writer(csvfile)
            writer.writerows(self.data)
