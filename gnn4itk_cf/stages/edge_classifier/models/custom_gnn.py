from .interaction_gnn import InteractionGNN

import torch
import torch.nn.functional as F


class CustomGNN(InteractionGNN):
    def __init__(self, hparams):
        super().__init__(hparams)


    def output_step(self, x, start, end, e):
        """
        Do not handle undirected here, but pass both to loss function
        """
        classifier_inputs = torch.cat([x[start], x[end], e], dim=1)
        classifier_output = self.output_edge_classifier(classifier_inputs).squeeze(-1)

        return classifier_output


    def validation_epoch_end(self, outputs):

        if len(outputs) > 0:
            loss = torch.stack([x["loss"] for x in outputs]).mean()
            output = torch.cat([x["output"] for x in outputs])

            if "undirected" in self.hparams and self.hparams["undirected"]:
                all_truth = torch.cat([ x["all_truth"].repeat(2) for x in outputs])
                target_truth = torch.cat([x["target_truth"].repeat(2) for x in outputs])
            else:
                all_truth = torch.cat([x["all_truth"] for x in outputs])
                target_truth = torch.cat([x["target_truth"] for x in outputs])


            self.log_metrics(output, all_truth, target_truth, loss)


    def loss_function(self, output, batch):
        y = batch.y.float()
        weights = batch.weights.float()
        if "undirected" in self.hparams and self.hparams["undirected"]:
            y = y.repeat(2)
            weights = weights.repeat(2)

        if "weight" in self.hparams:
            return F.binary_cross_entropy_with_logits(
                output, y, weight=None, pos_weight=torch.tensor(self.hparams["weight"])
            )
        else:
            return F.binary_cross_entropy_with_logits(
                output, y, weight=weights, pos_weight=None
            )


    def save_edge_scores(self, event, output, dataset):
        if "undirected" in self.hparams and self.hparams["undirected"]:
            l = len(output)//2
            output = 0.5 * (output[:l] + output[l:])

        assert len(output) == len(event.y) == len(event.weights)
        super().save_edge_scores(event, output, dataset)


    # def optimizer_step(
    #     self,
    #     epoch,
    #     batch_idx,
    #     optimizer,
    #     optimizer_idx,
    #     optimizer_closure=None,
    #     on_tpu=False,
    #     using_native_amp=False,
    #     using_lbfgs=False,
    # ):
    #     # warm up lr
    #     if (self.hparams["warmup"] is not None) and (
    #         self.trainer.current_epoch < self.hparams["warmup"]
    #     ):
    #         lr_scale = min(
    #             1.0, float(self.trainer.current_epoch + 1) / self.hparams["warmup"]
    #         )
    #         for pg in optimizer.param_groups:
    #             pg["lr"] = lr_scale * self.hparams["lr"]
    #
    #     # update params
    #     optimizer.step(closure=optimizer_closure)
    #     optimizer.zero_grad()
    #
    #
    # def configure_optimizers(self):
    #     optimizer = [
    #         torch.optim.AdamW(
    #             self.parameters(),
    #             lr=(self.hparams["lr"]),
    #             betas=(0.9, 0.999),
    #             eps=1e-08,
    #             amsgrad=True,
    #         )
    #     ]
    #     scheduler = [
    #         {
    #             "scheduler": torch.optim.lr_scheduler.StepLR(
    #                 optimizer[0],
    #                 step_size=self.hparams["patience"],
    #                 gamma=self.hparams["factor"],
    #             ),
    #             "interval": "epoch",
    #             "frequency": 1,
    #         }
    #     ]
    #     return optimizer, scheduler
