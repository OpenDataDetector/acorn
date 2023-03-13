from ..track_regressor_stage import TrackRegressorStage
from .utils import make_mlp

class TrackRegressorMLP(TrackRegressorStage):
    def __init__(self, hparams):
        super().__init__(hparams)

        # Construct architecture
        # -------------------------

        self.network = make_mlp(
            int(hparams["num_hits"] * len(hparams["node_features"])),
            [hparams["hidden"]] * hparams["nb_layer"] + [1],
            hidden_activation=hparams["activation"],
            output_activation=None,
            layer_norm=hparams["layernorm"],
            batch_norm=hparams["batchnorm"],
        )
        self.save_hyperparameters(hparams)

    def forward(self, x):

        x = self.network(x)

        return x