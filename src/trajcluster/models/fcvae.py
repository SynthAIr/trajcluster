"""
Implementation Fully-Connected Variational Autoencoder (FCVAE) model, based on https://github.com/kruuZHAW/deep-traffic-generation-paper

"""

from argparse import Namespace
from typing import Dict, Union

import torch
import torch.nn as nn

from trajcluster.networks import FCN
from trajcluster.utils import DatasetParams
from trajcluster.vae import VAE, NormalLSR


class FCVAE(VAE):

    def __init__(
        self,
        dataset_params: DatasetParams,
        config: Union[Dict, Namespace],
    ) -> None:
        super().__init__(dataset_params, config)

        self.example_input_array = torch.rand((1, self.dataset_params["input_dim"]))

        self.encoder = FCN(
            input_dim=self.dataset_params["input_dim"],
            out_dim=self.hparams.h_dims[-1],
            h_dims=self.hparams.h_dims[:-1],
            h_activ=nn.ReLU(),
            dropout=self.hparams.dropout,
        )

        self.lsr = NormalLSR(
            input_dim=self.hparams.h_dims[-1],
            out_dim=self.hparams.encoding_dim,
        )

        self.decoder = FCN(
            input_dim=self.hparams.encoding_dim,
            out_dim=self.dataset_params["input_dim"],
            h_dims=self.hparams.h_dims[::-1],
            h_activ=nn.ReLU(),
            dropout=self.hparams.dropout,
        )

        self.out_activ = nn.Identity()
