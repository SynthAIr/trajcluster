"""
Implementation of abstract classes for Variational Autoencoder (VAE) in Lightning, based on  https://github.com/kruuZHAW/deep-traffic-generation-paper
"""

from argparse import Namespace
from typing import Dict, Tuple, Union

import lightning as L
import torch
import torch.nn as nn
from cartopy.crs import EuroPP
from torch.distributions.distribution import Distribution
from torch.nn import functional as F

from trajcluster.utils import (CollectionBuilder, DatasetParams, IdentifierBuilder,
                           LatLonBuilder, TimestampBuilder)

from .lsr import LSR


class Abstract(L.LightningModule):

    _required_hparams = [
        "lr",
        "lr_step_size",
        "lr_gamma",
        "dropout",
    ]

    def __init__(
        self, dataset_params: DatasetParams, config: Union[Dict, Namespace]
    ) -> None:
        super().__init__()

        self._check_hparams(config)
        self.save_hyperparameters(config)

        self.dataset_params = dataset_params

    def get_builder(self, nb_samples: int, length: int) -> CollectionBuilder:
        builder = CollectionBuilder(
            [
                IdentifierBuilder(nb_samples, length),
                TimestampBuilder(),
            ]
        )
        if "track_unwrapped" in self.dataset_params["features"]:
            if self.dataset_params["info_params"]["index"] == 0:
                builder.append(LatLonBuilder(build_from="azgs"))
            elif self.dataset_params["info_params"]["index"] == -1:
                builder.append(LatLonBuilder(build_from="azgs_r"))
        elif "track" in self.dataset_params["features"]:
            if self.dataset_params["info_params"]["index"] == 0:
                builder.append(LatLonBuilder(build_from="azgs"))
            elif self.dataset_params["info_params"]["index"] == -1:
                builder.append(LatLonBuilder(build_from="azgs_r"))
        elif "x" in self.dataset_params["features"]:
            builder.append(LatLonBuilder(build_from="xy", projection=EuroPP()))

        return builder

    def _check_hparams(self, hparams: Union[Dict, Namespace]):
        for hparam in self._required_hparams:
            if isinstance(hparams, Namespace):
                if hparam not in vars(hparams).keys():
                    raise AttributeError(f"Can't set up network, {hparam} is missing.")
            elif isinstance(hparams, dict):
                if hparam not in hparams.keys():
                    raise AttributeError(f"Can't set up network, {hparam} is missing.")
            else:
                raise TypeError(f"Invalid type for hparams: {type(hparams)}.")


class AE(Abstract):

    _required_hparams = Abstract._required_hparams + [
        "encoding_dim",
        "h_dims",
    ]

    def __init__(
        self, dataset_params: DatasetParams, config: Union[Dict, Namespace]
    ) -> None:
        super().__init__(dataset_params, config)

        self.encoder: nn.Module
        self.decoder: nn.Module
        self.out_activ: nn.Module

    def configure_optimizers(self) -> dict:
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=self.hparams.lr_step_size,
            gamma=self.hparams.lr_gamma,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": scheduler,
        }

    def on_train_start(self) -> None:
        params = {**self.hparams, "hp/valid_loss": 1, "hp/test_loss": 1}

        self.logger.log_hyperparams(params)

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.out_activ(self.decoder(z))
        return z, x_hat

    def training_step(self, batch, batch_idx):
        x, _ = batch
        _, x_hat = self.forward(x)
        loss = F.mse_loss(x_hat, x)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, _ = batch
        _, x_hat = self.forward(x)
        loss = F.mse_loss(x_hat, x)
        self.log("hp/valid_loss", loss)

    def test_step(self, batch, batch_idx):
        x, info = batch
        _, x_hat = self.forward(x)
        loss = F.mse_loss(x_hat, x)
        self.log("hp/test_loss", loss)
        return x, x_hat, info


class VAE(AE):

    _required_hparams = AE._required_hparams + [
        "kld_coef",
        "llv_coef",
        "scale",
        "fix_prior",
    ]

    def __init__(
        self,
        dataset_params: DatasetParams,
        config: Union[Dict, Namespace],
    ) -> None:
        super().__init__(dataset_params, config)

        self.pseudo_gamma = 0.1

        self.scale = nn.Parameter(
            torch.Tensor([self.hparams.scale]), requires_grad=True
        )

        self.lsr: LSR

    def forward(self, x) -> Tuple[Tuple, torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        q = self.lsr(h)
        z = q.rsample()
        x_hat = self.out_activ(self.decoder(z))
        return self.lsr.dist_params(q), z, x_hat

    def training_step(self, batch, batch_idx):
        x, _ = batch
        dist_params, z, x_hat = self.forward(x)

        llv_loss = -self.gaussian_likelihood(x, x_hat)
        llv_coef = self.hparams.llv_coef
        q_zx = self.lsr.get_posterior(dist_params)
        p_z = self.lsr.get_prior()
        kld_loss = self.kl_divergence(z, q_zx, p_z)
        kld_coef = self.hparams.kld_coef

        elbo = kld_coef * kld_loss + llv_coef * llv_loss
        elbo = elbo.mean()

        if self.hparams.reg_pseudo:
            pseudo_X = self.lsr.pseudo_inputs_NN(self.lsr.idle_input)
            pseudo_X = pseudo_X.view((pseudo_X.shape[0], x.shape[1], x.shape[2]))
            pseudo_dist_params, pseudo_z, pseudo_x_hat = self.forward(pseudo_X)

            pseudo_llv_loss = -self.gaussian_likelihood(pseudo_X, pseudo_x_hat)
            pseudo_q_zx = self.lsr.get_posterior(pseudo_dist_params)
            pseudo_kld_loss = self.kl_divergence(pseudo_z, pseudo_q_zx, p_z)

            pseudo_elbo = kld_coef * pseudo_kld_loss + llv_coef * pseudo_llv_loss
            pseudo_elbo = (x.shape[0] / pseudo_X.shape[0]) * pseudo_elbo.mean()
            elbo = elbo + self.pseudo_gamma * pseudo_elbo

        self.log_dict(
            {
                "train_loss": elbo,
                "kl_loss": kld_loss.mean(),
                "recon_loss": llv_loss.mean(),
            }
        )
        return elbo

    def validation_step(self, batch, batch_idx):
        x, _ = batch
        _, _, x_hat = self.forward(x)
        loss = F.mse_loss(x_hat, x)
        self.log("hp/valid_loss", loss)

    def test_step(self, batch, batch_idx):
        x, info = batch
        _, _, x_hat = self.forward(x)
        loss = F.mse_loss(x_hat, x)
        self.log("hp/test_loss", loss)
        return x, x_hat, info

    def gaussian_likelihood(self, x: torch.Tensor, x_hat: torch.Tensor):
        mean = x_hat
        dist = torch.distributions.Normal(mean, self.scale)
        log_pxz = dist.log_prob(x)
        dims = [i for i in range(1, len(x.size()))]
        return log_pxz.sum(dim=dims)

    def kl_divergence(
        self, z: torch.Tensor, p: Distribution, q: Distribution
    ) -> torch.Tensor:
        log_p = p.log_prob(z)
        log_q = q.log_prob(z)
        return log_p - log_q

    def gen_loss(self, x: torch.Tensor, x_hat: torch.Tensor, gamma: torch.Tensor):
        HALF_LOG_TWO_PI = 0.91893

        loggamma = torch.log(gamma)
        return torch.square((x - x_hat) / gamma) / 2.0 + loggamma + HALF_LOG_TWO_PI

    def kl_loss(self, mu: torch.Tensor, std: torch.Tensor):
        logstd = torch.log(std)
        return (torch.square(mu) + torch.square(std) - 2 * logstd - 1) / 2.0
