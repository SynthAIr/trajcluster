"""
Implementation of Latent Space Regularization Networks (LSR), based on  https://github.com/kruuZHAW/deep-traffic-generation-paper
"""

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import (Distribution, Independent, MixtureSameFamily,
                                 MultivariateNormal, Normal)
from torch.distributions.categorical import Categorical


class LSR(nn.Module):

    def __init__(self, input_dim: int, out_dim: int, fix_prior: bool = False):
        super().__init__()

        self.input_dim = input_dim
        self.out_dim = out_dim
        self.fix_prior = fix_prior

    def forward(self, hidden: torch.Tensor) -> Distribution:
        raise NotImplementedError()

    def dist_params(self, p: Distribution) -> Tuple:
        raise NotImplementedError()

    def get_posterior(self, dist_params: Tuple) -> Distribution:
        raise NotImplementedError()

    def get_prior(self, batch_size: int) -> Distribution:
        raise NotImplementedError()


class CustomMSF(MixtureSameFamily):

    def rsample(self, sample_shape=torch.Size()):
        assert (
            self.component_distribution.has_rsample
        ), "component_distribution attribute should implement rsample() method"

        weights = self.mixture_distribution._param
        comp = nn.functional.gumbel_softmax(weights, hard=True).unsqueeze(-1)
        samples = self.component_distribution.rsample(sample_shape)
        return (comp * samples).sum(dim=1)


class NormalLSR(LSR):
    def __init__(self, input_dim: int, out_dim: int):
        super().__init__(input_dim, out_dim)

        self.z_loc = nn.Linear(input_dim, out_dim)
        z_log_var_layers = []
        z_log_var_layers.append(nn.Linear(input_dim, out_dim))
        z_log_var_layers.append(nn.Hardtanh(min_val=-6.0, max_val=2.0))
        self.z_log_var = nn.Sequential(*z_log_var_layers)

        self.out_dim = out_dim
        self.dist = Normal

        self.prior_loc = nn.Parameter(torch.zeros((1, out_dim)), requires_grad=False)
        self.prior_log_var = nn.Parameter(
            torch.zeros((1, out_dim)), requires_grad=False
        )
        self.register_parameter("prior_loc", self.prior_loc)
        self.register_parameter("prior_log_var", self.prior_log_var)

    def forward(self, hidden) -> Distribution:
        loc = self.z_loc(hidden)
        log_var = self.z_log_var(hidden)
        return Independent(self.dist(loc, (log_var / 2).exp()), 1)

    def dist_params(self, p: Independent) -> List[torch.Tensor]:
        return [p.base_dist.loc, p.base_dist.scale]

    def get_posterior(self, dist_params: List[torch.Tensor]) -> Independent:
        return Independent(self.dist(dist_params[0], dist_params[1]), 1)

    def get_prior(self) -> Independent:
        return Independent(self.dist(self.prior_loc, (self.prior_log_var / 2).exp()), 1)


class VampPriorLSR(LSR):

    def __init__(
        self,
        original_dim: int,
        original_seq_len: int,
        input_dim: int,
        out_dim: int,
        encoder: nn.Module,
        n_components: int,
    ):
        super().__init__(input_dim, out_dim)

        self.original_dim = original_dim
        self.seq_len = original_seq_len
        self.encoder = encoder
        self.n_components = n_components

        self.dist = MixtureSameFamily
        self.comp = Normal
        self.mix = Categorical

        z_loc_layers = []
        z_loc_layers.append(nn.Linear(input_dim, out_dim))
        self.z_loc = nn.Sequential(*z_loc_layers)

        z_log_var_layers = []
        z_log_var_layers.append(nn.Linear(input_dim, out_dim))
        z_log_var_layers.append(nn.Hardtanh(min_val=-6.0, max_val=2.0))
        self.z_log_var = nn.Sequential(*z_log_var_layers)

        self.idle_input = torch.autograd.Variable(
            torch.eye(n_components, n_components), requires_grad=False
        )

        if torch.cuda.is_available():
            self.idle_input = self.idle_input.cuda()

        pseudo_inputs_layers = []
        pseudo_inputs_layers.append(nn.Linear(n_components, n_components))
        pseudo_inputs_layers.append(nn.ReLU())
        pseudo_inputs_layers.append(
            nn.Linear(
                n_components,
                (original_dim * original_seq_len),
            )
        )
        pseudo_inputs_layers.append(nn.Hardtanh(min_val=-1.0, max_val=1.0))
        self.pseudo_inputs_NN = nn.Sequential(*pseudo_inputs_layers)

        prior_log_var_layers = []
        prior_log_var_layers.append(nn.Linear(input_dim, out_dim))
        prior_log_var_layers.append(nn.Hardtanh(min_val=-6.0, max_val=2.0))
        self.prior_log_var_NN = nn.Sequential(*z_log_var_layers)

        self.prior_weights = nn.Parameter(
            torch.ones((1, n_components)), requires_grad=True
        )

        self.register_parameter("prior_weights", self.prior_weights)

    def forward(self, hidden: torch.Tensor) -> Distribution:

        loc = self.z_loc(hidden)
        log_var = self.z_log_var(hidden)
        scales = (log_var / 2).exp()

        X = self.pseudo_inputs_NN(self.idle_input)

        X = X.view((X.shape[0], self.original_dim, self.seq_len))
        pseudo_h = self.encoder(X)
        self.prior_means = self.z_loc(pseudo_h)
        self.prior_log_vars = self.prior_log_var_NN(pseudo_h)

        return Independent(self.comp(loc, scales), 1)

    def dist_params(self, p: MixtureSameFamily) -> Tuple:
        return [p.base_dist.loc, p.base_dist.scale]

    def get_posterior(self, dist_params: Tuple) -> Distribution:
        return Independent(self.comp(dist_params[0], dist_params[1]), 1)

    def get_prior(self) -> MixtureSameFamily:
        return self.dist(
            self.mix(logits=self.prior_weights.view(self.n_components)),
            Independent(
                self.comp(
                    self.prior_means,
                    (self.prior_log_vars / 2).exp(),
                ),
                1,
            ),
        )


class ExemplarLSR(LSR):

    def __init__(
        self,
        original_dim: int,
        original_seq_len: int,
        input_dim: int,
        out_dim: int,
        encoder: nn.Module,
        prior_trajs,
    ):
        super().__init__(input_dim, out_dim)

        self.original_dim = original_dim
        self.seq_len = original_seq_len
        self.encoder = encoder
        self.prior_trajs = prior_trajs
        self.n_components = prior_trajs.shape[0]

        self.dist = MixtureSameFamily
        self.comp = Normal
        self.mix = Categorical

        self.z_loc = nn.Linear(input_dim, out_dim)
        z_log_var_layers = []
        z_log_var_layers.append(nn.Linear(input_dim, out_dim))
        z_log_var_layers.append(nn.Hardtanh(min_val=-6.0, max_val=2.0))
        self.z_log_var = nn.Sequential(*z_log_var_layers)

        self.prior_weights = nn.Parameter(
            torch.ones((1, self.n_components)), requires_grad=True
        )

        prior_log_var_layers = []
        prior_log_var_layers.append(nn.Linear(input_dim, out_dim))
        prior_log_var_layers.append(nn.Hardtanh(min_val=-6.0, max_val=2.0))
        self.prior_log_var = nn.Sequential(*prior_log_var_layers)

    def forward(self, hidden: torch.Tensor) -> Distribution:

        loc = self.z_loc(hidden)
        log_var = self.z_log_var(hidden)
        scales = (log_var / 2).exp()

        pseudo_h = self.encoder(self.prior_trajs)
        self.prior_means = self.z_loc(pseudo_h)
        self.prior_vars = (self.prior_log_var(pseudo_h) / 2).exp()

        return Independent(self.comp(loc, scales), 1)

    def dist_params(self, p: MixtureSameFamily) -> Tuple:
        return [p.base_dist.loc, p.base_dist.scale]

    def get_posterior(self, dist_params: Tuple) -> Distribution:
        return Independent(self.comp(dist_params[0], dist_params[1]), 1)

    def get_prior(self) -> MixtureSameFamily:
        return self.dist(
            self.mix(logits=self.prior_weights.view(self.n_components)),
            Independent(
                self.comp(
                    self.prior_means,
                    self.prior_vars,
                ),
                1,
            ),
        )


class MultivariateNormalLSR(LSR):

    def __init__(
        self,
        input_dim: int,
        out_dim: int,
        fix_prior: bool = True,
    ):
        super().__init__()

        self.out_dim = out_dim
        self.dist = MultivariateNormal

        self.z_loc = nn.Linear(input_dim, out_dim)

        self.a = nn.Linear(input_dim, out_dim)
        self.w = nn.Linear(input_dim, out_dim)

        self.prior_loc = nn.Parameter(
            torch.zeros((1, out_dim)), requires_grad=not fix_prior
        )
        self.prior_cov = nn.Parameter(torch.eye(out_dim), requires_grad=not fix_prior)
        self.register_parameter("prior_loc", self.prior_loc)
        self.register_parameter("prior_cov", self.prior_cov)

    def forward(self, hidden: torch.Tensor):
        loc = self.z_loc(hidden)

        Id = (
            torch.eye(self.out_dim, device=hidden.device)
            .unsqueeze(0)
            .repeat(hidden.size(0), 1, 1)
        )
        w = F.relu(self.w(hidden)).unsqueeze(-1) + 0.5
        a = F.tanh(self.a(hidden)).unsqueeze(-1)
        cov = Id * w + torch.matmul(a, torch.transpose(a, dim0=-2, dim1=-1))
        scale = torch.linalg.cholesky(cov)
        return MultivariateNormal(loc, scale_tril=scale)

    def dist_params(self, p: MultivariateNormal) -> List[torch.Tensor]:
        return [p.loc, p.covariance_matrix]

    def get_posterior(self, dist_params: List[torch.Tensor]) -> MultivariateNormal:
        return self.dist(dist_params[0], covariance_matrix=dist_params[1])

    def get_prior(self, batch_size: int) -> MultivariateNormal:
        return self.dist(
            self.prior_loc.expand(batch_size, -1),
            self.prior_cov.expand(batch_size, -1, -1),
        )


class GaussianMixtureLSR(LSR):

    def __init__(
        self,
        input_dim: int,
        out_dim: int,
        n_components: int = 1,
        fix_prior: bool = True,
    ):
        super().__init__(input_dim, out_dim, fix_prior)

        self.n_components = n_components

        self.dist = CustomMSF
        self.comp = Normal
        self.mix = Categorical

        self.z_locs = nn.ModuleList(
            [nn.Linear(input_dim, out_dim) for _ in range(n_components)]
        )
        self.z_log_vars = nn.ModuleList(
            [nn.Linear(input_dim, out_dim) for _ in range(n_components)]
        )
        self.z_weights = nn.Linear(input_dim, n_components)

        self.prior_weights = nn.Parameter(
            torch.ones((1, n_components)), requires_grad=not fix_prior
        )

        means = torch.linspace(-1, 1, steps=n_components + 2)[1:-1].unsqueeze(-1)
        self.prior_locs = nn.Parameter(
            means * torch.zeros((1, n_components, out_dim)),
            requires_grad=not fix_prior,
        )
        self.prior_log_vars = nn.Parameter(
            torch.zeros((1, n_components, out_dim)), requires_grad=not fix_prior
        )

        self.register_parameter("prior_weights", self.prior_weights)
        self.register_parameter("prior_locs", self.prior_locs)
        self.register_parameter("prior_log_vars", self.prior_log_vars)

    def forward(self, hidden: torch.Tensor) -> Distribution:
        locs = torch.cat(
            [self.z_locs[n](hidden).unsqueeze(1) for n in range(self.n_components)],
            dim=1,
        )
        log_vars = torch.cat(
            [self.z_log_vars[n](hidden).unsqueeze(1) for n in range(self.n_components)],
            dim=1,
        )

        w = self.z_weights(hidden)
        scales = (log_vars / 2).exp()

        return self.dist(self.mix(logits=w), Independent(self.comp(locs, scales), 1))

    def dist_params(self, p: MixtureSameFamily) -> Tuple:
        return (
            p.mixture_distribution.logits,
            p.component_distribution.base_dist.loc,
            p.component_distribution.base_dist.scale,
        )

    def get_posterior(self, dist_params: Tuple) -> MixtureSameFamily:
        return self.dist(
            self.mix(logits=dist_params[0]),
            Independent(self.comp(dist_params[1], dist_params[2]), 1),
        )

    def get_prior(self, batch_size: int) -> MixtureSameFamily:
        return self.dist(
            self.mix(logits=self.prior_weights.expand(batch_size, -1)),
            Independent(
                self.comp(
                    self.prior_locs.expand(batch_size, -1, -1),
                    (self.prior_log_vars.expand(batch_size, -1, -1) / 2).exp(),
                ),
                1,
            ),
        )
