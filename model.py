import torch
from torch import nn
from dataclasses import dataclass

class GaussianHead(nn.Module):
    """Affine readout to (mu, logvar) of a diagonal Gaussian, returns a reparameterized sample along with its mu and logvar."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc_mu = nn.Linear(in_dim, out_dim)
        self.fc_logvar = nn.Linear(in_dim, out_dim)
    def forward(self, x):
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        std = torch.exp(0.5 * logvar)
        sample = mu + torch.randn_like(std) * std
        return sample, mu, logvar

def append_gaussian_record(lists, out):
    sample, mu, logvar = out
    lists[0].append(sample); lists[1].append(mu); lists[2].append(logvar)
    return sample

@dataclass
class SingleRegionLfadsConfig:
    nb_neurons: int
    encoder_hidden_size: int
    controller_hidden_size: int
    generator_hidden_size: int
    factors_dim: int
    u_dim: int

class SingleRegionLFADS(nn.Module):
    def __init__(self, config: SingleRegionLfadsConfig):
        super(SingleRegionLFADS, self).__init__()
        self.config = config
        self.init_x_encoder = nn.GRU(input_size = config.nb_neurons, hidden_size=config.encoder_hidden_size, batch_first=True, bidirectional=True)
        self.g0_gaussian_head = GaussianHead(config.encoder_hidden_size * 2, config.generator_hidden_size)
        self.x_encoder = nn.GRU(input_size = config.nb_neurons, hidden_size=config.encoder_hidden_size, batch_first=True, bidirectional=False)
        self.controller = nn.GRUCell(input_size = config.encoder_hidden_size + config.factors_dim, hidden_size=config.controller_hidden_size)
        self.u_gaussian_head = GaussianHead(config.controller_hidden_size, config.u_dim)
        self.generator = nn.GRUCell(input_size = config.u_dim, hidden_size=config.generator_hidden_size)
        self.w_factor = nn.Linear(config.generator_hidden_size, config.factors_dim)
        self.w_r = nn.Linear(config.factors_dim, config.nb_neurons)
        
    def forward(self, x_pre, x):
        """
        Args:
            x_pre: x before onset, shape [batch_size, time_pre, nb_neurons]
            x: x after onset, shape [batch_size, time, nb_neurons]
        """
        g_list = []
        g_mean_list = []
        g_logvar_list = []
        factors_list = []
        controller_state_list = []
        u_list = []
        u_mean_list = []
        u_logvar_list = []
        r_list = []
        
        ## Equation (14): 
        _, e_0 = self.init_x_encoder(x_pre) # e_0 shape: [num_layers (1) * num_directions (2), batch_size, encoder_hidden_size]
        
        ## Equation (15): get the intial generator state g_0 from x_pre
        e_0 = torch.cat([e_0[0], e_0[1]], dim=-1) # e_0 shape: [batch_size, encoder_hidden_size * 2]
        g_0, g_0_mean, g_0_logvar = self.g0_gaussian_head(e_0) # g_0 shape: [batch_size, generator_hidden_size]
        append_gaussian_record([g_list, g_mean_list, g_logvar_list], (g_0, g_0_mean, g_0_logvar))

        ## Equation (12a): use encoder to process x
        e, _ = self.x_encoder(x) # e shape: [batch_size, time, encoder_hidden_size]
        
        ## forward through time steps
        f_0 = self.w_factor(g_0) # f_0 shape: [batch_size, factors_dim]
        factors_list.append(f_0)
        controller_state_list.append(torch.zeros([x.shape[0], self.config.controller_hidden_size], device=x.device)) # controller state at time 0, shape: [batch_size, controller_hidden_size]
        
        for t in range(1,x.shape[1] + 1):
            ## Equation (12b): controller consumes [e_t; f_{t-1}] and updates its state
            controller_input = torch.cat([e[:, t-1, :], factors_list[t-1]], dim=-1)
            controller_output = self.controller(controller_input, controller_state_list[t-1]) # controller_output shape: [batch_size, controller_hidden_size]
            controller_state_list.append(controller_output)
            
            ## Equation (13): sample inferred input u_t from q(u_t | c_t)
            u_t, u_mean_t, u_logvar_t = self.u_gaussian_head(controller_output) # u_t shape: [batch_size, u_dim]
            append_gaussian_record([u_list, u_mean_list, u_logvar_list], (u_t, u_mean_t, u_logvar_t))
            
            ## Equation (2): generator steps given previous state and u_t (no messages in single-region)
            generator_output = self.generator(u_t, g_list[t-1]) # generator_output shape: [batch_size, generator_hidden_size]
            g_list.append(generator_output)

            ## Equation (3): factors are an affine readout of the generator state
            factor_t = self.w_factor(generator_output) # factor_t shape: [batch_size, factors_dim]
            factors_list.append(factor_t)
            
            ## Equation (6): since we deal with spike data, r_t is an exponential readout of the factors
            r_t = torch.exp(self.w_r(factor_t)) # r_t shape: [batch_size, nb_neurons]
            r_list.append(r_t)

        return {
            ## needed for the loss
            "rates": torch.stack(r_list, dim=1),                 # [B, T, N_neu]
            "g0_mu": g_0_mean,                                   # [B, N_gen]
            "g0_logvar": g_0_logvar,                             # [B, N_gen]
            "u_mu": torch.stack(u_mean_list, dim=1),             # [B, T, N_u]
            "u_logvar": torch.stack(u_logvar_list, dim=1),       # [B, T, N_u]
            ## extras for analysis / debugging
            "factors": torch.stack(factors_list, dim=1),         # [B, T+1, N_fac] (includes f_0)
            "g": torch.stack(g_list, dim=1),                     # [B, T+1, N_gen] (includes g_0)
            "u": torch.stack(u_list, dim=1),                     # [B, T, N_u]
        }


from torch.distributions import Poisson


def kl_gaussian_to_isotropic(mu, logvar, prior_var=1.0):
    """KL( N(mu, diag(exp(logvar))) || N(0, prior_var * I) ), summed over the last dim.

    Closed form for two diagonal Gaussians.
    Args:
        mu, logvar: same shape, last dim is the latent dimension.
        prior_var: scalar variance kappa^2 of the isotropic prior.
    Returns:
        KL with the latent dim summed; remaining leading dims preserved.
    """
    var = torch.exp(logvar)
    log_prior_var = torch.log(torch.tensor(prior_var, dtype=mu.dtype, device=mu.device))
    return 0.5 * (var / prior_var + mu.pow(2) / prior_var - 1.0 - logvar + log_prior_var).sum(dim=-1)


def single_region_lfads_loss(
    rates,
    x,
    g0_mu, g0_logvar,
    u_mu, u_logvar,
    beta_g0=1e-4,
    beta_u=1.0,
    prior_var=1.0,
):
    """Negative ELBO for SR-LFADS with Poisson observations.

    Args:
        rates: [B, T, N_neu] predicted firing rates (positive).
        x: [B, T, N_neu] observed spike counts (non-negative integers).
        g0_mu, g0_logvar: [B, N_gen] posterior parameters for g_0.
        u_mu, u_logvar: [B, T, N_u] posterior parameters for u_{1:T}.
        beta_g0, beta_u: KL weights (Table S1: beta_g0 = 1e-4; beta_u searched).
        prior_var: variance of the isotropic Gaussian prior (kappa^2).

    Returns:
        dict with the total loss and its breakdown (per-trial means).
    """
    ## Equation (11): reconstruction term, Poisson NLL summed over time and neurons, mean over batch
    nll = -Poisson(rates).log_prob(x).sum(dim=(1, 2)).mean()

    ## KL on g_0 (one per trial)
    kl_g0 = kl_gaussian_to_isotropic(g0_mu, g0_logvar, prior_var).mean()

    ## KL on u_t (sum over time, mean over batch)
    kl_u = kl_gaussian_to_isotropic(u_mu, u_logvar, prior_var).sum(dim=1).mean()

    loss = nll + beta_g0 * kl_g0 + beta_u * kl_u
    return {"loss": loss, "nll": nll, "kl_g0": kl_g0, "kl_u": kl_u}
