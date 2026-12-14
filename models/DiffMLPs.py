import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import math
import numpy as np
from diffusions.diffusion import create_diffusion
from diffusions.transport import create_transport, Sampler
from models.pidm_ddim import ddim_sample_x0

#################################################################################
#                                     DiffMLPs                                  #
#################################################################################
class DiffMLPs_DDPM(nn.Module):
    def __init__(self, target_channels, z_channels, depth, width, num_sampling_steps, learn_sigma=False, use_kl=False):  # Added by JA: selectable DDPM objective.
        super(DiffMLPs_DDPM, self).__init__()
        self.in_channels = target_channels
        self.net = SimpleMLPAdaLN(
            in_channels=target_channels,
            model_channels=width,
            out_channels=target_channels * 2 if learn_sigma else target_channels,
            z_channels=z_channels,
            num_res_blocks=depth,
        )

        # Modified by JA: select continuous-latent ELBO or the original noise MSE.
        self.train_diffusion = create_diffusion(timestep_respacing="", noise_schedule="cosine", use_kl=use_kl)
        self.gen_diffusion = create_diffusion(timestep_respacing=num_sampling_steps, noise_schedule="cosine")
        self.last_training_timesteps = None
        self.last_training_token_losses = None

    def forward(self, target, z, mask=None, t=None, temporal_meta=None):
        if t is None:
            # Added by JA: allow for t to be passed in
            t = torch.randint(
                self.train_diffusion.num_timesteps,
                (target.shape[0],),
                device=target.device,
            )

        model_kwargs = dict(c=z)
        if temporal_meta is not None:
            model_kwargs['temporal_meta'] = temporal_meta
        # Added by JA: draw the forward-process noise here (training_losses would
        # draw the same tensor first), so the exact noisy input can be exposed.
        noise = torch.randn_like(target)
        loss_dict = self.train_diffusion.training_losses(
            self.net, target, t, model_kwargs, noise=noise,
        )
        loss = loss_dict["loss"]
        self.last_training_timesteps = t.detach()
        self.last_training_token_losses = loss.detach()

        if mask is not None:
            loss = (loss * mask).sum() / mask.sum()

        # Added by JA: expose clean predictions and the noisy input alongside the data loss.
        noisy_target = self.train_diffusion.q_sample(target, t, noise=noise)
        return loss.mean(), loss_dict["pred_xstart"], noisy_target

    # Added by JA: PIDM sample estimation through the reference ddim_sample_x0.
    def ddim_x0(self, x_t, t, z, reduced_steps=0):
        """Return PIDM's deterministic DDIM estimate of x_0 from x_t.

        reduced_steps=0 maps x_t -> x_1 -> x_0, as proposed in the PIDM manuscript.
        The conditioning z is held fixed for every denoiser call.
        """
        diffusion = self.train_diffusion
        net = diffusion._wrap_model(self.net)
        to_tensor = lambda values: torch.as_tensor(values, device=x_t.device).float()
        alphas = 1.0 - diffusion.betas
        # PIDM's diff_dict keys, built from the training schedule in float64.
        diff_dict = {
            'alphas': to_tensor(alphas),
            'alphas_prod': to_tensor(diffusion.alphas_cumprod),
            'sqrt_recip_alphas_cumprod': to_tensor(diffusion.sqrt_recip_alphas_cumprod),
            'sqrt_recipm1_alphas_cumprod': to_tensor(diffusion.sqrt_recipm1_alphas_cumprod),
            'posterior_mean_coef1': to_tensor(diffusion.posterior_mean_coef1),
            'posterior_mean_coef2': to_tensor(diffusion.posterior_mean_coef2),
            'sqrt_recip_alphas': to_tensor(np.sqrt(1.0 / alphas)),
            'noise_mean_coeff': to_tensor(
                np.sqrt(1.0 / alphas) * (1.0 - alphas) / np.sqrt(1.0 - diffusion.alphas_cumprod)
            ),
        }
        return ddim_sample_x0(
            x_t, t, lambda x, s: net(x, s, c=z), x_t.shape,
            reduced_steps, 0., diff_dict, model_pred_mode='eps',
        )

    def sample(self, z, temperature=1.0, cfg=1.0, temporal_meta=None, return_trace=False):
        device = z.device
        if not cfg == 1.0:
            noise = torch.randn(z.shape[0] // 2, self.in_channels).to(device)
            noise = torch.cat([noise, noise], dim=0)
            model_kwargs = dict(c=z, cfg_scale=cfg)
            if temporal_meta is not None:
                model_kwargs['temporal_meta'] = temporal_meta
            sample_fn = self.net.forward_with_cfg
        else:
            noise = torch.randn(z.shape[0], self.in_channels).to(device)
            model_kwargs = dict(c=z)
            if temporal_meta is not None:
                model_kwargs['temporal_meta'] = temporal_meta
            sample_fn = self.net.forward

        if return_trace:
            trace = []
            final = None
            for step_output in self.gen_diffusion.p_sample_loop_progressive(
                    sample_fn, noise.shape, noise, clip_denoised=False, model_kwargs=model_kwargs,
                    progress=False, temperature=temperature):
                final = step_output
                trace.append(step_output['pred_xstart'])
            return final['sample'], trace
        sampled_token_latent = self.gen_diffusion.p_sample_loop(
            sample_fn, noise.shape, noise, clip_denoised=False, model_kwargs=model_kwargs, progress=False,
            temperature=temperature
        )
        return sampled_token_latent

class DiffMLPs_SiT(nn.Module):
    def __init__(self, target_channels, z_channels, depth, width):
        super(DiffMLPs_SiT, self).__init__()
        self.in_channels = target_channels
        self.net = SimpleMLPAdaLN(
            in_channels=target_channels,
            model_channels=width,
            out_channels=target_channels,
            z_channels=z_channels,
            num_res_blocks=depth,
        )

        self.train_diffusion = create_transport() # default to linear, velocity prediction
        self.gen_diffusion = Sampler(self.train_diffusion)

    def forward(self, target, z, mask=None):
        model_kwargs = dict(c=z)
        loss_dict = self.train_diffusion.training_losses(self.net, target, model_kwargs)
        loss = loss_dict["loss"]
        if mask is not None:
            loss = (loss * mask).sum() / mask.sum()
        return loss.mean()

    def sample(self, z, temperature=1.0, cfg=1.0):
        device = z.device
        if not cfg == 1.0:
            noise = torch.randn(z.shape[0] // 2, self.in_channels).to(device)
            noise = torch.cat([noise, noise], dim=0)
            model_kwargs = dict(c=z, cfg_scale=cfg)
            model_fn = self.net.forward_with_cfg
        else:
            noise = torch.randn(z.shape[0], self.in_channels).to(device)
            model_kwargs = dict(c=z)
            model_fn = self.net.forward
        sample_fn = self.gen_diffusion.sample_ode()  # default to ode sampling
        sampled_token_latent = sample_fn(noise, model_fn, **model_kwargs)[-1]
        return sampled_token_latent

#################################################################################
#                                  DiffMLPs Zoos                                #
#################################################################################
def diffmlps_ddpm_xl(**kwargs):
    return DiffMLPs_DDPM(depth=16, width=1792, num_sampling_steps="50", learn_sigma=False, **kwargs)
def diffmlps_sit_xl(**kwargs):
    return DiffMLPs_SiT(depth=16, width=1792, **kwargs)

DiffMLPs_models = {
    'DDPM-XL': diffmlps_ddpm_xl, 'SiT-XL': diffmlps_sit_xl,
}

#################################################################################
#                                Inner Architectures                            #
#################################################################################
def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class ResBlock(nn.Module):
    """
    A residual block that can optionally change the number of channels.
    :param channels: the number of input channels.
    """

    def __init__(
        self,
        channels
    ):
        super().__init__()
        self.channels = channels

        self.in_ln = nn.LayerNorm(channels, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels, bias=True),
            nn.SiLU(),
            nn.Linear(channels, channels, bias=True),
        )

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(channels, 3 * channels, bias=True)
        )

    def forward(self, x, y):
        shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(y).chunk(3, dim=-1)
        h = modulate(self.in_ln(x), shift_mlp, scale_mlp)
        h = self.mlp(h)
        return x + gate_mlp * h


class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """
    def __init__(self, model_channels, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(model_channels, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(model_channels, out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_channels, 2 * model_channels, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class TemporalResidualAdapter(nn.Module):
    """Residual adapter over selected DDPM token states on an explicit time grid."""
    def __init__(self, channels, bottleneck, kernel_size):
        super().__init__()
        if kernel_size not in (1, 5):
            raise ValueError('the controlled comparison supports kernel sizes 1 and 5')
        self.kernel_size = kernel_size
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.in_proj = nn.Linear(channels, bottleneck)
        self.temporal = nn.Conv1d(
            bottleneck, bottleneck, kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        self.out_proj = nn.Linear(bottleneck, channels)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x, valid_mask):
        # x [groups, time, channels]; valid_mask excludes padding, visible tokens,
        # and tokens that are not current DDPM queries. Original positions are
        # retained in this grid, so removed tokens never become new neighbors.
        m = valid_mask.unsqueeze(-1).to(x.dtype)
        h = F.silu(self.in_proj(self.norm(x * m)))
        h = self.temporal(h.transpose(1, 2)).transpose(1, 2)
        h = F.silu(h)
        return self.out_proj(h) * m


class SimpleMLPAdaLN(nn.Module):
    """
    The MLP for Diffusion Loss.
    :param in_channels: channels in the input Tensor.
    :param model_channels: base channel count for the model.
    :param out_channels: channels in the output Tensor.
    :param z_channels: channels in the condition.
    :param num_res_blocks: number of residual blocks per downsample.
    """

    def __init__(
        self,
        in_channels,
        model_channels,
        out_channels,
        z_channels,
        num_res_blocks,
        grad_checkpointing=False
    ):
        super().__init__()

        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.grad_checkpointing = grad_checkpointing
        self.active_temporal_adapter = None
        self.collect_adapter_stats = False
        self.last_adapter_delta_rms = 0.0
        self.last_base_output_rms = 0.0

        self.time_embed = TimestepEmbedder(model_channels)
        self.cond_embed = nn.Linear(z_channels, model_channels)

        self.input_proj = nn.Linear(in_channels, model_channels)

        res_blocks = []
        for i in range(num_res_blocks):
            res_blocks.append(ResBlock(
                model_channels,
            ))

        self.res_blocks = nn.ModuleList(res_blocks)
        self.final_layer = FinalLayer(model_channels, out_channels)
        self.temporal_adapters = nn.ModuleDict()

        self.initialize_weights()

    def add_temporal_adapter(self, name, receptive_field):
        if name in self.temporal_adapters:
            raise ValueError(f'temporal adapter {name!r} already exists')
        if receptive_field == 1:
            # 33-wide pointwise adapter matches the 32-wide 5-token adapter
            # within 1% while keeping every operation token-local.
            bottleneck, kernel_size = 33, 1
        elif receptive_field == 5:
            bottleneck, kernel_size = 32, 5
        else:
            raise ValueError('receptive_field must be 1 or 5')
        adapter = TemporalResidualAdapter(self.model_channels, bottleneck, kernel_size)
        self.temporal_adapters[name] = adapter
        return adapter

    def _apply_temporal_adapter(self, x, temporal_meta):
        if temporal_meta is None:
            raise ValueError('temporal metadata is required when a temporal adapter is active')
        name = temporal_meta['adapter_name']
        if name not in self.temporal_adapters:
            raise KeyError(f'unknown temporal adapter {name!r}')
        groups = int(temporal_meta['group_count'])
        length = int(temporal_meta['sequence_length'])
        group_ids = temporal_meta['group_ids'].long()
        positions = temporal_meta['positions'].long()
        if group_ids.shape != (x.shape[0],) or positions.shape != (x.shape[0],):
            raise ValueError('temporal row metadata does not align with flattened DDPM rows')
        if group_ids.numel() and (int(group_ids.min()) < 0 or int(group_ids.max()) >= groups):
            raise ValueError('temporal group id is outside the explicit sample/replica grid')
        if positions.numel() and (int(positions.min()) < 0 or int(positions.max()) >= length):
            raise ValueError('temporal token position is outside the original sequence')
        flat_indices = group_ids * length + positions
        full_shape = (groups * length, x.shape[-1])
        full = x.new_zeros(full_shape).index_copy(0, flat_indices, x)
        valid = torch.zeros(groups * length, device=x.device, dtype=torch.bool)
        valid[flat_indices] = True
        full = full.view(groups, length, x.shape[-1])
        valid = valid.view(groups, length)
        residual = self.temporal_adapters[name](full, valid).reshape(groups * length, -1)
        return x + residual.index_select(0, flat_indices)

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize timestep embedding MLP
        nn.init.normal_(self.time_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.time_embed.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers
        for block in self.res_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def forward(self, x, t, c, temporal_meta=None):
        """
        Apply the model to an input batch.
        :param x: an [N x C x ...] Tensor of inputs.
        :param t: a 1-D batch of timesteps.
        :param c: conditioning from AR transformer.
        :return: an [N x C x ...] Tensor of outputs.
        """
        x = self.input_proj(x)
        t = self.time_embed(t)
        c = self.cond_embed(c)

        y = t + c

        if self.grad_checkpointing and not torch.jit.is_scripting():
            for block in self.res_blocks:
                x = checkpoint(block, x, y)
        else:
            for block in self.res_blocks:
                x = block(x, y)

        if temporal_meta is not None:
            adapted = self._apply_temporal_adapter(x, temporal_meta)
            if self.collect_adapter_stats:
                with torch.no_grad():
                    base_output = self.final_layer(x, y)
            x = adapted
            output = self.final_layer(x, y)
            if self.collect_adapter_stats:
                self.last_adapter_delta_rms = float((output.detach() - base_output).float().square().mean().sqrt().cpu())
                self.last_base_output_rms = float(base_output.float().square().mean().sqrt().cpu())
            return output

        return self.final_layer(x, y)

    def forward_with_cfg(self, x, t, c, cfg_scale, temporal_meta=None):
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        model_out = self.forward(combined, t, c, temporal_meta=temporal_meta)
        eps, rest = model_out[:, :self.in_channels], model_out[:, self.in_channels:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=1)
