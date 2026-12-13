import torch
import torch.nn as nn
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
    def __init__(self, target_channels, z_channels, depth, width, num_sampling_steps, learn_sigma=False, use_kl=False,
                 prediction='epsilon'):  # Added by JA: selectable DDPM objective and network target.
        super(DiffMLPs_DDPM, self).__init__()
        if prediction not in ('epsilon', 'xstart'):
            raise ValueError("prediction must be 'epsilon' or 'xstart'")
        self.prediction = prediction
        self.in_channels = target_channels
        self.net = SimpleMLPAdaLN(
            in_channels=target_channels,
            model_channels=width,
            out_channels=target_channels * 2 if learn_sigma else target_channels,
            z_channels=z_channels,
            num_res_blocks=depth,
        )

        # Modified by JA: select continuous-latent ELBO or the original noise MSE.
        predict_xstart = prediction == 'xstart'
        self.train_diffusion = create_diffusion(timestep_respacing="", noise_schedule="cosine", use_kl=use_kl,
                                                predict_xstart=predict_xstart)
        self.gen_diffusion = create_diffusion(timestep_respacing=num_sampling_steps, noise_schedule="cosine",
                                              predict_xstart=predict_xstart)

    def reset_prediction_head(self):
        """Zero the output projection, as at fresh initialization: the network starts from z0_hat = 0.

        Used when an epsilon checkpoint initializes an xstart model, whose old head predicts noise.
        """
        nn.init.zeros_(self.net.final_layer.linear.weight)
        nn.init.zeros_(self.net.final_layer.linear.bias)

    def forward(self, target, z, mask=None, t=None):
        if t is None:
            # Added by JA: allow for t to be passed in
            t = torch.randint(
                self.train_diffusion.num_timesteps,
                (target.shape[0],),
                device=target.device,
            )

        model_kwargs = dict(c=z)
        # Added by JA: draw the forward-process noise here (training_losses would
        # draw the same tensor first), so the exact noisy input can be exposed.
        noise = torch.randn_like(target)
        loss_dict = self.train_diffusion.training_losses(
            self.net, target, t, model_kwargs, noise=noise,
        )
        loss = loss_dict["loss"]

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
            reduced_steps, 0., diff_dict, model_pred_mode='x0' if self.prediction == 'xstart' else 'eps',
        )

    def sample(self, z, temperature=1.0, cfg=1.0, mar_index=0, mar_steps=18,
               cfg_schedule=None, guidance_recorder=None, cfg_intervention=None,
               transition_callback=None, token_groups=None, cfg_jacobian_callback=None,
               context_latents=None, selected_positions=None):
        device = z.device
        scheduled = cfg_schedule is not None or cfg_intervention is not None
        paired = scheduled or guidance_recorder is not None or not cfg == 1.0
        if paired:
            noise = torch.randn(z.shape[0] // 2, self.in_channels).to(device)
            noise = torch.cat([noise, noise], dim=0)
            model_kwargs = dict(c=z, cfg_scale=cfg, cfg_schedule=cfg_schedule,
                                mar_index=mar_index, mar_steps=mar_steps,
                                guidance_recorder=guidance_recorder,
                                cfg_intervention=cfg_intervention,
                                token_groups=token_groups,
                                cfg_jacobian_callback=cfg_jacobian_callback,
                                context_latents=context_latents,
                                selected_positions=selected_positions)
            sample_fn = self.net.forward_with_cfg
        else:
            noise = torch.randn(z.shape[0], self.in_channels).to(device)
            model_kwargs = dict(c=z)
            sample_fn = self.net.forward

        sampled_token_latent = self.gen_diffusion.p_sample_loop(
            sample_fn, noise.shape, noise, clip_denoised=False, model_kwargs=model_kwargs, progress=False,
            temperature=temperature, **({"cfg_schedule": cfg_schedule,
                                         "mar_index": mar_index,
                                         "mar_steps": mar_steps,
                                         "cfg_intervention": cfg_intervention,
                                         "transition_callback": (
                                             (lambda **event: transition_callback(
                                                 **event, token_groups=token_groups))
                                             if transition_callback is not None else None)}
                                        if paired else {}),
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

    def sample(self, z, temperature=1.0, cfg=1.0, mar_index=0, mar_steps=18,
               cfg_schedule=None, guidance_recorder=None, cfg_intervention=None,
               transition_callback=None, token_groups=None):
        if cfg_schedule is not None or cfg_intervention is not None or guidance_recorder is not None or transition_callback is not None:
            raise ValueError("CFG scheduling/interventions currently require the DDPM sampler")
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

        self.initialize_weights()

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

    def forward(self, x, t, c):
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

        return self.final_layer(x, y)

    def forward_with_cfg(self, x, t, c, cfg_scale, cfg_schedule=None,
                         mar_index=0, mar_steps=18, reverse_index=None, ddpm_steps=None,
                         guidance_recorder=None, cfg_intervention=None,
                         token_groups=None, cfg_jacobian_callback=None,
                         context_latents=None, selected_positions=None):
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        model_out = self.forward(combined, t, c)
        eps, rest = model_out[:, :self.in_channels], model_out[:, self.in_channels:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        scheduled = cfg_schedule is not None or cfg_intervention is not None
        if scheduled:
            if cfg_intervention is not None:
                if reverse_index is None:
                    raise ValueError("causal CFG intervention requires reverse_index")
                reverse_indices = cfg_intervention.get('reverse_indices', ())
                mar_indices = cfg_intervention.get('mar_indices')
                selected = reverse_index in reverse_indices and (mar_indices is None or mar_index in mar_indices)
                cfg_scale = float(cfg_intervention['scale']) if selected else 1.0
            else:
                from experiments.from_scratch.scripts.cfg_schedule import guidance_scale
                if reverse_index is None or ddpm_steps is None:
                    raise ValueError("scheduled CFG requires reverse_index and ddpm_steps")
                cfg_scale = guidance_scale(cfg_schedule, mar_index, mar_steps,
                                           reverse_index, ddpm_steps)
        if guidance_recorder is not None:
            guidance_recorder(mar_index=mar_index, reverse_index=reverse_index,
                              scale=float(cfg_scale), direction=(cond_eps - uncond_eps).detach(),
                              token_groups=token_groups)
        if cfg_jacobian_callback is None:
            half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        else:
            half_eps = cfg_jacobian_callback(
                x_t=half, timestep=t[:len(half)], conditional_z0=cond_eps,
                unconditional_z0=uncond_eps, cfg_scale=float(cfg_scale),
                mar_index=int(mar_index), reverse_index=reverse_index,
                context_latents=context_latents, selected_positions=selected_positions)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=1)
