import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import clip
import math
from functools import partial
from timm.models.vision_transformer import Mlp
from models.DiffMLPs import DiffMLPs_models
from utils.eval_utils import eval_decorator
from utils.train_utils import lengths_to_mask, uniform, get_mask_subset_prob, cosine_schedule
from experiments.from_scratch.scripts.cfg_schedule import SCHEDULES

#################################################################################
#                                      MARDM                                    #
#################################################################################
class MARDM(nn.Module):
    def __init__(self, ae_dim, cond_mode, latent_dim=256, ff_size=1024, num_layers=8,
                 num_heads=4, dropout=0.2, clip_dim=512,
                 diffmlps_batch_mul=4, diffmlps_model='DDPM-XL', cond_drop_prob=0.1,
                 clip_version='ViT-B/32', use_kl=False, contact_conditioning=False, prediction='epsilon',
                 contact_attention_heads=8,
                 **kargs):  # Added by JA: DDPM loss selection.
        super(MARDM, self).__init__()

        self.ae_dim = ae_dim
        self.latent_dim = latent_dim
        self.clip_dim = clip_dim
        self.dropout = dropout
        self.contact_conditioning = contact_conditioning

        self.cond_mode = cond_mode
        self.cond_drop_prob = cond_drop_prob

        if self.cond_mode == 'action':
            assert 'num_actions' in kargs
            self.num_actions = kargs.get('num_actions', 1)
            self.encode_action = partial(F.one_hot, num_classes=self.num_actions)
        # --------------------------------------------------------------------------
        # MAR Tranformer
        print('Loading MARTransformer...')
        self.input_process = InputProcess(self.ae_dim, self.latent_dim)
        self.position_enc = PositionalEncoding(self.latent_dim, self.dropout)

        self.MARTransformer = nn.ModuleList([
            MARTransBlock(self.latent_dim, num_heads, mlp_size=ff_size,
                          drop_out=self.dropout, contact_conditioning=contact_conditioning,
                          contact_attention_heads=contact_attention_heads)
            for _ in range(num_layers)
        ])

        if self.cond_mode == 'text':
            self.cond_emb = nn.Linear(self.clip_dim, self.latent_dim)
        elif self.cond_mode == 'action':
            self.cond_emb = nn.Linear(self.num_actions, self.latent_dim)
        elif self.cond_mode == 'uncond':
            self.cond_emb = nn.Identity()
        else:
            raise KeyError("Unsupported condition mode!!!")

        self.mask_latent = nn.Parameter(torch.zeros(1, 1, self.ae_dim))

        # Added by JA: optional plantar-geometry / contact-path conditioning (PhysMARD).
        self.contact_adapter = ContactConditioning(self.latent_dim) if contact_conditioning else None

        self.apply(self.__init_weights)
        for block in self.MARTransformer:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
            if contact_conditioning:
                for attention in (block.geometry_cross_attn, block.contact_cross_attn):
                    nn.init.zeros_(attention.output.weight)
                    nn.init.zeros_(attention.output.bias)

        if self.cond_mode == 'text':
            print('Loading CLIP...')
            self.clip_version = clip_version
            self.clip_model = self.load_and_freeze_clip(clip_version)

        # --------------------------------------------------------------------------
        # DiffMLPs
        print('Loading DiffMLPs...')
        # Modified by JA: pass the loss option only to DDPM.
        diffmlps_kwargs = dict(target_channels=self.ae_dim, z_channels=self.latent_dim)
        if diffmlps_model == 'DDPM-XL':
            diffmlps_kwargs.update(use_kl=use_kl, prediction=prediction)
        elif use_kl or prediction != 'epsilon':
            raise ValueError('use_kl and xstart prediction are supported only for DDPM.')
        self.DiffMLPs = DiffMLPs_models[diffmlps_model](**diffmlps_kwargs)
        self.diffmlps_batch_mul = diffmlps_batch_mul

    def __init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            if module.bias is not None:
                nn.init.zeros_(module.bias)
            if module.weight is not None:
                nn.init.ones_(module.weight)

    def load_and_freeze_clip(self, clip_version):
        clip_model, clip_preprocess = clip.load(clip_version, device='cpu', jit=False)
        assert torch.cuda.is_available()
        clip.model.convert_weights(clip_model)

        clip_model.eval()
        for p in clip_model.parameters():
            p.requires_grad = False
        return clip_model

    def encode_text(self, raw_text):
        device = next(self.parameters()).device
        text = clip.tokenize(raw_text, truncate=True).to(device)
        feat_clip_text = self.clip_model.encode_text(text).float()
        return feat_clip_text

    def mask_cond(self, cond, force_mask=False):
        bs, d =  cond.shape
        if force_mask:
            return torch.zeros_like(cond)
        elif self.training and self.cond_drop_prob > 0.:
            mask = torch.bernoulli(torch.ones(bs, device=cond.device) * self.cond_drop_prob).view(bs, 1)
            return cond * (1. - mask)
        else:
            return cond

    def contact_tokens(self, geometry, contact_states, padding_mask):
        """Encode (g, s) once: global [B, latent] and per-token [B, L, latent] conditions."""
        if geometry is None and contact_states is None:
            return None
        if geometry is None or contact_states is None or self.contact_adapter is None:
            raise ValueError('geometry and contact_states require contact_conditioning=True, together')
        return self.contact_adapter(geometry, contact_states, padding_mask.shape[1], ~padding_mask)

    def forward(self, latents, cond, padding_mask, force_mask=False, mask=None, contact=None):
        cond = self.mask_cond(cond, force_mask=force_mask)
        x = self.input_process(latents)
        cond = self.cond_emb(cond)
        x = self.position_enc(x)
        geometry_context = contact_context = contact_padding_mask = None
        if contact is not None:
            # Contact conditions remain active in the text-null CFG branch.
            geometry_context, contact_context, contact_padding_mask = contact
        x = x.permute(1, 0, 2)
        if mask is not None: # hard pseudo reorder, in practice, after pe, for transformer encoder architecture should be near same without hard because of bidirectional attention.
            sort_indices = torch.argsort(mask.to(torch.float), dim=1)
            x = torch.gather(x, dim=1, index=sort_indices.unsqueeze(-1).expand(-1, -1, x.size(-1)))
            inverse_indices = torch.argsort(sort_indices, dim=1)
            padding_mask = torch.gather(padding_mask, dim=1, index=sort_indices)

        for block in self.MARTransformer:
            x = block(x, cond, padding_mask, geometry_context,
                      contact_context, contact_padding_mask)
        if mask is not None:
            x = torch.gather(x, dim=1, index=inverse_indices.unsqueeze(-1).expand(-1, -1, x.size(-1)))
        return x

    def forward_loss(self, latents, y, m_lens, *, shared_timesteps=False,
                     return_details=False, geometry=None, contact_states=None):
        """Compute the base loss, optionally exposing tensors for subclass objectives."""
        latents = latents.permute(0, 2, 1)
        b, l, d = latents.shape
        device = latents.device

        non_pad_mask = lengths_to_mask(m_lens, l)
        latents = torch.where(non_pad_mask.unsqueeze(-1), latents, torch.zeros_like(latents))

        target = latents.clone().detach()
        input = latents.clone()

        force_mask = False
        if self.cond_mode == 'text':
            with torch.no_grad():
                cond_vector = self.encode_text(y)
        elif self.cond_mode == 'action':
            cond_vector = self.enc_action(y).to(device).float()
        elif self.cond_mode == 'uncond':
            cond_vector = torch.zeros(b, self.latent_dim).float().to(device)
            force_mask = True
        else:
            raise NotImplementedError("Unsupported condition mode!!!")

        rand_time = uniform((b,), device=device)
        rand_mask_probs = cosine_schedule(rand_time)
        num_masked = (l * rand_mask_probs).round().clamp(min=1)
        batch_randperm = torch.rand((b, l), device=device).argsort(dim=-1)
        mask = batch_randperm < num_masked.unsqueeze(-1)
        mask &= non_pad_mask
        mask_rlatents = get_mask_subset_prob(mask, 0.1)
        rand_latents = torch.randn_like(input)
        input = torch.where(mask_rlatents.unsqueeze(-1), rand_latents, input)
        mask_mlatents = get_mask_subset_prob(mask & ~mask_rlatents, 0.88)
        input = torch.where(mask_mlatents.unsqueeze(-1), self.mask_latent.repeat(b, l, 1), input)

        contact = self.contact_tokens(geometry, contact_states, ~non_pad_mask)
        z = self.forward(input, cond_vector, ~non_pad_mask, force_mask, contact=contact)
        clean_sequence = target
        sequence_mask = mask
        num_selected = int(sequence_mask.sum().item())
        if num_selected == 0:
            raise ValueError("No valid masked tokens selected")

        target = target.reshape(b * l, -1).repeat(self.diffmlps_batch_mul, 1)
        z = z.reshape(b * l, -1).repeat(self.diffmlps_batch_mul, 1)
        mask = mask.reshape(b * l).repeat(self.diffmlps_batch_mul)
        target = target[mask]
        z = z[mask]
        sequence_t = None
        token_t = None
        if shared_timesteps:
            if not hasattr(self.DiffMLPs, "train_diffusion"):
                raise ValueError("Shared diffusion timesteps require the DDPM branch")
            # Each sequence shares one timestep across its tokens and replicas.
            sequence_t = torch.randint(
                self.DiffMLPs.train_diffusion.num_timesteps,
                (b,), device=device,
            )
            token_t = sequence_t[:, None].expand(b, l)[sequence_mask]
            token_t = token_t.repeat(self.diffmlps_batch_mul)
            output = self.DiffMLPs(z=z, target=target, t=token_t)
        else:
            output = self.DiffMLPs(z=z, target=target)

        # DDPM returns clean predictions and noisy inputs too; SiT returns only the scalar loss.
        loss, predicted_tokens, noisy_tokens = output if isinstance(output, tuple) else (output, None, None)
        if hasattr(self.DiffMLPs, "train_diffusion") and self.DiffMLPs.train_diffusion.loss_type.is_vb():
            # JA: Sum the KL/VLB contributions over each motion's selected
            # tokens and their coordinates, then average over the batch dimension.
            # Use natural-log units (nats), matching the summed physics NLL.
            # This conversion is necessary for faithful ELBO accounting;
            # the joint probabilistic model must also justify the combined loss.
            #
            # Only KL/VLB losses have this likelihood interpretation (is_vb).
            #
            # Let:
            #   N = selected tokens across the batch, before replication
            #   D = coordinates per latent token (512)
            #   B = motion sequences in the batch
            #   K = noisy training copies of each selected token (4)
            #   T = diffusion timesteps (50)
            #   a = sampled coordinate-wise KL or endpoint NLL, in nats
            #
            # The current scalar is:
            #   L_original = T / (K * N * D * ln(2)) * sum_{tokens,copies,coords} a
            #
            # We want:
            #   L_data = T / (K * B) * sum_{tokens,copies,coords} a
            #          = L_original * N * D * ln(2) / B
            #
            # This sums coordinates and tokens within each sequence, while
            # averaging the K noisy copies and the B sequences. T is already
            # included, so do not multiply by T again.
            #
            # Complete the bound with the terminal prior:
            #   L_prior = D * ln(2) / B * sum_{selected tokens} prior_bpd
            #   L_complete = L_data + L_prior
            #
            # The prior measures KL(q(z_T | z_0) || N(0, I)) at the final
            # diffusion step. Its value is computed directly from the clean
            # target and the noise schedule, without sampling noise or time.
            # target contains K identical copies of the selected clean tokens;
            # target[:num_selected] keeps one copy of each. Count the prior
            # once per token, without multiplying by K or T.
            loss = loss * num_selected * d * math.log(2.0) / b

            prior_bpd = self.DiffMLPs.train_diffusion._prior_bpd(
                target[:num_selected]
            )
            loss += prior_bpd.sum() * d * math.log(2.0) / b

        if return_details:
            return {
                "loss": loss,
                "predicted_tokens": predicted_tokens,
                "clean_sequence": clean_sequence,
                "sequence_mask": sequence_mask,
                "target": target,
                "num_selected": num_selected,
                "sequence_t": sequence_t,
                "noisy_tokens": noisy_tokens,
                "token_cond": z,
                "token_t": token_t,
            }
        return loss

    def forward_with_CFG(self, latents, cond_vector, padding_mask, cfg=3, mask=None, force_mask=False, hard_pseudo_reorder=False,
                         contact=None, mar_index=0, mar_steps=18, cfg_schedule=None,
                         guidance_recorder=None, cfg_intervention=None,
                         transition_callback=None, cfg_jacobian_callback=None):
        if hard_pseudo_reorder:
            reorder_mask = mask.clone()
        else:
            reorder_mask = None
        if force_mask:
            return self.forward(latents, cond_vector, padding_mask, force_mask=True, mask=reorder_mask,
                                contact=contact)

        b_orig, l = latents.shape[:2]
        logits = self.forward(latents, cond_vector, padding_mask, mask=reorder_mask, contact=contact)
        scheduled = cfg_schedule is not None
        paired = cfg != 1 or scheduled or guidance_recorder is not None or cfg_intervention is not None
        if paired:
            aux_logits = self.forward(latents, cond_vector, padding_mask, force_mask=True, mask=reorder_mask,
                                      contact=contact)
            mixed_logits = torch.cat([logits, aux_logits], dim=0)
        else:
            mixed_logits = logits
        b, l, d = mixed_logits.size()
        if mask is not None:
            mask2 = (torch.cat([mask, mask], dim=0) if paired else mask).reshape(b * l)
            mixed_logits = (mixed_logits.reshape(b * l, d))[mask2]
        else:
            mixed_logits = mixed_logits.reshape(b * l, d)
        token_groups = None
        if guidance_recorder is not None:
            if mask is None:
                token_groups = torch.arange(b_orig, device=latents.device).repeat_interleave(l)
            else:
                token_groups = torch.arange(b_orig, device=latents.device).unsqueeze(1).expand(b_orig, l)[mask]
        jacobian_kwargs = {}
        if cfg_jacobian_callback is not None:
            jacobian_kwargs = {
                'cfg_jacobian_callback': cfg_jacobian_callback,
                'context_latents': latents,
                'selected_positions': (torch.nonzero(mask, as_tuple=False) if mask is not None
                                       else torch.cartesian_prod(torch.arange(b_orig, device=latents.device),
                                                                 torch.arange(l, device=latents.device))),
            }
        output = self.DiffMLPs.sample(mixed_logits, 1, cfg, mar_index=mar_index,
                                      mar_steps=mar_steps, cfg_schedule=cfg_schedule,
                                      guidance_recorder=guidance_recorder,
                                      cfg_intervention=cfg_intervention,
                                      transition_callback=transition_callback,
                                      token_groups=token_groups, **jacobian_kwargs)
        if paired:
            scaled_logits, _ = output.chunk(2, dim=0)
        else:
            scaled_logits = output
        if mask is not None:
            latents = latents.reshape(b_orig * l, self.ae_dim)
            latents[mask.reshape(b_orig * l)] = scaled_logits
            scaled_logits = latents.reshape(b_orig, l, self.ae_dim)

        return scaled_logits
    
    @torch.no_grad()
    @eval_decorator
    def generate(self,
                 conds,
                 m_lens,
                 timesteps: int,
                 cond_scale: int,
                 temperature=1,
                 force_mask=False,
                 hard_pseudo_reorder=False,
                 geometry=None,
                 contact_states=None,
                 cfg_schedule=None,
                 guidance_recorder=None,
                 iteration_callback=None,
                 cfg_intervention=None,
                 transition_callback=None,
                 cfg_jacobian_callback=None,
                 ):
        if cfg_schedule is not None and cfg_schedule not in SCHEDULES:
            raise ValueError("unknown cfg_schedule: " + str(cfg_schedule))
        device = next(self.parameters()).device
        l = max(m_lens)
        b = len(m_lens)

        if self.cond_mode == 'text':
            with torch.no_grad():
                cond_vector = self.encode_text(conds)
        elif self.cond_mode == 'action':
            cond_vector = self.enc_action(conds).to(device)
        elif self.cond_mode == 'uncond':
            cond_vector = torch.zeros(b, self.latent_dim).float().to(device)
        else:
            raise NotImplementedError("Unsupported condition mode!!!")

        padding_mask = ~lengths_to_mask(m_lens, l)
        # (g, s) are encoded once and kept fixed for the whole remasking trajectory. Text-only
        # generation draws them from an attached sampler (g ~ p(g), s ~ p(s | text)).
        if geometry is None and contact_states is None and getattr(self, 'contact_sampler', None):
            geometry, contact_states = self.contact_sampler(conds, m_lens)
        contact = self.contact_tokens(geometry, contact_states, padding_mask)

        latents = torch.where(padding_mask.unsqueeze(-1), torch.zeros(b, l, self.ae_dim).to(device),
                          self.mask_latent.repeat(b, l, 1))
        masked_rand_schedule = torch.where(padding_mask, 1e5, torch.rand_like(padding_mask, dtype=torch.float))

        for iteration, (timestep, steps_until_x0) in enumerate(zip(torch.linspace(0, 1, timesteps, device=device), reversed(range(timesteps)))):
            previous_mask = is_mask if iteration else torch.ones_like(padding_mask) & ~padding_mask
            rand_mask_prob = cosine_schedule(timestep)
            num_masked = torch.round(rand_mask_prob * m_lens).clamp(min=1)
            sorted_indices = masked_rand_schedule.argsort(dim=1)
            ranks = sorted_indices.argsort(dim=1)
            is_mask = (ranks < num_masked.unsqueeze(-1))

            latents = torch.where(is_mask.unsqueeze(-1), self.mask_latent.repeat(b, l, 1), latents)
            logits = self.forward_with_CFG(latents, cond_vector=cond_vector, padding_mask=padding_mask,
                                                  cfg=cond_scale, mask=is_mask, force_mask=force_mask, hard_pseudo_reorder=hard_pseudo_reorder,
                                                  contact=contact, mar_index=iteration,
                                                  mar_steps=timesteps, cfg_schedule=cfg_schedule,
                                                  guidance_recorder=guidance_recorder,
                                                  cfg_intervention=cfg_intervention,
                                                  transition_callback=transition_callback,
                                                  cfg_jacobian_callback=cfg_jacobian_callback)
            latents = torch.where(is_mask.unsqueeze(-1), logits, latents)

            if iteration_callback is not None:
                newly_committed = previous_mask & ~is_mask & ~padding_mask
                committed_mask = ~is_mask & ~padding_mask
                if iteration == timesteps - 1:
                    newly_committed = newly_committed | (is_mask & ~padding_mask)
                    committed_mask = ~padding_mask
                iteration_callback({
                    'iteration': iteration,
                    'timestep': float(timestep.item()),
                    'latents': latents.detach().clone(),
                    'mask': is_mask.detach().clone(),
                    'newly_committed': newly_committed.detach().clone(),
                    'previously_committed': (~previous_mask & ~padding_mask).detach().clone(),
                    'committed_mask': committed_mask.detach().clone(),
                    'valid_mask': (~padding_mask).detach().clone(),
                    'token_order': sorted_indices.detach().clone() if iteration == 0 else None,
                })

            masked_rand_schedule = masked_rand_schedule.masked_fill(~is_mask, 1e5)

        latents = torch.where(padding_mask.unsqueeze(-1), torch.zeros_like(latents), latents)
        return latents.permute(0,2,1)

    @torch.no_grad()
    @eval_decorator
    def edit(self,
             conds,
             latents,
             m_lens,
             timesteps: int,
             cond_scale: int,
             temperature=1,
             force_mask=False,
             edit_mask=None,
             padding_mask=None,
             hard_pseudo_reorder=False,
             ):

        device = next(self.parameters()).device
        l = latents.shape[-1]

        if self.cond_mode == 'text':
            with torch.no_grad():
                cond_vector = self.encode_text(conds)
        elif self.cond_mode == 'action':
            cond_vector = self.enc_action(conds).to(device)
        elif self.cond_mode == 'uncond':
            cond_vector = torch.zeros(1, self.latent_dim).float().to(device)
        else:
            raise NotImplementedError("Unsupported condition mode!!!")

        if padding_mask == None:
            padding_mask = ~lengths_to_mask(m_lens, l)

        if edit_mask == None:
            mask_free = True
            latents = torch.where(padding_mask.unsqueeze(-1), torch.zeros(latents.shape[0], l, self.ae_dim).to(device),
                                  latents.permute(0, 2, 1))
            edit_mask = torch.ones_like(padding_mask)
            edit_mask = edit_mask & ~padding_mask
            edit_len = edit_mask.sum(dim=-1)
            masked_rand_schedule = torch.where(edit_mask, torch.rand_like(edit_mask, dtype=torch.float), 1e5)
        else:
            mask_free = False
            edit_mask = edit_mask & ~padding_mask
            edit_len = edit_mask.sum(dim=-1)
            latents = torch.where(padding_mask.unsqueeze(-1), torch.zeros(latents.shape[0], l, self.ae_dim).to(device),
                              latents.permute(0, 2, 1))
            latents = torch.where(edit_mask.unsqueeze(-1),
                              self.mask_latent.repeat(latents.shape[0], l, 1), latents)
            masked_rand_schedule = torch.where(edit_mask, torch.rand_like(edit_mask, dtype=torch.float), 1e5)

        for timestep, steps_until_x0 in zip(torch.linspace(0, 1, timesteps, device=device), reversed(range(timesteps))):
            rand_mask_prob = 0.16 if mask_free else cosine_schedule(timestep)
            num_masked = torch.round(rand_mask_prob * edit_len).clamp(min=1)
            sorted_indices = masked_rand_schedule.argsort(
                dim=1)
            ranks = sorted_indices.argsort(dim=1)
            is_mask = (ranks < num_masked.unsqueeze(-1))

            latents = torch.where(is_mask.unsqueeze(-1), self.mask_latent.repeat(latents.shape[0], latents.shape[1], 1), latents)
            logits = self.forward_with_CFG(latents, cond_vector=cond_vector, padding_mask=padding_mask,
                                                  cfg=cond_scale, mask=is_mask, force_mask=force_mask, hard_pseudo_reorder=hard_pseudo_reorder)
            latents = torch.where(is_mask.unsqueeze(-1), logits, latents)

            masked_rand_schedule = masked_rand_schedule.masked_fill(~is_mask, 1e5)

        latents = torch.where(edit_mask.unsqueeze(-1), latents, latents)
        latents = torch.where(padding_mask.unsqueeze(-1), torch.zeros_like(latents), latents)
        return latents.permute(0,2,1)

#################################################################################
#                                     MARDM Zoos                                #
#################################################################################
def mardm_ddpm_xl(**kwargs):
    return MARDM(latent_dim=1024, ff_size=4096, num_layers=1, num_heads=16, dropout=0.2, clip_dim=512,
                 diffmlps_model="DDPM-XL", diffmlps_batch_mul=4, cond_drop_prob=0.1, **kwargs)
def mardm_sit_xl(**kwargs):
    return MARDM(latent_dim=1024, ff_size=4096, num_layers=1, num_heads=16, dropout=0.2, clip_dim=512,
                 diffmlps_model="SiT-XL", diffmlps_batch_mul=4, cond_drop_prob=0.1, **kwargs)

MARDM_models = {
    'MARDM-DDPM-XL': mardm_ddpm_xl, 'MARDM-SiT-XL': mardm_sit_xl,
}

#################################################################################
#                                 Inner Architectures                           #
#################################################################################
def modulate_here(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class InputProcess(nn.Module):
    def __init__(self, input_feats, latent_dim):
        super().__init__()
        self.input_feats = input_feats
        self.latent_dim = latent_dim
        self.poseEmbedding = nn.Linear(self.input_feats, self.latent_dim)

    def forward(self, x):
        x = x.permute((1, 0, 2))
        x = self.poseEmbedding(x)
        return x



class ContactConditioning(nn.Module):
    """Encode two per-foot geometry keys and side/time ordered contact keys."""
    def __init__(self, hidden_dim, state_dim=32, num_states=7, max_motion_tokens=196):
        super().__init__()
        self.num_states = num_states
        self.geometry_side = nn.Embedding(2, 16)
        self.geometry_projection = nn.Linear(6 + 16, hidden_dim)
        self.state_embedding = nn.Embedding(num_states, state_dim)
        self.state_position_side = nn.Embedding(2 * max_motion_tokens, 16)
        self.state_projection = nn.Linear(state_dim + 16, hidden_dim)

    def forward(self, geometry, states, token_count, valid_token_mask):
        b = states.shape[0]
        frames = 4 * token_count
        if states.dtype != torch.long or states.shape != (b, 2, frames):
            raise ValueError('contact states must be int64 [B, 2, 4 * token_count]')
        if geometry.shape != (b, 12):
            raise ValueError('geometry must have shape [B, 12]')

        geometry = geometry.reshape(b, 2, 6)
        sides = torch.arange(2, device=geometry.device)
        geometry_tokens = self.geometry_projection(torch.cat((
            geometry, self.geometry_side(sides)[None].expand(b, -1, -1)
        ), dim=-1))
        embedded = self.state_embedding(states)
        per_foot_tokens = embedded.reshape(b, 2, token_count, 4, -1).mean(3)
        state_tokens = per_foot_tokens.permute(0, 2, 1, 3).reshape(b, 2 * token_count, -1)
        positions = torch.arange(2 * token_count, device=states.device)
        position_side = self.state_position_side(positions)[None].expand(b, -1, -1)
        contact_tokens = self.state_projection(torch.cat((state_tokens, position_side), dim=-1))
        valid_side_tokens = valid_token_mask.repeat_interleave(2, dim=1)
        return geometry_tokens, contact_tokens, ~valid_side_tokens


class ContactCrossAttention(nn.Module):
    """Separate pre-normalized cross-attention residual with a zero output projection."""
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.attention = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=0.0, batch_first=True
        )
        self.output = nn.Linear(hidden_size, hidden_size)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, query, keys, key_padding_mask=None):
        normalized = self.norm(query)
        attended = self.attention(
            normalized, keys, keys, key_padding_mask=key_padding_mask, need_weights=False
        )[0]
        return query + self.output(attended)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1) #[max_len, 1, d_model]

        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.shape[0], :]
        return self.dropout(x)


class Attention(nn.Module):
    def __init__(self, embed_dim=512, n_head=8, drop_out_rate=0.2):
        super().__init__()
        assert embed_dim % 8 == 0
        self.key = nn.Linear(embed_dim, embed_dim)
        self.query = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)

        self.attn_drop = nn.Dropout(drop_out_rate)
        self.resid_drop = nn.Dropout(drop_out_rate)

        self.proj = nn.Linear(embed_dim, embed_dim)
        self.n_head = n_head

    def forward(self, x, mask):
        B, T, C = x.size()

        k = self.key(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = self.query(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = self.value(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        if mask is not None:
            mask = mask[:, None, None, :]
            att = att.masked_fill(mask != 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        y = self.resid_drop(self.proj(y))
        return y


class MARTransBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_size=1024, drop_out=0.2,
                 contact_conditioning=False, contact_attention_heads=8):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads, drop_out_rate=drop_out)
        self.geometry_cross_attn = self.contact_cross_attn = None
        if contact_conditioning:
            self.geometry_cross_attn = ContactCrossAttention(
                hidden_size, contact_attention_heads
            )
            self.contact_cross_attn = ContactCrossAttention(
                hidden_size, contact_attention_heads
            )
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = mlp_size
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c, padding_mask=None, geometry_context=None,
                contact_context=None, contact_padding_mask=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate_here(self.norm1(x), shift_msa, scale_msa), mask=padding_mask)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate_here(self.norm2(x), shift_mlp, scale_mlp))
        if geometry_context is not None and self.geometry_cross_attn is not None:
            x = self.geometry_cross_attn(x, geometry_context)
        if contact_context is not None and self.contact_cross_attn is not None:
            x = self.contact_cross_attn(x, contact_context, contact_padding_mask)
        return x
