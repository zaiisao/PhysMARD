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

#################################################################################
#                                      MARDM                                    #
#################################################################################
class MARDM(nn.Module):
    def __init__(self, ae_dim, cond_mode, latent_dim=256, ff_size=1024, num_layers=8,
                 num_heads=4, dropout=0.2, clip_dim=512,
                 diffmlps_batch_mul=4, diffmlps_model='DDPM-XL', cond_drop_prob=0.1,
                 clip_version='ViT-B/32', use_kl=False, contact_conditioning=False,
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
            MARTransBlock(self.latent_dim, num_heads, mlp_size=ff_size, drop_out=self.dropout) for _ in range(num_layers)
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
        if self.contact_conditioning:
            self.contact_adapter = ContactConditioning(self.latent_dim)
            self.ar_index_embedding = nn.Embedding(512, self.latent_dim)

        self.apply(self.__init_weights)
        for block in self.MARTransformer:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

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
            diffmlps_kwargs['use_kl'] = use_kl
        elif use_kl:
            raise ValueError('use_kl is supported only for DDPM.')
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

    def forward(self, latents, cond, padding_mask, force_mask=False, mask=None, causal=False):
        cond = self.mask_cond(cond, force_mask=force_mask)
        x = self.input_process(latents)
        cond = self.cond_emb(cond)
        x = self.position_enc(x)
        x = x.permute(1, 0, 2)
        if mask is not None: # hard pseudo reorder, in practice, after pe, for transformer encoder architecture should be near same without hard because of bidirectional attention.
            sort_indices = torch.argsort(mask.to(torch.float), dim=1)
            x = torch.gather(x, dim=1, index=sort_indices.unsqueeze(-1).expand(-1, -1, x.size(-1)))
            inverse_indices = torch.argsort(sort_indices, dim=1)
            padding_mask = torch.gather(padding_mask, dim=1, index=sort_indices)

        for block in self.MARTransformer:
            x = block(x, cond, padding_mask, causal=causal)
        if mask is not None:
            x = torch.gather(x, dim=1, index=inverse_indices.unsqueeze(-1).expand(-1, -1, x.size(-1)))
        return x

    def _sample_ar_order(self, lengths, token_count, device, generator=None):
        scores = torch.rand((len(lengths), token_count), device=device, generator=generator)
        padding = torch.arange(token_count, device=device)[None] >= lengths[:, None]
        scores = scores.masked_fill(padding, 2.0)
        return scores.argsort(-1)

    @staticmethod
    def _validate_ar_order(order, lengths, token_count):
        if order.shape != (len(lengths), token_count):
            raise ValueError('order must have shape [batch, token_count]')
        expected = torch.arange(token_count, device=order.device)[None].expand_as(order)
        if not torch.equal(order.sort(-1).values, expected):
            raise ValueError('Each autoregressive order must be a permutation')
        valid = expected < lengths[:, None]
        if torch.any((order >= lengths[:, None]) != ~valid):
            raise ValueError('Order must place valid token IDs before padding IDs')

    def _ar_context(self, ordered_targets, cond_vector, ordered_padding,
                    geometry, contact_states, order):
        batch, length, _ = ordered_targets.shape
        shifted = torch.cat((self.mask_latent.expand(batch, 1, -1), ordered_targets[:, :-1]), dim=1)
        x = self.position_enc(self.input_process(shifted))
        valid_count = (~ordered_padding).sum(-1)
        valid_token_mask = torch.arange(length, device=ordered_padding.device)[None, :] < valid_count[:, None]
        global_contact, token_contact = self.contact_adapter(
            geometry, contact_states, length, valid_token_mask=valid_token_mask,
        )
        token_contact = token_contact.gather(1, order[:, :, None].expand(-1, -1, self.latent_dim))
        x = x + token_contact.transpose(0, 1)
        x = x + self.ar_index_embedding(order).transpose(0, 1)
        condition = self.cond_emb(cond_vector) + global_contact
        x = x.permute(1, 0, 2)
        for block in self.MARTransformer:
            x = block(x, condition, ordered_padding, causal=True)
        return x

    def forward_autoregressive_nll(self, latents, captions, m_lens, *,
                                   geometry, contact_states, order=None,
                                   order_generator=None, copies=1):
        """Per-example continuous DDPM negative-ELBO bound for random token order."""
        if not self.contact_conditioning:
            raise ValueError('Autoregressive contact likelihood requires contact_conditioning=True')
        if not hasattr(self.DiffMLPs, 'forward_terms') or not self.DiffMLPs.train_diffusion.loss_type.is_vb():
            raise ValueError('Autoregressive likelihood requires the DDPM variational bound')
        batch, _, length = latents.shape
        device = latents.device
        m_lens = torch.as_tensor(m_lens, device=device, dtype=torch.long)
        if order is None:
            order = self._sample_ar_order(m_lens, length, device, order_generator)
        self._validate_ar_order(order, m_lens, length)
        target = latents.permute(0, 2, 1)
        ordered_target = target.gather(1, order[:, :, None].expand(-1, -1, self.ae_dim))
        padding = ~lengths_to_mask(m_lens, length)
        ordered_padding = padding.gather(1, order)
        valid = ~ordered_padding
        if self.cond_mode == 'text':
            with torch.no_grad():
                cond_vector = self.encode_text(captions)
        elif self.cond_mode == 'action':
            cond_vector = self.encode_action(captions).to(device).float()
        else:
            raise ValueError('Autoregressive likelihood supports text or action conditioning')
        dropout_modules = [(m, m.training) for m in self.modules() if isinstance(m, nn.Dropout)]
        try:
            for module, _ in dropout_modules:
                module.train(False)
            context = self._ar_context(ordered_target, cond_vector, ordered_padding,
                                       geometry, contact_states, order)
        finally:
            for module, was_training in dropout_modules:
                module.train(was_training)
        token_batch = torch.arange(batch, device=device)[:, None].expand(batch, length)[valid]
        target_valid, context_valid = ordered_target[valid], context[valid]
        if not len(target_valid):
            raise ValueError('Autoregressive batch contains no valid tokens')
        repeated_target = target_valid.repeat(copies, 1)
        repeated_context = context_valid.repeat(copies, 1)
        per_bpd, _, _ = self.DiffMLPs.forward_terms(repeated_target, repeated_context)
        token_bpd = per_bpd.reshape(copies, -1).mean(0)
        dim_nats = self.ae_dim * math.log(2.0)
        token_nll = token_bpd * dim_nats
        token_nll = token_nll + self.DiffMLPs.train_diffusion._prior_bpd(target_valid).to(token_nll.dtype) * dim_nats
        per_example = token_nll.new_zeros(batch).index_add(0, token_batch, token_nll)
        return {'nll_bound': per_example.mean(), 'per_example_nll_bound': per_example,
                'diffusion_nll_bound': (token_bpd * dim_nats).sum() / batch,
                'terminal_prior_nll': (token_nll - token_bpd * dim_nats).sum() / batch,
                'order': order, 'token_count': int(len(target_valid))}

    @torch.no_grad()
    @eval_decorator
    def generate_autoregressive(self, captions, m_lens, *, geometry,
                                contact_states, order=None, order_generator=None,
                                temperature=1.0):
        if not self.contact_conditioning:
            raise ValueError('Autoregressive generation requires contact_conditioning=True')
        device = next(self.parameters()).device
        m_lens = torch.as_tensor(m_lens, device=device, dtype=torch.long)
        batch, length = len(m_lens), int(m_lens.max().item())
        if order is None:
            order = self._sample_ar_order(m_lens, length, device, order_generator)
        self._validate_ar_order(order, m_lens, length)
        padding = ~lengths_to_mask(m_lens, length)
        ordered_padding = padding.gather(1, order)
        if self.cond_mode == 'text':
            cond = self.encode_text(captions)
        elif self.cond_mode == 'action':
            cond = self.encode_action(captions).to(device).float()
        else:
            raise ValueError('Autoregressive generation supports text or action conditioning')
        ordered = torch.zeros(batch, length, self.ae_dim, device=device)
        for pos in range(length):
            context = self._ar_context(ordered, cond, ordered_padding, geometry, contact_states, order)
            active = (m_lens > pos).nonzero(as_tuple=True)[0]
            if len(active):
                ordered[active, pos] = self.DiffMLPs.sample_autoregressive(
                    context[active, pos], temperature=temperature, cfg=1.0)
        latents = torch.zeros_like(ordered)
        latents.scatter_(1, order[:, :, None].expand(-1, -1, self.ae_dim), ordered)
        latents = torch.where(padding[:, :, None], torch.zeros_like(latents), latents)
        return latents.permute(0, 2, 1)

    def forward_loss(self, latents, y, m_lens, *, shared_timesteps=False,
                     return_details=False):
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

        z = self.forward(input, cond_vector, ~non_pad_mask, force_mask)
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

    def forward_with_CFG(self, latents, cond_vector, padding_mask, cfg=3, mask=None, force_mask=False, hard_pseudo_reorder=False):
        if hard_pseudo_reorder:
            reorder_mask = mask.clone()
        else:
            reorder_mask = None
        if force_mask:
            return self.forward(
                latents, cond_vector, padding_mask, force_mask=True, mask=reorder_mask,
            )

        # MARDM.forward returns batch-first hidden states for token selection.
        logits = self.forward(latents, cond_vector, padding_mask, mask=reorder_mask)
        output_batch, length, dim = logits.shape
        if cfg != 1:
            aux_logits = self.forward(
                latents, cond_vector, padding_mask, force_mask=True, mask=reorder_mask,
            )
            mixed_logits = torch.cat([logits, aux_logits], dim=0)
        else:
            mixed_logits = logits

        if mask is not None:
            mask2 = torch.cat([mask, mask], dim=0) if cfg != 1 else mask
            selected_logits = mixed_logits[mask2]
        else:
            selected_logits = mixed_logits.reshape(-1, dim)

        output = self.DiffMLPs.sample(selected_logits, 1, cfg)
        if cfg != 1:
            output, _ = output.chunk(2, dim=0)
        if mask is not None:
            result = latents.clone()
            result[mask] = output
            return result
        return output

    @torch.no_grad()
    @eval_decorator
    def generate(self,
                 conds,
                 m_lens,
                 timesteps: int,
                 cond_scale: int,
                 temperature=1,
                 force_mask=False,
                 hard_pseudo_reorder=False
                 ):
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

        latents = torch.where(padding_mask.unsqueeze(-1), torch.zeros(b, l, self.ae_dim).to(device),
                          self.mask_latent.repeat(b, l, 1))
        masked_rand_schedule = torch.where(padding_mask, 1e5, torch.rand_like(padding_mask, dtype=torch.float))

        for timestep, steps_until_x0 in zip(torch.linspace(0, 1, timesteps, device=device), reversed(range(timesteps))):
            rand_mask_prob = cosine_schedule(timestep)
            num_masked = torch.round(rand_mask_prob * m_lens).clamp(min=1)
            sorted_indices = masked_rand_schedule.argsort(dim=1)
            ranks = sorted_indices.argsort(dim=1)
            is_mask = (ranks < num_masked.unsqueeze(-1))

            latents = torch.where(is_mask.unsqueeze(-1), self.mask_latent.repeat(b, l, 1), latents)
            logits = self.forward_with_CFG(latents, cond_vector=cond_vector, padding_mask=padding_mask,
                                                  cfg=cond_scale, mask=is_mask, force_mask=force_mask, hard_pseudo_reorder=hard_pseudo_reorder)
            latents = torch.where(is_mask.unsqueeze(-1), logits, latents)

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
class ContactConditioning(nn.Module):
    """Fuse plantar geometry and frame-aligned discrete foot states."""
    def __init__(self, hidden_dim, state_dim=32):
        super().__init__()
        self.geometry = nn.Sequential(nn.Linear(12, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.state_embedding = nn.Embedding(14, state_dim)
        self.state_projection = nn.Linear(state_dim, hidden_dim)

    def forward(self, geometry, states, token_count, valid_token_mask=None):
        if states.dtype != torch.long or states.ndim != 3 or states.shape[1] != 2:
            raise ValueError('contact states must be int64 [batch,2,frames]')
        if geometry.shape != (states.shape[0], 12):
            raise ValueError('geometry must have shape [batch,12]')
        sides = torch.arange(2, device=states.device)[None, :, None]
        temporal = self.state_embedding(states + sides * 7).sum(1).transpose(1, 2)
        indices = torch.floor((torch.arange(token_count, device=states.device) + .5)
                              * states.shape[-1] / token_count).long().clamp_max(states.shape[-1] - 1)
        temporal = temporal.index_select(-1, indices).transpose(1, 2)
        token_features = self.state_projection(temporal)

        if valid_token_mask is None:
            pooled = token_features.mean(1)
        else:
            if valid_token_mask.shape != (states.shape[0], token_count):
                raise ValueError('valid_token_mask must have shape [batch,token_count]')
            valid_token_mask = valid_token_mask.to(device=states.device, dtype=torch.bool)
            if bool(valid_token_mask.all()):
                # Preserve the exact historical arithmetic for non-padded inputs.
                pooled = token_features.mean(1)
            else:
                weights = valid_token_mask.unsqueeze(-1).to(token_features.dtype)
                token_features = token_features * weights
                valid_count = weights.sum(1)
                pooled = token_features.sum(1) / valid_count.clamp_min(1.0)
                pooled = torch.where(valid_count > 0, pooled, torch.zeros_like(pooled))
        return self.geometry(geometry) + pooled, token_features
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

    def forward(self, x, mask, causal=False):
        B, T, C = x.size()

        k = self.key(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = self.query(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = self.value(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        if mask is not None:
            mask = mask[:, None, None, :]
            att = att.masked_fill(mask != 0, float('-inf'))
        if causal:
            future = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            att = att.masked_fill(future[None, None], float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        y = self.resid_drop(self.proj(y))
        return y


class MARTransBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_size=1024, drop_out=0.2):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads, drop_out_rate=drop_out)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = mlp_size
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c, padding_mask=None, causal=False):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate_here(self.norm1(x), shift_msa, scale_msa), mask=padding_mask, causal=causal)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate_here(self.norm2(x), shift_mlp, scale_mlp))
        return x
