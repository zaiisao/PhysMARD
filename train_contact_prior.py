"""Distill the text-conditioned contact prior p(s | text) from the frozen B6 teacher (PDF Sec. 12).

Stage 1 caches, per motion, the teacher's exact first-frame marginals gamma_1 [2, 7] and summed
pairwise marginals sum_t xi_t [2, 7, 7], with support levels marginalized and support-set
hypotheses weighted by q(H | X, g) (one geometry draw per motion). Stage 2 fits TextContactPrior by
the Rao-Blackwellized cross-entropy -(gamma_1 . log pi + sum_t xi_t . log M) / (2T).
"""
import argparse
import os
import random
from os.path import join as pjoin

import clip
import numpy as np
import torch

from models.contact_cvae import TextContactPrior, hmm_marginals_and_xi
from models.foot_contact.inference import DEFAULT_CHECKPOINT, load_model, support_set_posterior
from models.foot_contact.source.model import NUM_STATES
from utils.motion_process import recover_from_ric


@torch.no_grad()
def teacher_statistics(joints, foot_model):
    _, _, hypotheses, potentials, log_q_h, lengths = support_set_posterior(joints, foot_model)
    gamma1 = torch.zeros(2, NUM_STATES, dtype=torch.float64, device=joints.device)
    xi_sum = torch.zeros(2, NUM_STATES, NUM_STATES, dtype=torch.float64, device=joints.device)
    for subset, (init, frame, edge), weight in zip(hypotheses, potentials, log_q_h.exp()):
        if weight < 1e-6:
            continue
        levels = len(subset)
        gamma, xi = hmm_marginals_and_xi(init, frame, edge, lengths)
        gamma1 += weight * gamma[:, 0].view(2, NUM_STATES, levels).sum(-1)
        xi_sum += weight * xi.sum(1).view(2, NUM_STATES, levels, NUM_STATES, levels).sum((2, 4))
    return gamma1.float().cpu(), xi_sum.float().cpu()


def build_cache(args, split, device):
    path = pjoin(args.out_dir, f'teacher_stats_{split}.pt')
    if os.path.exists(path):
        return torch.load(path)
    foot_model = load_model(device, args.foot_contact_checkpoint).eval()
    root = pjoin(args.dataset_dir, 'HumanML3D')
    names = [line.strip() for line in open(pjoin(root, f'{split}.txt'))]
    cache = {}
    for index, name in enumerate(names):
        file = pjoin(root, 'new_joint_vecs', f'{name}.npy')
        if not os.path.exists(file):
            continue
        vec = np.load(file)[:, :67]
        frames = min(len(vec), args.max_frames) // 4 * 4
        if frames < 40:
            continue
        joints = recover_from_ric(torch.tensor(vec[:frames], dtype=torch.float32, device=device), 22)
        captions = [line.split('#')[0].strip() for line in open(pjoin(root, 'texts', f'{name}.txt'))]
        gamma1, xi_sum = teacher_statistics(joints, foot_model)
        cache[name] = dict(gamma1=gamma1, xi_sum=xi_sum, frames=frames, captions=captions)
        if index % 500 == 0:
            print(f'{split}: {index}/{len(names)}', flush=True)
    torch.save(cache, path)
    return cache


def distillation_loss(prior, text, gamma1, xi_sum, frames):
    log_init, log_edge = prior.log_probs(text)
    cross = (gamma1 * log_init).sum((1, 2)) + (xi_sum * log_edge).sum((1, 2, 3))
    return -(cross / (2 * frames)).mean()


def batches(cache, batch_size, shuffle):
    names = list(cache)
    if shuffle:
        random.shuffle(names)
    for start in range(0, len(names), batch_size):
        chunk = [cache[n] for n in names[start:start + batch_size]]
        yield ([random.choice(c['captions']) for c in chunk],
               torch.stack([c['gamma1'] for c in chunk]),
               torch.stack([c['xi_sum'] for c in chunk]),
               torch.tensor([c['frames'] for c in chunk], dtype=torch.float32))


def main(args):
    random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    train, val = build_cache(args, 'train', device), build_cache(args, 'val', device)
    if args.cache_only:
        return
    clip_model, _ = clip.load('ViT-B/32', device=device, jit=False)
    clip_model.eval().requires_grad_(False)
    encode = lambda texts: clip_model.encode_text(clip.tokenize(texts, truncate=True).to(device)).float()

    prior = TextContactPrior().to(device)
    optimizer = torch.optim.AdamW(prior.parameters(), lr=args.lr, weight_decay=1e-4)
    best = float('inf')
    for epoch in range(args.epochs):
        prior.train()
        for captions, gamma1, xi_sum, frames in batches(train, args.batch_size, True):
            with torch.no_grad():
                text = encode(captions)
            loss = distillation_loss(prior, text, gamma1.to(device), xi_sum.to(device), frames.to(device))
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        prior.eval()
        with torch.no_grad():
            val_losses = [distillation_loss(prior, encode(c), g.to(device), x.to(device), f.to(device)).item()
                          for c, g, x, f in batches(val, args.batch_size, False)]
        val_loss = float(np.mean(val_losses))
        print(f'epoch {epoch}: train {loss.item():.4f} val cross-entropy/frame/foot {val_loss:.4f}', flush=True)
        if val_loss < best:
            best = val_loss
            torch.save({'prior': prior.state_dict(), 'epoch': epoch, 'val_ce': val_loss},
                       pjoin(args.out_dir, 'contact_prior_best.pt'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_dir', default='./datasets')
    parser.add_argument('--foot_contact_checkpoint', default=str(DEFAULT_CHECKPOINT))
    parser.add_argument('--out_dir', default='./checkpoints/t2m/contact_prior')
    parser.add_argument('--max_frames', type=int, default=196)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--cache_only', action='store_true')
    main(parser.parse_args())
