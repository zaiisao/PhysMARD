import os
import json
from os.path import join as pjoin
import torch
import numpy as np
import random
from torch.utils.data import DataLoader, Subset
try:
    from torch.utils.tensorboard import SummaryWriter
except ModuleNotFoundError:
    class SummaryWriter:
        """JSONL scalar logger for the project's environment without TensorBoard."""
        def __init__(self, log_dir):
            os.makedirs(log_dir, exist_ok=True)
            self._handle = open(pjoin(log_dir, 'scalars.jsonl'), 'a', buffering=1)

        def add_scalar(self, tag, scalar_value, global_step=None):
            value = scalar_value.item() if torch.is_tensor(scalar_value) else float(scalar_value)
            self._handle.write(json.dumps({'tag': tag, 'value': value,
                                           'step': global_step}) + '\n')

        def flush(self):
            self._handle.flush()

        def close(self):
            self._handle.close()
import torch.optim as optim
from models.AE import AE_models
from models.MARDM import MARDM, MARDM_models
from models.PhysMARD import physmard_manuscript
from utils.evaluators import Evaluators
from utils.datasets import Text2MotionDataset, collate_fn
import time
import copy
from collections import OrderedDict, defaultdict
from utils.train_utils import update_lr_warm_up, def_value, save, print_current_loss, update_ema
from utils.eval_utils import evaluation_mardm
from utils.physics_calibration import calibrate_foot_height_error_seeded
from utils.physics_metrics import make_generation_panel, evaluate_generation_penetration
from utils.contact_teacher import (ContactTeacher, MicrobatchLoader, TeacherLabeledDataset,
                                   TextOnlyContactSampler, GeometryConditionedContactSampler)
from models.contact_cvae import GeometryContactPrior, TextContactPrior
from models.foot_contact.inference import DEFAULT_CHECKPOINT
from models.foot_contact.p3_conditioner import P3PosteriorConditioner, sha256_file
import argparse

def gradient_balance(model, data_loss, physics_nll):
    """Data and physics gradient norms, their cosine and ratio, and per-module norms (Added by JA)."""
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    data = torch.autograd.grad(data_loss, params, retain_graph=True, allow_unused=True)
    physics = torch.autograd.grad(physics_nll, params, retain_graph=True, allow_unused=True)
    flat = lambda grads: torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                                    for g, p in zip(grads, params)])
    data_flat, physics_flat = flat(data), flat(physics)
    metrics = dict(data_grad=data_flat.norm(), physics_grad=physics_flat.norm(),
                   balance_cosine=torch.nn.functional.cosine_similarity(data_flat, physics_flat, dim=0))
    metrics['balance_ratio'] = metrics['physics_grad'] / metrics['data_grad']
    for module in ('DiffMLPs', 'contact_adapter', 'transformer'):
        owned = [i for i, (n, _) in enumerate(named)
                 if n.startswith(module) or (module == 'transformer'
                                             and not n.startswith(('DiffMLPs', 'contact_adapter')))]
        for kind, grads in (('data', data), ('physics', physics)):
            metrics[f'{kind}_grad_{module}'] = torch.sqrt(sum(
                (grads[i].square().sum() for i in owned if grads[i] is not None), torch.zeros((), device=data_flat.device)))
    return {key: value.detach() for key, value in metrics.items()}


def main(args):
    #################################################################################
    #                                      Seed                                     #
    #################################################################################
    torch.backends.cudnn.benchmark = False
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    # setting this to true significantly increase training and sampling speed
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    #################################################################################
    #                                    Train Data                                 #
    #################################################################################
    if args.dataset_name == "t2m":
        data_root = f'{args.dataset_dir}/HumanML3D/'
        dim_pose = 67
    else:
        data_root = f'{args.dataset_dir}/KIT-ML/'
        dim_pose = 64
    motion_dir = pjoin(data_root, 'new_joint_vecs')
    text_dir = pjoin(data_root, 'texts')
    mean = np.load(pjoin(data_root, 'Mean.npy'))
    std = np.load(pjoin(data_root, 'Std.npy'))
    train_split_file = pjoin(data_root, 'train.txt')
    val_split_file = pjoin(data_root, 'val.txt')

    train_dataset = Text2MotionDataset(mean, std, train_split_file, args.dataset_name, motion_dir, text_dir,
                                          args.unit_length, args.max_motion_length, 20, evaluation=False)
    val_dataset = Text2MotionDataset(mean, std, val_split_file, args.dataset_name, motion_dir, text_dir,
                                          args.unit_length, args.max_motion_length, 20, evaluation=False)

    if args.physmard and args.dataset_name != 't2m':
        raise ValueError('The verified P3 adaptation is calibrated for HumanML3D only.')

    # The P3 adaptation is sampled on GPU from the current recorded 67D RIC batch.
    labeled = args.physmard and args.teacher_workers
    train_items = TeacherLabeledDataset(
        train_dataset, args.foot_contact_checkpoint, mean, std, args.teacher_support_mode
    ) if labeled \
        else train_dataset
    # A few teacher sequences take seconds each. Labeled items come from small micro-batches with a deep queue,
    # so a slow sequence stalls only its own micro-batch (see MicrobatchLoader).
    if labeled:
        train_loader = MicrobatchLoader(train_items, args.batch_size, args.teacher_microbatch, args.num_workers,
                                        args.teacher_prefetch)
    else:
        train_loader = DataLoader(train_items, batch_size=args.batch_size, drop_last=True,
                                  num_workers=args.num_workers, shuffle=True)
    val_items = TeacherLabeledDataset(
        val_dataset, args.foot_contact_checkpoint, mean, std, args.teacher_support_mode
    ) if labeled \
        else val_dataset
    if labeled:
        val_loader = MicrobatchLoader(val_items, args.batch_size, args.teacher_microbatch, args.num_workers,
                                      args.teacher_prefetch)
    else:
        val_loader = DataLoader(val_items, batch_size=args.batch_size, drop_last=True,
                                num_workers=args.num_workers, shuffle=True)

    #################################################################################
    #                                    Eval Data                                  #
    #################################################################################
    if args.need_evaluation:
        eval_mean = np.load(f'utils/eval_mean_std/{args.dataset_name}/eval_mean.npy')
        eval_std = np.load(f'utils/eval_mean_std/{args.dataset_name}/eval_std.npy')
        split_file = pjoin(data_root, 'val.txt')
        eval_dataset = Text2MotionDataset(eval_mean, eval_std, split_file, args.dataset_name, motion_dir, text_dir,
                                          4, 196, 20, evaluation=True)
        eval_loader = DataLoader(eval_dataset, batch_size=32, num_workers=args.num_workers, drop_last=True,
                                 collate_fn=collate_fn, shuffle=True)
    #################################################################################
    #                                      Models                                   #
    #################################################################################
    model_dir = pjoin(args.checkpoints_dir, args.dataset_name, args.name, 'model')
    os.makedirs(model_dir, exist_ok=True)
    if args.physmard and not args.is_continue and any(
        name.endswith('.tar') for name in os.listdir(model_dir)
    ):
        raise FileExistsError(f'Refusing to overwrite an existing P3 Scheme 2 run: {model_dir}')

    ae = AE_models[args.ae_model](input_width=dim_pose)
    pretrained_root = args.pretrained_checkpoints_dir or args.checkpoints_dir
    ckpt = torch.load(pjoin(pretrained_root, args.dataset_name, args.ae_name, 'model',
                            'latest.tar' if args.dataset_name == 't2m' else 'net_best_fid.tar'), map_location='cpu')
    model_key = 'ae'
    ae.load_state_dict(ckpt[model_key])
    # Added by JA: keep the pretrained autoencoder fixed.
    ae.requires_grad_(False)
    ae.eval()

    # Select physics-aware training only when requested.
    model = physmard_manuscript if args.physmard else MARDM_models[args.model]
    physics_kwargs = dict(physics_ddim_steps=args.physics_ddim_steps, use_penetration=args.use_penetration,
                          c_pidm=args.c_pidm, physics_weighting=args.physics_weighting,
                          physics_mask=args.physics_mask, contact_conditioning=True) if args.physmard else {}
    mardm = model(
        ae_dim=ae.output_emb_width, cond_mode='text', use_kl=args.use_kl, prediction=args.prediction,
        **physics_kwargs,
    )

    if args.physmard:
        print(f'Physics clean estimate: DDIM, reduced steps: {args.physics_ddim_steps}')

        if not args.is_continue:
            init_checkpoint = torch.load(args.init_mardm_checkpoint, map_location='cpu', weights_only=False)
            init_state = init_checkpoint.get('ema_mardm', init_checkpoint.get('mardm'))
            if init_state is None:
                raise RuntimeError('Initialization checkpoint has neither ema_mardm nor mardm weights')
            missing, unexpected = mardm.load_state_dict(init_state, strict=False)
            new_keys = sorted(k for k in missing if not k.startswith('clip_model.'))

            new_prefixes = ('contact_adapter.', '.geometry_cross_attn.', '.contact_cross_attn.')
            if unexpected or any(not k.startswith('contact_adapter.') and
                                 not any(prefix in k for prefix in new_prefixes[1:])
                                 for k in new_keys):
                raise RuntimeError(f'Checkpoint mismatch: unexpected={unexpected}, missing={new_keys}')

            print(f'Initialized from {args.init_mardm_checkpoint}; new parameters: {new_keys}')

            # An epsilon checkpoint's output head predicts noise, not clean latents.
            # Checkpoints saved before the prediction option existed are epsilon checkpoints.
            init_prediction = init_checkpoint.get('prediction', 'xstart' if 'ema_mardm' in init_checkpoint else 'epsilon')
            if args.prediction == 'xstart' and init_prediction == 'epsilon':
                mardm.DiffMLPs.reset_prediction_head()
                print('Reset the DiffMLP output head for xstart prediction.')
            elif init_prediction != args.prediction:
                raise RuntimeError(f'Cannot initialize {args.prediction} from a {init_prediction} checkpoint')
            del init_checkpoint

    ema_mardm = copy.deepcopy(mardm)
    ema_mardm.eval()
    for param in ema_mardm.parameters():
        param.requires_grad_(False)

    all_params = 0
    pc_transformer = sum(param.numel() for param in
                         [p for name, p in mardm.named_parameters() if not name.startswith('clip_model.')])
    all_params += pc_transformer
    print('Total parameters of all models: {:.2f}M'.format(all_params / 1000_000))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.need_evaluation:
        eval_wrapper = Evaluators(args.dataset_name, device=device)
    #################################################################################
    #                                    Training Loop                              #
    #################################################################################
    logger = SummaryWriter(model_dir)
    ae.eval()
    ae.to(device)
    mardm.to(device)
    ema_mardm.to(device)

    motion_mean = torch.as_tensor(mean, dtype=torch.float32, device=device)
    motion_std = torch.as_tensor(std, dtype=torch.float32, device=device)

    foot_height_bias = None
    foot_height_sigma = None

    # Frozen P3 posterior supplies one matched geometry sample and exact FFBS path per motion batch.
    p3_conditioner = P3PosteriorConditioner(
        args.posterior_checkpoint, args.posterior_config, device,
    ) if args.physmard else None
    teacher = None
    if args.physmard and args.teacher_workers:
        raise ValueError('P3-adaptation training samples posterior conditions on GPU; --teacher_workers is not valid')
    if args.physmard and args.contact_prior_mode != 'geometry':
        raise ValueError('P3 Scheme 2 generation requires the geometry-conditioned deployment prior')
    if p3_conditioner is not None:
        file_sha = sha256_file
        initializer_sha = file_sha(args.init_mardm_checkpoint)
        decoder_path = pjoin(pretrained_root, args.dataset_name, args.ae_name, 'model', 'latest.tar')
        run_manifest = {
            'status': 'running', 'method': 'bounded teacher-conditioned Scheme 2 pilot',
            'b6_teacher_loaded': False, 'deployment_prior_used': False,
            'condition_source': 'frozen SHA-bound P3 posterior; reparameterized geometry plus exact FFBS path',
            'arm': args.name, 'posterior_identity': p3_conditioner.config['posterior_identity'],
            'posterior_checkpoint': args.posterior_checkpoint,
            'posterior_checkpoint_sha256': p3_conditioner.checkpoint_sha256,
            'calibration_identity': p3_conditioner.calibration_identity,
            'physical_calibration': p3_conditioner.calibration,
            'initializer': args.init_mardm_checkpoint, 'initializer_sha256': initializer_sha,
            'decoder_checkpoint': decoder_path, 'decoder_checkpoint_sha256': file_sha(decoder_path),
            'train_split': os.path.join(data_root, 'train.txt'),
            'train_split_sha256': file_sha(train_split_file),
            'validation_split': os.path.join(data_root, 'val.txt'),
            'validation_split_sha256': file_sha(val_split_file),
            'test_partition_accessed': False, 'seed': args.seed,
            'training_settings': vars(args), 'matched_arm_stream_policy':
                'S2-A and S2-B use the same seed, dataset/order protocol, initial weights, optimizer, and always execute the full auxiliary draw path; only c_PIDM differs.',
        }
        manifest_path = pjoin(model_dir, 'scheme2_manifest.json')
        if os.path.exists(manifest_path):
            raise FileExistsError(f'Refusing to replace an existing run manifest: {manifest_path}')
        with open(manifest_path, 'w') as handle:
            json.dump(run_manifest, handle, indent=2)
    optimizer = optim.AdamW(mardm.parameters(), betas=(0.9, 0.99), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.milestones, gamma=args.lr_decay)

    epoch = 0
    it = 0
    if args.is_continue:
        # Modified by JA: preserve the directory used for subsequent checkpoint saves.
        checkpoint_path = pjoin(model_dir, 'latest.tar')
        checkpoint = torch.load(checkpoint_path, map_location=device)
        missing_keys, unexpected_keys = mardm.load_state_dict(checkpoint['mardm'], strict=False)
        missing_keys2, unexpected_keys2 = ema_mardm.load_state_dict(checkpoint['ema_mardm'], strict=False)
        assert len(unexpected_keys) == 0
        assert len(unexpected_keys2) == 0
        assert all([k.startswith('clip_model.') for k in missing_keys])
        assert all([k.startswith('clip_model.') for k in missing_keys2])
        optimizer.load_state_dict(checkpoint['opt_mardm'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        # Modified by JA: saved ep is the completed epoch's zero-based index.
        epoch, it = checkpoint['ep'] + 1, checkpoint['total_it']
        del checkpoint  # Added by JA: release loaded checkpoint tensors after restoring state.
        print("Load model epoch:%d iterations:%d" % (epoch, it))

    penetration_panel = None
    if args.dataset_name == "t2m":
        panel_path = pjoin(model_dir, 'penetration_panel.json')
        if args.is_continue and os.path.exists(panel_path):
            with open(panel_path) as handle:
                penetration_panel = json.load(handle)
        else:
            penetration_panel = make_generation_panel(val_dataset, args.seed)
            with open(panel_path, 'w') as handle:
                json.dump(penetration_panel, handle, indent=2)

    def log_generated_penetration(current_epoch):
        if penetration_panel is None:
            return
        
        if args.physmard and getattr(ema_mardm, 'contact_sampler', None) is None:
            print(f'Skipping generated-penetration panel: no contact prior at {args.contact_prior_checkpoint}.')
            return

        metrics = evaluate_generation_penetration(
            ema_mardm, ae, penetration_panel, motion_mean, motion_std, args.seed,
        )

        for tag, value in metrics.items():
            logger.add_scalar('Generated/' + tag, value, current_epoch)

        print('Generated feet (Y < -0.001 rate): ' + ', '.join(
            f'{key}={value:.6g}' for key, value in metrics.items()
        ))

        with open(pjoin(model_dir, 'penetration_metrics.jsonl'), 'a') as handle:
            json.dump(dict(epoch=current_epoch, seed=args.seed, samples=len(penetration_panel),
                           mar_steps=18, cfg=4.5, temperature=1.0, **metrics), handle)
            handle.write('\n')

        logger.flush()

    # Record the starting checkpoint so subsequent changes have a reference.
    log_generated_penetration(epoch)

    start_time = time.time()
    total_iters = args.max_iters or args.epoch * len(train_loader)
    print(f'Total Epochs: {args.epoch}, Total Iters: {total_iters}')
    print('Iters Per Epoch, Training: %04d, Validation: %03d' % (len(train_loader), len(val_loader)))

    logs = defaultdict(def_value, OrderedDict())
    logged_batches = 0
    nonfinite_steps = 0
    checkpoint_metadata = dict(prediction=args.prediction,
                               physics_weighting=args.physics_weighting if args.physmard else None,
                               physics_mask=args.physics_mask if args.physmard else None,
                               teacher_support_mode=None,
                               posterior_identity=(p3_conditioner.config['posterior_identity'] if p3_conditioner else None),
                               posterior_checkpoint_sha256=(p3_conditioner.checkpoint_sha256 if p3_conditioner else None),
                               calibration_identity=(p3_conditioner.calibration_identity if p3_conditioner else None),
                               contact_prior_mode=args.contact_prior_mode if args.physmard else None,
                               c_pidm=args.c_pidm if args.physmard else None)

    best_fid, best_div, best_top1, best_top2, best_top3, best_matching, clip_score = 1000, 0, 0, 0, 0, 100, -1
    worst_loss = 100

    while epoch < args.epoch:
        ae.eval()
        mardm.train()

        for i, batch_data in enumerate(train_loader):
            it += 1
            if it < args.warm_up_iter:
                update_lr_warm_up(it, args.warm_up_iter, optimizer, args.lr)

            conds, motion, m_lens = batch_data[:3]
            motion = motion.detach().float().to(device)
            m_lens = m_lens.detach().long().to(device)
            frame_lengths = m_lens.clone()

            # Modified by JA: fixed latent targets need no encoder gradient graph.
            with torch.no_grad():
                latent = ae.encode(motion)
            m_lens = m_lens // 4

            conds = conds.to(device).float() if torch.is_tensor(conds) else conds
            
            contact = {}
            if labeled:
                geometry, states, heights = (value.to(device) for value in batch_data[3:])
                contact = dict(geometry=geometry, contact_states=states)
            elif p3_conditioner is not None:
                text_embedding = mardm.encode_text(conds)
                geometry, states = p3_conditioner.sample(
                    motion, frame_lengths, text_embedding, motion_mean, motion_std,
                )
                contact = dict(geometry=geometry, contact_states=states)

            if args.physmard:
                loss, training_metrics, data_loss, physics_nll = mardm.forward_loss(
                    latent, conds, m_lens,
                    decoder=ae.decode,
                    reference_motion=motion,
                    mean=motion_mean,
                    std=motion_std,
                    foot_height_bias=foot_height_bias,
                    foot_height_sigma=foot_height_sigma,
                    contact_calibration=p3_conditioner.calibration,
                    return_terms=True,
                    **contact,
                )
            else:
                loss = mardm.forward_loss(latent, conds, m_lens)
                training_metrics = {"data_loss": loss.detach()}

            optimizer.zero_grad()
            # Added by JA: physics/data gradient balance on this batch, before the combined backward.
            if args.physmard and args.balance_every and it % args.balance_every == 0 and mardm.c_pidm > 0:
                balance = {k: v.item() for k, v in gradient_balance(mardm, data_loss, physics_nll).items()}
                for tag, value in balance.items():
                    logger.add_scalar('Balance/' + tag, value, it)
                with open(pjoin(model_dir, 'balance.jsonl'), 'a') as handle:
                    handle.write(json.dumps(dict(it=it, **balance)) + '\n')
            loss.backward()
            # Added by JA: unclipped norm is always logged; clipping only when --grad_clip > 0.
            grad_norm = torch.nn.utils.clip_grad_norm_(
                mardm.parameters(), args.grad_clip if args.grad_clip > 0 else float('inf'))
            training_metrics['grad_norm'] = grad_norm.detach()
            if not (torch.isfinite(loss) and torch.isfinite(grad_norm)):
                nonfinite_steps += 1
                print(f'Non-finite loss or gradient at iteration {it}; update skipped ({nonfinite_steps} total).')
                if nonfinite_steps > args.max_nonfinite_steps:
                    raise RuntimeError(f'More than {args.max_nonfinite_steps} non-finite updates')
                optimizer.zero_grad()
                continue
            optimizer.step()
            scheduler.step()

            logged_batches += 1
            for tag, value in training_metrics.items():
                value = value.item()
                if tag == 'foot_pen_max':
                    logs[tag] = max(logs[tag], value)
                else:
                    logs[tag] += value
            logs['loss'] += loss.item()
            logs['lr'] += optimizer.param_groups[0]['lr']
            update_ema(mardm, ema_mardm, 0.9999)

            if it % args.log_every == 0:
                mean_loss = OrderedDict()
                for tag, value in logs.items():
                    average = value if tag == 'foot_pen_max' else value / logged_batches
                    logger.add_scalar('Train/%s' % tag, average, it)
                    mean_loss[tag] = average
                logs = defaultdict(def_value, OrderedDict())
                logged_batches = 0
                print_current_loss(start_time, it, total_iters, mean_loss, epoch=epoch, inner_iter=i)

            if args.save_every_iter and it % args.save_every_iter == 0:
                save(pjoin(model_dir, f'it{it:06d}.tar'), epoch, mardm, optimizer, scheduler,
                     it, 'mardm', ema_mardm=ema_mardm, **checkpoint_metadata)
            if args.max_iters and it >= args.max_iters:
                break

        save(pjoin(model_dir, 'latest.tar'), epoch, mardm, optimizer, scheduler,
             it, 'mardm', ema_mardm=ema_mardm, **checkpoint_metadata)
        epoch += 1
        #################################################################################
        #                                      Eval Loop                                #
        #################################################################################
        print('Validation time:')
        ae.eval()
        mardm.eval()
        val_loss = []
        with torch.no_grad():
            for i, batch_data in enumerate(val_loader):
                conds, motion, m_lens = batch_data[:3]
                motion = motion.detach().float().to(device)
                m_lens = m_lens.detach().long().to(device)
                frame_lengths = m_lens.clone()

                latent = ae.encode(motion)
                m_lens = m_lens // 4

                conds = conds.to(device).float() if torch.is_tensor(conds) else conds

                # Validation reports the data objective without physical observations.
                contact = {}
                if labeled:
                    contact = dict(geometry=batch_data[3].to(device), contact_states=batch_data[4].to(device))
                elif p3_conditioner is not None:
                    text_embedding = mardm.encode_text(conds)
                    geometry, states = p3_conditioner.sample(
                        motion, frame_lengths, text_embedding, motion_mean, motion_std,
                    )
                    contact = dict(geometry=geometry, contact_states=states)
                loss = MARDM.forward_loss(mardm, latent, conds, m_lens, **contact)
                val_loss.append(loss.item())

        print(f"Validation loss:{np.mean(val_loss):.3f}")
        logger.add_scalar('Val/loss', np.mean(val_loss), epoch)
        if np.mean(val_loss) < worst_loss:
            print(f"Improved loss from {worst_loss:.02f} to {np.mean(val_loss)}!!!")
            worst_loss = np.mean(val_loss)

        if epoch % args.eval_every == 0:
            log_generated_penetration(epoch)

        # Modified by JA: full generation metrics only at the requested epoch interval.
        if args.need_evaluation and epoch % args.eval_every == 0:
            best_fid, best_div, best_top1, best_top2, best_top3, best_matching, _, clip_score, writer, save_now= evaluation_mardm(
                model_dir, eval_loader, ema_mardm, ae, logger, epoch-1, best_fid=best_fid, clip_score_old=clip_score,
                best_div=best_div, best_top1=best_top1, best_top2=best_top2, best_top3=best_top3,
                best_matching=best_matching, eval_wrapper=eval_wrapper, device=device, train_mean=mean, train_std=std)
            if save_now:
                save(pjoin(model_dir, 'net_best_fid.tar'), epoch-1, mardm, optimizer, scheduler,
                     it, 'mardm', ema_mardm=ema_mardm, **checkpoint_metadata)
        if args.max_iters and it >= args.max_iters:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', type=str, default='MARDM')
    parser.add_argument('--ae_name', type=str, default="AE")
    parser.add_argument('--ae_model', type=str, default='AE_Model')
    parser.add_argument('--model', type=str, default='MARDM-DDPM-XL')
    parser.add_argument('--dataset_name', type=str, default='t2m')
    parser.add_argument('--dataset_dir', type=str, default='./datasets')
    parser.add_argument("--max_motion_length", type=int, default=196)
    parser.add_argument("--unit_length", type=int, default=4)
    parser.add_argument('--batch_size', default=64, type=int)

    parser.add_argument('--epoch', default=500, type=int)
    parser.add_argument('--warm_up_iter', default=2000, type=int)
    parser.add_argument('--lr', default=2e-4, type=float)
    parser.add_argument('--milestones', default=[50_000], nargs="+", type=int)
    parser.add_argument('--lr_decay', default=0.1, type=float)

    parser.add_argument('--diffmlps_batch_mul', type=int, default=4)
    parser.add_argument('--need_evaluation', action="store_true" )
    # Added by JA: keep per-epoch validation loss, reduce full generation evaluation.
    parser.add_argument('--eval_every', type=int, default=20, help='Run full motion evaluation every N epochs.')

    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument('--is_continue', action="store_true")
    parser.add_argument('--checkpoints_dir', type=str, default='./checkpoints')
    parser.add_argument('--pretrained_checkpoints_dir', type=str, default=None,
                        help='Separate root for the frozen AE checkpoint when --checkpoints_dir stores a new run.')

    parser.add_argument('--log_every', default=50, type=int)

    # Added by JA: omit this flag for MSE; include it for continuous-latent ELBO.
    parser.add_argument('--use_kl', action='store_true', help='Use the DDPM continuous-latent RESCALED_KL objective.')
    parser.add_argument('--prediction', choices=('epsilon', 'xstart'), default='epsilon',
                        help='DDPM DiffMLP target: noise (pretrained default) or the clean latent.')
    parser.add_argument('--physmard', action='store_true',
                        help='P3-adaptation Scheme 2: frozen posterior (g, s) plus Eq. (51)/(111).')
    parser.add_argument("--physics_ddim_steps", type=int, default=0,
                        help="Intermediate DDIM jumps for the physics clean estimate; 0 maps x_t -> x_1 -> x_0.")
    # Added by JA: P3 posterior-conditioned Eq. (51)/(111) objective.
    parser.add_argument('--init_mardm_checkpoint', type=str, default='./checkpoints/t2m/DDPM_MSE/model/latest.tar')
    parser.add_argument('--posterior_checkpoint', type=str, default=None,
                        help='Frozen P3 adaptation checkpoint; SHA-bound by --posterior_config.')
    parser.add_argument('--posterior_config', type=str, default=None,
                        help='Explicit identity and calibration record for a provisional P3 adaptation.')
    parser.add_argument('--foot_contact_checkpoint', type=str, default=str(DEFAULT_CHECKPOINT))
    parser.add_argument('--teacher_support_mode', choices=('fixed_floor', 'multilevel'),
                        default='fixed_floor',
                        help='Teacher support semantics: manuscript fixed floor or preserved B6 multilevel inference.')
    parser.add_argument('--contact_prior_checkpoint', type=str,
                        default='./checkpoints/t2m/geometry_contact_prior/geometry_contact_prior_best.pt',
                        help='Distilled contact prior checkpoint selected by --contact_prior_mode.')
    parser.add_argument('--contact_prior_mode', choices=('geometry', 'text_only'), default='geometry',
                        help='Use manuscript p(s|text,g), or explicitly select the legacy text-only prior.')
    parser.add_argument('--c_pidm', type=float, default=None,
                        help='Set only after the all-timestep gradient preflight establishes a coefficient.')
    parser.add_argument('--physics_weighting', choices=('uniform', 'inverse_variance'), default='inverse_variance',
                        help="PIDM contact weight: c_pidm * R ('uniform'), or legacy c_pidm * R / (2 Sigma_t).")
    parser.add_argument('--physics_mask', choices=('partial', 'full'), default='full',
                        help="Physics probe: native training mask ('partial') or all-masked PDF probe ('full').")
    parser.add_argument('--teacher_workers', action='store_true',
                        help='Label training items with the frozen teacher on CPU inside the loader workers.')
    parser.add_argument('--teacher_microbatch', type=int, default=4,
                        help='Items per loader task when --teacher_workers is set (full batches are assembled).')
    parser.add_argument('--teacher_prefetch', type=int, default=16,
                        help='Micro-batches prefetched per loader worker when --teacher_workers is set.')
    parser.add_argument('--grad_clip', type=float, default=0.0, help='Max gradient norm; 0 disables clipping.')
    parser.add_argument('--balance_every', type=int, default=0,
                        help='Log physics/data gradient norms, cosine and per-module norms every N iterations.')
    parser.add_argument('--max_nonfinite_steps', type=int, default=10)
    parser.add_argument('--detect_anomaly', action=argparse.BooleanOptionalAction, default=True,
                        help='torch autograd anomaly detection (slow); --no-detect_anomaly disables it.')
    parser.add_argument('--save_every_iter', type=int, default=0, help='Also save it{N}.tar every N iterations.')
    parser.add_argument('--max_iters', type=int, default=0, help='Stop after N total iterations (0: use --epoch).')
    parser.add_argument('--use_penetration', action='store_true', help='Add the optional floor-penetration term.')

    arg = parser.parse_args()
    if arg.eval_every < 1:
        parser.error('--eval_every must be positive')
    if arg.physics_ddim_steps < 0:
        parser.error('--physics_ddim_steps must be non-negative')
    if arg.physmard and arg.c_pidm is None:
        parser.error('--physmard requires --c_pidm after the all-timestep gradient preflight has completed')
    if arg.physmard and (not arg.posterior_checkpoint or not arg.posterior_config):
        parser.error('--physmard requires both --posterior_checkpoint and --posterior_config')
    if arg.physmard and not arg.is_continue and not os.path.exists(arg.init_mardm_checkpoint):
        parser.error(f'--physmard needs a pretrained MARDM checkpoint: {arg.init_mardm_checkpoint} not found')
    if arg.physmard:
        if not os.path.exists(arg.posterior_checkpoint):
            parser.error(f'P3 posterior checkpoint not found: {arg.posterior_checkpoint}')
        if not os.path.exists(arg.posterior_config):
            parser.error(f'P3 adaptation config not found: {arg.posterior_config}')
        try:
            p3cfg = json.load(open(arg.posterior_config))
            from models.foot_contact.p3_conditioner import sha256_file
            if p3cfg.get('posterior_identity') != 'P3_label_free_anatomically_anchored_adaptation':
                raise ValueError('posterior_identity is not the explicit P3 adaptation')
            if p3cfg.get('weak_path_likelihood_weight') != 0.0:
                raise ValueError('P3 must record weak_path_likelihood_weight=0')
            if sha256_file(arg.posterior_checkpoint) != p3cfg.get('posterior_checkpoint_sha256'):
                raise ValueError('posterior checkpoint SHA-256 mismatch')
        except Exception as exc:
            parser.error(f'P3 adaptation verification failed: {exc}')
        if arg.teacher_workers:
            parser.error('P3 posterior sampling is performed on GPU; --teacher_workers is incompatible')
        if arg.need_evaluation:
            parser.error('Use the dedicated saved-motion evaluation after training; this run is the teacher-conditioned pilot')
        if arg.physics_weighting != 'inverse_variance' or arg.physics_mask != 'full':
            parser.error('P3 Scheme 2 requires Eq. (110) inverse-variance weighting and a fully masked auxiliary pass')
        if arg.use_kl or arg.prediction != 'xstart' or arg.use_penetration:
            parser.error('P3 Scheme 2 requires direct-z0 MSE and the manuscript Eq. (51) residual only')
        if arg.is_continue:
            parser.error('Start each matched S2 arm from the same explicit 48k EMA initializer')
    main(arg)
