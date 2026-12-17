import logging
import os
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import open_clip
import torch
import wandb

import models.uni3d as models
from paths import SCANNET_PROC, FEATS3D_DIR, CKPT_CLIP_EVA02, TIMM_EVA_GIANT
from utils import utils
from utils.distributed import is_master, init_distributed_device, world_info_from_env, create_deepspeed_config
from utils.logger import setup_logging
from utils.params import parse_args


def random_seed(seed=42, rank=0):
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    random.seed(seed + rank)


def main(args):
    args, ds_init = parse_args(args)

    if not args.pretrained:
        args.pretrained = str(CKPT_CLIP_EVA02)
    if not getattr(args, 'pretrained_pc', None):
        args.pretrained_pc = str(TIMM_EVA_GIANT)

    if not Path(args.pretrained).exists():
        raise FileNotFoundError(
            f"{args.pretrained} not found. Please download to {CKPT_CLIP_EVA02}")
    if not Path(args.pretrained_pc).exists():
        raise FileNotFoundError(
            f"{args.pretrained_pc} not found. Please download to {TIMM_EVA_GIANT}")

    clip_model, _, _ = open_clip.create_model_and_transforms(
        'EVA02-E-14-plus', pretrained=args.pretrained)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.allow_tf32 = True 
   
    # get the name of the experiments
    if args.name is None:
        args.name = '-'.join([
            datetime.now().strftime("%Y_%m_%d-%H_%M_%S"),
            f"model_{args.model}",
            f"lr_{args.lr}",
            f"b_{args.batch_size}",
            f"j_{args.workers}",
            f"p_{args.precision}",
        ])
    else:
        args.name = '-'.join([
            args.name,
            datetime.now().strftime("%Y_%m_%d-%H")
        ])
    
    if ds_init is not None:
        dsconfg_path = os.path.join(os.getcwd(), "dsconfig", args.name)
        os.makedirs(dsconfg_path, exist_ok=True)
        create_deepspeed_config(args)

    # discover initial world args early so we can log properly
    args.distributed = False
    args.local_rank, args.rank, args.world_size = world_info_from_env()
    args.log_path = None
    if is_master(args, local=args.log_local):
        log_base_path = os.path.join(args.logs, args.name)
        os.makedirs(log_base_path, exist_ok=True)
        log_filename = f'out-{args.rank}' if args.log_local else 'out.log'
        args.log_path = os.path.join(log_base_path, log_filename)
        if os.path.exists(args.log_path):
            logging.error("Experiment already exists. Use --name {} to specify a new experiment.")
            return -1

    # Set logger
    args.log_level = logging.DEBUG if args.debug else logging.INFO
    setup_logging(args.log_path, args.log_level)
    
    # fully initialize distributed device environment
    device = init_distributed_device(args)

    if args.wandb and is_master(args):
        assert wandb is not None, 'Please install wandb.'
        logging.debug('Starting wandb.')
        wandb.init(project=args.wandb_project_name, 
                name=args.name,
                notes=args.wandb_notes,
                config=vars(args), 
                settings=wandb.Settings(start_method="fork"))
    if args.precision == 'fp16':
        logging.warning(
            'It is recommended to use AMP mixed-precision instead of FP16. '
            'FP16 support needs further verification and tuning, especially for train.')
    elif args.distributed:
        logging.info(
            f'Running in distributed mode with multiple processes. Device: {args.device}.'
            f'Process (global: {args.rank}, local {args.local_rank}), total {args.world_size}.')
    else:
        logging.info(f'Running with a single process. Device {args.device}.')

    random_seed(args.seed, 0)

    # create model
    logging.info("=> creating model: {}".format(args.model))
    model = getattr(models, args.model)(args=args)
    model.to(device)
    state = torch.load(args.pretrained_pc, map_location='cpu')
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    model.point_encoder.visual.load_state_dict(state, strict=False)

    extract_3d_feat(args, model)


def extract_3d_feat(args, model):
    checkpoint = torch.load(args.ckpt_path, map_location='cpu')
    logging.info('loaded checkpoint {}'.format(args.ckpt_path))
    sd = checkpoint['module']
    if not args.distributed and next(iter(sd.items()))[0].startswith('module'):
        sd = {k[len('module.'):]: v for k, v in sd.items()}
    model.load_state_dict(sd)
    model.eval()

    data_dir = str(SCANNET_PROC / "pcd_all")
    from tqdm import tqdm

    scan_ids = [x.split('.')[0] for x in os.listdir(data_dir)]
    scan_ids.sort()

    outputs = {}
    for scan_id in tqdm(scan_ids):
        points, colors, instance_class_labels, instance_segids = torch.load(
            os.path.join(data_dir, f"{scan_id}.pth")
        )
        num_insts = len(instance_class_labels)
        for i in range(num_insts):
            inst_mask = instance_segids[i]
            pc = points[inst_mask]
            if len(pc) < 10:
                print(scan_id, i, "empty bbox")
                continue
            rgb = colors[inst_mask] / 255.
            centroid = np.mean(pc, axis=0)
            pc = pc - centroid
            m = np.max(np.sqrt(np.sum(pc ** 2, axis=1)))
            pc = pc / m
            pc = torch.tensor(pc).to(args.device)
            rgb = torch.tensor(rgb).to(args.device)
            input = torch.cat([pc, rgb], dim=-1).unsqueeze(0)
            while input.shape[1] < 64:
                input = torch.cat([input, input], dim=1)
            pc_feature = utils.get_model(model).encode_pc(input)
            # pc_feature = pc_feature / pc_feature.norm(dim=-1, keepdim=True)
            outputs[f"{scan_id}_{i:02}"] = pc_feature.squeeze(0).detach().cpu()

    out_file = Path(FEATS3D_DIR) / "scannet_mask3d_uni3d_feats.pt"
    Path(FEATS3D_DIR).mkdir(parents=True, exist_ok=True)
    torch.save(outputs, out_file)


if __name__ == '__main__':
    main(sys.argv[1:])
