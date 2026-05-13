import os
import oyaml as yaml
import math
import time
import logging
import cv2
import torch
import shutil
import numpy as np
import random
import tqdm
import argparse
import torch.distributed as dist

from vfi import get_loader, get_loss, get_model, get_optimizer
from vfi.solver import Solver

from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data.distributed import DistributedSampler


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LOGGER_NAME = 'm2m.train'

def _setup_file_logger(log_path, enabled):
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    if not enabled:
        logger.addHandler(logging.NullHandler())
        return logger
    #end
    log_dir = os.path.join(log_path, 'logger')
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, 'train.log')
    fmt = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')
    fh = logging.FileHandler(log_file, encoding='utf-8')
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger
#end

def _gather_rng_state():
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
#end

def train(cfg, local_rank, resume_dir=None, single_gpu=False, log_root='logs'):

    ## setup environment
    seed = 1234
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

    exp_stem = os.path.basename(cfg['exp_name'])[:-4]
    cfg_resume = (cfg.get('training') or {}).get('resume')
    if cfg_resume is not None and not isinstance(cfg_resume, str):
        cfg_resume = str(cfg_resume)
    #end
    resume_dir = resume_dir or cfg_resume or ''
    resume_dir = resume_dir.strip()
    ckpt_name = 'checkpoint_last.pt'

    if resume_dir:
        log_path = os.path.abspath(resume_dir)
        if not os.path.isdir(log_path):
            raise FileNotFoundError(f'resume path is not a directory: {log_path}')
        #end
    else:
        run_id = random.randint(1, 100000)
        log_path = os.path.join(os.path.abspath(log_root), exp_stem, str(run_id))
    #end

    log_to_file = bool(single_gpu or local_rank <= 0)
    logger = _setup_file_logger(log_path, log_to_file)
        
    if single_gpu or local_rank <= 0:
        os.makedirs(log_path, exist_ok=True)
        writer = SummaryWriter(log_path + '/train')
        writer_val = SummaryWriter(log_path + '/validate')
        shutil.copy(cfg['exp_name'], log_path)
        logger.info('log_path=%s tensorboard=%s', log_path, os.path.join(log_path, 'train'))
    else:
        writer, writer_val = None, None


    ## setup device

    if not single_gpu:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method='env://')
    elif torch.cuda.is_available():
        torch.cuda.set_device(0)
    #end

    step = 0
    val_psnr = 0.0
    ckpt_path = os.path.join(log_path, ckpt_name)
    ckpt_interval = int(cfg['training'].get('ckpt_interval', 5000))

    # Setup Dataloader
    data_loader = get_loader(cfg["data"]["dataset"])

    dataset_train = data_loader(dataset_split='train', dataset_path=cfg["data"]["path"])
    if single_gpu:
        bs = int(cfg["training"]["batch_size"])
        train_data = DataLoader(dataset_train, batch_size=bs, num_workers=cfg["training"]["n_workers"], pin_memory=True, drop_last=True, shuffle=True)
        sampler = None
    else:
        sampler = DistributedSampler(dataset_train, shuffle=True)
        train_data = DataLoader(dataset_train, batch_size=cfg["training"]["batch_size"]//torch.cuda.device_count(), num_workers=cfg["training"]["n_workers"], pin_memory=True, drop_last=True, sampler=sampler)
    #end
    step_per_epoch = len(train_data)

    dataset_val = data_loader(dataset_split='validation', dataset_path=cfg["data"]["path"])
    val_data = DataLoader(dataset_val, batch_size=1, pin_memory=True, num_workers=cfg["training"]["n_workers"], drop_last=True)
    
    #Setup Loss
    loss = get_loss(cfg['training']['loss'])

    #Setup Model
    model = get_model(cfg['model'])

    #Setup optimizer
    optimizer = get_optimizer(cfg['training']['optimizer'],model)

    solver = Solver(model, optimizer, loss, local_rank, use_ddp=not single_gpu)

    if resume_dir:
        if os.path.isfile(ckpt_path):
            step, val_psnr = solver.load_training_checkpoint(ckpt_path, local_rank)
            if not single_gpu:
                dist.barrier()
            #end
            logger.info('Resumed from %s step=%s val_psnr=%.4f', ckpt_path, step, val_psnr)
        else:
            logger.warning('resume dir set but %s missing; training from step 0.', ckpt_path)
        #end
        if not single_gpu:
            dist.barrier()
        #end
    #end

    #################
    time_stamp = time.time()
    #evaluate(solver, val_data, step, local_rank, writer_val)

    epoch_idx = step // step_per_epoch if step_per_epoch else 0
    while step <= cfg["training"]["train_iters"]:
        if sampler is not None:
            sampler.set_epoch(epoch_idx)
        #end
        epoch_idx += 1
        for img0, img1, gt, t_loc in train_data:
            data_time_interval = time.time() - time_stamp
            time_stamp = time.time()

            img0 = img0.to(device, non_blocking=True) / 255.
            img1 = img1.to(device, non_blocking=True) / 255.
            gt = gt.to(device, non_blocking=True) / 255

            ###################################################
            output = solver.update(img0, img1, gt, step, cfg["training"]["train_iters"], training=True, fltTimes=[t_loc])
            train_time_interval = time.time() - time_stamp

            pred = output['pred']
            output.pop('pred')

            time_stamp = time.time()
            if step % 100 == 1 and (single_gpu or local_rank == 0):
                for intGroup, objGroup in enumerate(solver.optimG.optim.param_groups):
                    writer.add_scalar('lr-'+str(intGroup), objGroup['lr'], step)
                #end

                for (los_n,los_v) in output.items():
                    writer.add_scalar(los_n, los_v, step)
                #end
            #end
       
            if step % 1000 == 1 and (single_gpu or local_rank == 0):
                gt = (gt.permute(0, 2, 3, 1).detach().cpu().numpy() * 255).astype('uint8')
                pred = (pred.permute(0, 2, 3, 1).detach().cpu().numpy() * 255).astype('uint8')

                for i in range(2):
                    imgs = np.concatenate((pred[i], gt[i]), 1)[:, :, ::-1]
                    writer.add_image(str(i) + '/img', imgs, step, dataformats='HWC')
                #end

                writer.flush()
            #end

            if step % 500 == 1 and (single_gpu or local_rank == 0):
                logger.info('Iter:%s/%s time:%.2f+%.2f total_loss:%.4e', step, cfg["training"]["train_iters"], data_time_interval, train_time_interval, output['lossttl'])
            #end
            
            if step%cfg['training']['val_interval']==1:
                bestflag = False             
                if single_gpu or local_rank == 0:
                    psnr_ = evaluate(solver, val_data, step, local_rank, writer_val)
                    if psnr_ > val_psnr:
                        val_psnr = psnr_
                        bestflag = True
                    #end
                    solver.save_model(log_path, local_rank, bestflag)    
                #end
                #dist.barrier()
            #emd

            step += 1

            if step > 0 and step % ckpt_interval == 0:
                solver.save_training_checkpoint(ckpt_path, local_rank, step, val_psnr, _gather_rng_state())
                if single_gpu or local_rank == 0:
                    logger.info('Saved checkpoint step=%s -> %s', step, ckpt_path)
                #end
                if not single_gpu:
                    dist.barrier()
                #end
            #end
        #end
    #end
#end

def evaluate(solver, val_data, step, local_rank, writer_val):
    logger = logging.getLogger(LOGGER_NAME)
    loss_tt_list = []
    psnr_list = []
    time_stamp = time.time()
    for i, (img0, img1, gt, t_loc) in enumerate(val_data):

        img0 = img0.to(device, non_blocking=True) / 255.
        img1 = img1.to(device, non_blocking=True) / 255.
        gt = gt.to(device, non_blocking=True) / 255.

        with torch.no_grad():
            output = solver.update(img0, img1, gt, training=False, fltTimes=[t_loc])
        #end

        pred = output['pred']

        pred = pred.cpu().numpy()[0, :, :, :].transpose(1, 2, 0)
        pred = np.round(255*pred).astype('uint8') / 255.
        pred = torch.FloatTensor(pred.transpose(2, 0, 1)[None, :, :, :]).cuda()

        loss_tt_list.append(output['lossttl'].cpu().numpy())

        for j in range(gt.shape[0]):
            psnr = -10 * math.log10(torch.mean((gt[j] - pred[j]) * (gt[j] - pred[j])).cpu().data)
            psnr_list.append(psnr)
        #end

        gt = (gt.permute(0, 2, 3, 1).cpu().numpy() * 255).astype('uint8')
        pred = (pred.permute(0, 2, 3, 1).cpu().numpy() * 255).astype('uint8')

        if i == 0 and local_rank == 0:
            for j in range(2):
                imgs = np.concatenate((pred[i], gt[i]), 1)[:, :, ::-1]
                writer_val.add_image(str(i) + '/img', imgs.copy(), step, dataformats='HWC')
            #end
        #end
    #end
    
    eval_time_interval = time.time() - time_stamp
    if local_rank == 0:
        logger.info('eval time: %s psnr: %s', eval_time_interval, np.array(psnr_list).mean())
        writer_val.add_scalar('loss_ltotal', np.array(loss_tt_list).mean(), step)
        writer_val.add_scalar('psnr', np.array(psnr_list).mean(), step)
    #end

    return np.array(psnr_list).mean()
#end

        
if __name__ == "__main__":    
    parser = argparse.ArgumentParser(description='vfi')
    parser.add_argument(
        "--config",
        nargs="?",
        type=str,
        default="configs/VFI_NewLoss.yml",
        help="Configuration file to use",
    )

    parser.add_argument('--local_rank', type=int, default=None)
    parser.add_argument(
        '--resume',
        type=str,
        default='',
        help='Run directory to resume (same folder as TensorBoard logs; expects checkpoint_last.pt inside)',
    )

    parser.add_argument(
        '--single_gpu',
        action='store_true',
        help='Train on one GPU without DDP (uses full training.batch_size, standard DataLoader shuffle)',
    )

    parser.add_argument(
        '--log_root',
        type=str,
        default='logs',
        help='Root directory for runs; each job uses <log_root>/<config_stem>/<run_id>/ with logger/train.log inside',
    )

    args = parser.parse_args()
    if args.single_gpu:
        local_rank = 0
    else:
        local_rank = args.local_rank
        if local_rank is None:
            local_rank = int(os.environ.get('LOCAL_RANK', os.environ.get('RANK', '0')))
        #end
    #end
    with open(args.config) as fp:
        cfg = yaml.safe_load(fp)

    cfg['exp_name'] = args.config

    train(
        cfg,
        local_rank=local_rank,
        resume_dir=args.resume or None,
        single_gpu=args.single_gpu,
        log_root=args.log_root,
    )
