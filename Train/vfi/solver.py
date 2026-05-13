import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
import zipfile
import glob
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Solver:
    def __init__(self, model, optimizer=None, loss=None, local_rank=-1, use_ddp=True):
        super(Solver, self).__init__()
    
        self.local_rank = local_rank
        self.use_ddp = use_ddp

        self.netNetwork = model  
        self.netNetwork.to(device)
        if use_ddp:
            self.netNetwork = DDP(self.netNetwork, device_ids=[self.local_rank], output_device=self.local_rank, find_unused_parameters=False)
        #end


        self.optimG = optimizer
        self.losses = loss
    #end

    def _model_state(self):
        return self.netNetwork.module.state_dict() if self.use_ddp else self.netNetwork.state_dict()
    #end

    def _load_model_state(self, state):
        if self.use_ddp:
            self.netNetwork.module.load_state_dict(state)
        else:
            self.netNetwork.load_state_dict(state)
        #end
    #end

    def update(self, im0, im1, gt, step=0, t_step=0, training=True, fltTimes=[0.5]):

        if training:
            self.netNetwork.train()
            self.optimG.zero_grad()

            pred = self.netNetwork(im0, im1, fltTimes)[0]

            output ={'pred':pred}

            loss_G = 0.0

            for loss_f in self.losses:
                loss_v = loss_f[2](pred,gt).mean()
                loss_G += loss_v*loss_f[1]
                output[loss_f[0]] = loss_v
            #end

            output['lossttl'] = loss_G
            loss_G.backward()

            nn.utils.clip_grad_norm_(self.netNetwork.parameters(), 1)

            self.optimG.step()
        else:
            self.netNetwork.eval()

            pred = self.netNetwork(im0, im1, fltTimes)[0]
            #pdb.set_trace()
            output ={'pred':pred}
            
            loss_G = 0.0
            for loss_f in self.losses:
                loss_v = loss_f[2](pred,gt).mean()
                loss_G += loss_v*loss_f[1]
                output[loss_f[0]] = loss_v
            #end
            output['lossttl'] = loss_G
        #end
            
        return output
    #end


    def save_model(self, path, rank, bestflag=False):
        if rank == 0:

            torch.save(self._model_state(), '{}/model.pkl'.format(path))

            with zipfile.ZipFile('{}/code.zip'.format(path), 'w', zipfile.ZIP_STORED) as objZip:
                for strFile in sorted(glob.glob('./vfi/*')):
                    objZip.write(strFile, strFile)
                #end
            #end

            if bestflag:
                torch.save(self._model_state(), '{}/model_best.pkl'.format(path))
            #end
        #end
    #end
    
 
    def load_model(self, path, bestflag=False, rank=0):
        load_path = path + '/model_best.pkl' if bestflag else path + '/model.pkl'
        map_loc = torch.device('cuda', self.local_rank) if torch.cuda.is_available() else torch.device('cpu')
        state = torch.load(load_path, map_location=map_loc)
        self._load_model_state(state)
    #end

    def save_training_checkpoint(self, ckpt_path, rank, step, val_psnr, rng_states=None):
        if rank != 0:
            return
        payload = {
            'step': step,
            'val_psnr': float(val_psnr),
            'model': self._model_state(),
            'optimizer': self.optimG.optim.state_dict(),
            'optimizer_it': int(self.optimG.it),
        }
        if rng_states is not None:
            payload['rng'] = rng_states
        #end
        torch.save(payload, ckpt_path)
    #end

    def load_training_checkpoint(self, ckpt_path, rank):
        map_loc = torch.device('cuda', self.local_rank) if torch.cuda.is_available() else torch.device('cpu')
        ckpt = torch.load(ckpt_path, map_location=map_loc)
        self._load_model_state(ckpt['model'])
        self.optimG.optim.load_state_dict(ckpt['optimizer'])
        self.optimG.it = int(ckpt['optimizer_it'])
        rng = ckpt.get('rng')
        if rng is not None:
            import random
            random.setstate(rng['python'])
            np.random.set_state(rng['numpy'])
            torch_rng = rng['torch']
            if torch_rng.device.type != 'cpu':
                torch_rng = torch_rng.cpu()
            #end
            torch.set_rng_state(torch_rng)
            if rng.get('cuda') is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(rng['cuda'])
            #end
        #end
        return int(ckpt['step']), float(ckpt['val_psnr'])
    #end
#end
