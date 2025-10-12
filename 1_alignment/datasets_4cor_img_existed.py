import numpy as np
import torch
import torch.utils.data as data
import torch.nn.functional as F
import torchgeometry as tgm
import os
import math
import random
from glob import glob
import os.path as osp
import cv2
from torchvision import datasets, transforms
from skimage import io
import torchvision
from prior import AtmLight, DarkIcA, DarkChannel
marginal = 32
patch_size = 128

composed_transform1 = transforms.Compose([transforms.ToPILImage(),transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.25), transforms.ToTensor(),transforms.RandomErasing(p=0.25, scale=(0.01, 0.1), ratio=(0.3, 3.3), value='random')])

class homo_dataset(data.Dataset):
    def __init__(self):

        self.is_test = False
        self.init_seed = True
        self.image_list_img1 = []
        self.image_list_img2 = []
        self.dataset = []
        self.colorjit = False

    def __getitem__(self, index):
        if not self.init_seed:
            worker_info = torch.utils.data.get_worker_info()
            if worker_info is not None:
                torch.manual_seed(worker_info.id)
                np.random.seed(worker_info.id)
                random.seed(worker_info.id)
                self.init_seed = True

        img1 = cv2.imread(self.image_list_img1[index])
        img2 = cv2.imread(self.image_list_img2[index])

        name = self.image_list_img1[index][-8:]

        (height, width, _) = img1.shape

      
        warped_image = img2
        img_patch_ori = img1#[top_left_point[1]:bottom_right_point[1], top_left_point[0]:bottom_right_point[0], :]
        img_patch_pert = warped_image
  

        img_patch_ori = img_patch_ori[:, :, ::-1].copy()
        img_patch_pert = img_patch_pert[:, :, ::-1].copy()
        
        img_ori_small = cv2.resize(img_patch_ori, (patch_size, patch_size))/255.0
        img_pert_small = cv2.resize(img_patch_pert, (patch_size, patch_size))/255.0
        
        
        dark1 = DarkChannel(img_ori_small)
        atmlight1 = AtmLight(img_ori_small, dark1)
        IcA1 = DarkIcA(img_ori_small, atmlight1)

        dark2 = DarkChannel(img_pert_small)
        atmlight2 = AtmLight(img_pert_small, dark2)
        IcA2 = DarkIcA(img_pert_small, atmlight2)
        
        IcA1 = np.expand_dims(IcA1,0)
        IcA2 = np.expand_dims(IcA2,0)
        
        img1 = torch.from_numpy((img_patch_ori)).float().permute(2, 0, 1)
        img2 = torch.from_numpy((img_patch_pert)).float().permute(2, 0, 1)
        IcA1 = torch.from_numpy((IcA1)).float()
        IcA2 = torch.from_numpy((IcA2)).float()
        atmlight1 = torch.from_numpy((atmlight1[0])).float()
        atmlight2 = torch.from_numpy((atmlight2[0])).float()       

        
        if self.colorjit:
            img1 = composed_transform1(img1/255) * 255
            img2 = composed_transform1(img2/255) * 255

        
        # return img1, img2, atmlight1, atmlight2, IcA1, IcA2, flow, H, name, p_shift
        return img1, img2, atmlight1, atmlight2, IcA1, IcA2, name

class MYDATA(homo_dataset):
    def __init__(self, args):
        super(MYDATA, self).__init__()
 

        root_img1 = os.path.join(args.data_path, 'input1')
        root_img2 = os.path.join(args.data_path, 'input2')
        self.colorjit = False
        self.dataset = args.dataset
        self.image_list_img1 = sorted(glob(osp.join(root_img1, '*g')))
        self.image_list_img2 = sorted(glob(osp.join(root_img2, '*g')))

    def __len__(self):
        return int(len(self.image_list_img1))


def fetch_dataloader(args):

    # if split == 'train':
    #     train_dataset = MYDATA(split='train',dataset=args.dataset)
    #     train_loader = data.DataLoader(train_dataset, batch_size=args.batch_size,
    #                                    pin_memory=True, shuffle=True, num_workers=16, drop_last=False)
    #     print('Training with %d image pairs' % len(train_dataset))
    # else: 
    train_dataset = MYDATA(args)
    train_loader = data.DataLoader(train_dataset, batch_size=args.batch_size,
                                    pin_memory=True, shuffle=False, num_workers=16, drop_last=False)       

    return train_loader

