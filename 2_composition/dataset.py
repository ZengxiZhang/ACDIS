from torch.utils.data import Dataset
import  numpy as np
import cv2, torch
import os
import glob
from collections import OrderedDict
import random
import time

class TrainDataset(Dataset):
    def __init__(self, data_path):

        self.train_path = data_path
        self.datas = OrderedDict()
        self.height = 384
        self.width = 512
        datas = glob.glob(os.path.join(self.train_path, '*'))
        for data in sorted(datas):
            data_name = data.split('/')[-1].split('\\')[-1]
            if data_name == 'warp1' or data_name == 'warp2' or data_name == 'mask1' or data_name == 'mask2' or data_name=='moving_mask':
                self.datas[data_name] = {}
                self.datas[data_name]['path'] = data
                self.datas[data_name]['image'] = glob.glob(os.path.join(data, '*.jpg'))+glob.glob(os.path.join(data, '*.png'))
                self.datas[data_name]['image'].sort()
        print(self.datas.keys())

    def __getitem__(self, index):

        # load image1
        warp1 = cv2.imread(self.datas['warp1']['image'][index])
        warp1 = cv2.resize(warp1, (self.width, self.height))
        warp1 = warp1.astype(dtype=np.float32)
        # warp1 = (warp1 / 127.5) - 1.0
        warp1 = warp1 /255.
        warp1 = np.transpose(warp1, [2, 0, 1])

        # load image2
        warp2 = cv2.imread(self.datas['warp2']['image'][index])
        warp2 = cv2.resize(warp2, (self.width, self.height))
        warp2 = warp2.astype(dtype=np.float32)
        # warp2 = (warp2 / 127.5) - 1.0
        warp2 = warp2 / 255.
        warp2 = np.transpose(warp2, [2, 0, 1])

        # load mask1
        mask1 = cv2.imread(self.datas['mask1']['image'][index])
        mask1 = cv2.resize(mask1, (self.width, self.height), interpolation = cv2.INTER_NEAREST)
        mask1 = mask1.astype(dtype=np.float32)
        mask1 = np.expand_dims(mask1[:,:,0], 2) / 255
        mask1 = np.transpose(mask1, [2, 0, 1])

        # load mask2
        mask2 = cv2.imread(self.datas['mask2']['image'][index])
        mask2 = cv2.resize(mask2, (self.width, self.height), interpolation = cv2.INTER_NEAREST)
        mask2 = mask2.astype(dtype=np.float32)
        mask2 = np.expand_dims(mask2[:,:,0], 2) / 255
        mask2 = np.transpose(mask2, [2, 0, 1])

        # load moving mask
        mask_mov = cv2.imread(self.datas['moving_mask']['image'][index])
        mask_mov = cv2.resize(mask_mov, (self.width, self.height), interpolation = cv2.INTER_NEAREST)
        mask_mov = mask_mov.astype(dtype=np.float32)
        mask_mov = np.expand_dims(mask_mov[:,:,0], 2) / 255
        mask_mov = np.transpose(mask_mov, [2, 0, 1])


        # convert to tensor
        warp1_tensor = torch.tensor(warp1)
        warp2_tensor = torch.tensor(warp2)
        mask1_tensor = torch.tensor(mask1)
        mask2_tensor = torch.tensor(mask2)
        mask_mov_tensor = torch.tensor(mask_mov)

        #return (input1_tensor, input2_tensor, mask1_tensor, mask2_tensor)

        if_exchange = random.randint(0,1)
        if if_exchange == 0:
            return (warp1_tensor, warp2_tensor, mask1_tensor, mask2_tensor,mask_mov_tensor)
        else:
            return (warp2_tensor, warp1_tensor, mask2_tensor, mask1_tensor, mask_mov_tensor)

    def __len__(self):
        return len(self.datas['warp1']['image'])

class TestDataset(Dataset):
    def __init__(self, data_path):

        self.test_path = data_path
        self.datas = OrderedDict()

        datas = glob.glob(os.path.join(self.test_path, '*'))
        for data in sorted(datas):
            data_name = data.split('/')[-1].split('\\')[-1]
            if data_name == 'warp1' or data_name == 'warp2' or data_name == 'mask1' or data_name == 'mask2':
                self.datas[data_name] = {}
                self.datas[data_name]['path'] = data
                self.datas[data_name]['image'] = glob.glob(os.path.join(data, '*.jpg')) + glob.glob(os.path.join(data, '*.png'))
                self.datas[data_name]['image'].sort()

        print(self.datas.keys())

    def __getitem__(self, index):
        name=self.datas['warp1']['image'][index].split('/')[-1].split('\\')[-1]

                # load image1
        warp1 = cv2.imread(self.datas['warp1']['image'][index])
        height,width,_=warp1.shape
        if warp1.shape[0]<425:
            warp1=cv2.resize(warp1,(warp1.shape[1],420))
        warp1 = warp1.astype(dtype=np.float32)
        warp1 = (warp1 / 127.5) - 1.0
        warp1 = np.transpose(warp1, [2, 0, 1])

        # load image2
        warp2 = cv2.imread(self.datas['warp2']['image'][index])
        if warp2.shape[0]<425:
            warp2=cv2.resize(warp2,(warp2.shape[1],420))
        warp2 = warp2.astype(dtype=np.float32)
        warp2 = (warp2 / 127.5) - 1.0
        warp2 = np.transpose(warp2, [2, 0, 1])

        # load mask1
        mask1 = cv2.imread(self.datas['mask1']['image'][index])
        if mask1.shape[0]<425:
            mask1=cv2.resize(mask1,(mask1.shape[1],420), interpolation=cv2.INTER_NEAREST)
        if len(mask1.shape)<3:
            mask1=np.stack((mask1,mask1,mask1),-1)
        mask1 = mask1.astype(dtype=np.float32)
        mask1 = np.expand_dims(mask1[:,:,0], 2) / 255
        mask1 = np.transpose(mask1, [2, 0, 1])

        # load mask2
        mask2 = cv2.imread(self.datas['mask2']['image'][index])
        if mask2.shape[0]<425:
            mask2=cv2.resize(mask2,( mask2.shape[1],420), interpolation=cv2.INTER_NEAREST)
        if len(mask2.shape)<3:
            mask2=np.stack((mask2, mask2, mask2),-1)
        mask2 = mask2.astype(dtype=np.float32)
        mask2 = np.expand_dims(mask2[:,:,0], 2) / 255
        mask2 = np.transpose(mask2, [2, 0, 1])

        # convert to tensor
        warp1_tensor = torch.tensor(warp1)
        warp2_tensor = torch.tensor(warp2)
        mask1_tensor = torch.tensor(mask1)
        mask2_tensor = torch.tensor(mask2)
        # print("&&&&&&&&&&&&&&&&&&&&")
        # print(warp1_tensor.shape)
        # print(warp2_tensor.shape)
        # print(mask1_tensor.shape)
        # print(mask2_tensor.shape)
        # print("&&&&&&&&&&&&&&&&&&&&")
        return (warp1_tensor, warp2_tensor, mask1_tensor, mask2_tensor,name,width,height)

    def __len__(self):

        return len(self.datas['warp1']['image'])


