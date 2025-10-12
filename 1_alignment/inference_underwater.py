import sys
import numpy as np
import random
import cv2
import os
import torch
import torchvision
import argparse
import scipy
from output_spatial_transform import Transform_output
from tensorDLT import output_solve_DLT
from enhance.filters_underwater import *
from enhance.model_underwater import CNNPP
from prior import *
import datasets_4cor_img_existed as datasets
from rhwf import RHWF, Get_Flow, Initialize_Flow
from utils import *
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)

def enhance(img1, img2, para, filter):
    p1 = para(img1)
    img1 = img1.double()
    dark1 = DarkChannel_tensor(img1)
    atm1 = AtmLight_tensor(img1, dark1)
    Ica1 = DarkIcA_tensor(img1, atm1).unsqueeze(1)
    
    p2 = para(img2)
    img2 = img2.double()
    dark2 = DarkChannel_tensor(img2)
    atm2 = AtmLight_tensor(img2, dark2)
    Ica2 = DarkIcA_tensor(img2, atm2).unsqueeze(1)
    p = (p1 + p2)/2
    
    out_high1 = filter(img1, p, atm1, Ica1)
    out_high2 = filter(img2, p, atm2, Ica2)
    
    return out_high1, out_high2

def evaluate_SNet(model, para, filter, val_dataset, device, batch_size=0, args = None):

    assert batch_size > 0, "batchsize > 0"
    out_folder = args.outpath
    transform_output=Transform_output()
    ini_flow=Initialize_Flow()
    get_flow=Get_Flow((1,3,128,128),test=True)
    a = []
    name_arr = []
    for i_batch, data_blob in enumerate(val_dataset):
        img1, img2, amt1, amt2, Ica1, Ica2, name  = [x for x in data_blob]
        img1 = img1.to(device)
        img2 = img2.to(device)
        amt1 = amt1.to(device)
        amt2 = amt2.to(device)
        Ica1 = Ica1.to(device)
        Ica2 = Ica2.to(device)
        _, _, H, W = img1.shape
        pre_size = [W, H]
        pre_size = torch.tensor(pre_size).to(args.device)
        re_size = [args.imgsize, args.imgsize]
        re_size = torch.tensor(re_size).to(args.device)
        s_img1 = torch.nn.functional.interpolate(img1, size=(args.imgsize, args.imgsize), mode='bilinear', align_corners=False)
        s_img2 = torch.nn.functional.interpolate(img2, size=(args.imgsize, args.imgsize), mode='bilinear', align_corners=False)

        four_pred, imgs_en_concat, imgs_concat, imgs_en, imgs = model(s_img1, s_img2, amt1, amt2, Ica1, Ica2, para, filter, iters_lev0=args.iters_lev0, iters_lev1=args.iters_lev1, test_mode=True)
        coords0, coords1 = ini_flow(img1, 1)
        coords1, pre_shift = get_flow(four_pred,1)
        now_shift = pre_shift.cpu().detach().numpy()
        print('name is', name[0])

        pre_shift = pre_shift.to(args.device)
        pre_size = pre_size.to(args.device)
        pre_shift = pre_shift*pre_size/re_size
        pre_shift = pre_shift.reshape(1, 8, 1)
        

        shift = four_pred.permute(0, 2, 3, 1)
        shift = shift*pre_size/re_size
        shift = shift.reshape(1, 8, 1)
        H = output_solve_DLT(shift, pre_size)
        img1, img2 = enhance(img1/255, img2/255, para, filter)
        warps = transform_output(torch.cat((img1, img2),1), H, pre_size, pre_shift)
    
        warp1_H=warps[0][0:3].permute(1,2,0).detach().cpu().numpy()
        warp2_H=warps[0][3:6].permute(1,2,0).detach().cpu().numpy()
        warp1_H_ones=warps[0][6:9].permute(1,2,0).detach().cpu().numpy()
        warp2_H_ones=warps[0][9:12].permute(1,2,0).detach().cpu().numpy()
        cv2.imwrite(os.path.join(out_folder,'mask1',name[0]),cv2.cvtColor(warp1_H_ones,cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(out_folder,'mask2',name[0]),cv2.cvtColor(warp2_H_ones,cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(out_folder,'warp1',name[0]),cv2.cvtColor(warp1_H*255,cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(out_folder,'warp2',name[0]),cv2.cvtColor(warp2_H*255,cv2.COLOR_RGB2BGR))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='checkpoint/underwater.pth',help="restore checkpoint")
    parser.add_argument('--dataset', type=str, default='my0-20', help='dataset')
    # parser.add_argument('--savemat', type=str,  default='test.mat')
    
    parser.add_argument('--outpath', type=str,  default='../results/underwater')
    parser.add_argument('--data_path', type=str,  default='example/underwater')
    parser.add_argument('--imgsize', type=int,  default=128)
    parser.add_argument('--device', type=str, default = 'cuda:0')
    parser.add_argument('--gauss_num', type=int, default=1, help="the number of Gaussian distributions")
    parser.add_argument('--sample_num', type=int, default=3, help="the number of sampling points in each Gaussian distribution")
    parser.add_argument('--init_sigma', type=int, default=32, help="the initial sigma of each Gaussian")
    parser.add_argument('--init_mu', type=int, nargs='+', default=[0, 16, 32, -16], help="the initial mu of each Gaussian distribution")
    parser.add_argument('--n_downsample', type=int, default=2, help="resolution of the disparity field (1/2^K)")
    
    parser.add_argument('--lev0', default=True, action='store_true', help='warp no')
    parser.add_argument('--lev1', default=False, action='store_true', help='warp once')
    parser.add_argument('--iters_lev0', type=int, default=6)
    parser.add_argument('--iters_lev1', type=int, default=0)

 
    
    args = parser.parse_args()
    device = args.device
    setup_seed(2022)
    
    model = RHWF(args)
    model_med = torch.load(args.model)['net']
    model.load_state_dict(model_med)

    model.to(device) 
    model.eval()
    
    net_filter = Filters()
    net_parameter = CNNPP(is_training = True)
    net_filter.load_state_dict(torch.load('enhance/snapshot/underwater_filter.pkl', map_location='cpu'))
    net_parameter.load_state_dict(torch.load('enhance/snapshot/underwater_para.pkl', map_location='cpu'))
    net_filter.to(device)
    net_parameter.to(device)
    net_filter.eval()
    net_parameter.eval()

    batchsz = 1
    args.batch_size = batchsz
    val_dataset = datasets.fetch_dataloader(args)
    
    if not os.path.isdir(os.path.join(args.outpath, 'warp1')):
        os.makedirs(os.path.join(args.outpath, 'warp1'))
    if not os.path.isdir(os.path.join(args.outpath, 'warp2')):
        os.makedirs(os.path.join(args.outpath, 'warp2'))
    if not os.path.isdir(os.path.join(args.outpath, 'mask1')):
        os.makedirs(os.path.join(args.outpath, 'mask1'))
    if not os.path.isdir(os.path.join(args.outpath, 'mask2')):
        os.makedirs(os.path.join(args.outpath, 'mask2'))

    evaluate_SNet(model, net_parameter, net_filter, val_dataset, device, batch_size=batchsz, args=args)
    
