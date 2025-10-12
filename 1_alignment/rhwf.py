import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchgeometry as tgm
import scipy.io as io
from enhance import *
from utils import *
from encoder import RHWF_Encoder
from decoder import GMA_update
from ATT.attention_layer import Correlation, FocusFormer_Attention
import time
import cv2
import numpy as np
from prior import *
import os

class Get_Flow(nn.Module):
    def __init__(self, sz,test=False):
        super().__init__()
        self.test = test
        self.sz = sz

    def forward(self, four_point, a):
        four_point = four_point/ torch.Tensor([a]).cuda()

        four_point_org = torch.zeros((2, 2, 2)).cuda()

        four_point_org[:, 0, 0] = torch.Tensor([0, 0])
        four_point_org[:, 0, 1] = torch.Tensor([self.sz[3]-1, 0])
        four_point_org[:, 1, 0] = torch.Tensor([0, self.sz[2]-1])
        four_point_org[:, 1, 1] = torch.Tensor([self.sz[3]-1, self.sz[2]-1])

        four_point_org = four_point_org.unsqueeze(0)
        four_point_org = four_point_org.repeat(self.sz[0], 1, 1, 1)

        four_point_new = four_point_org + four_point

        four_point_org = four_point_org.flatten(2).permute(0, 2, 1)
        four_point_new = four_point_new.flatten(2).permute(0, 2, 1)
        '''
            [[[  0. ,  0.  ],[127. ,  0.  ],[  0. , 127. ],[127. , 127.]]])
            [[[ 14.8, -69.5],[124.1, -39.2],[ 16.6, 133.8],[112.9, 110.8]]])
        '''
        H = tgm.get_perspective_transform(four_point_org, four_point_new)
        gridy, gridx = torch.meshgrid(torch.linspace(0, self.sz[3]-1, steps=self.sz[3]), torch.linspace(0, self.sz[2]-1, steps=self.sz[2]))
        points = torch.cat((gridx.flatten().unsqueeze(0), gridy.flatten().unsqueeze(0), torch.ones((1, self.sz[3] * self.sz[2]))),
                           dim=0).unsqueeze(0).repeat(self.sz[0], 1, 1).to(four_point.device)
        points_new = H.bmm(points)
        points_new = points_new / points_new[:, 2, :].unsqueeze(1)
        points_new = points_new[:, 0:2, :]
        flow = torch.cat((points_new[:, 0, :].reshape(self.sz[0], self.sz[3], self.sz[2]).unsqueeze(1),
                          points_new[:, 1, :].reshape(self.sz[0], self.sz[3], self.sz[2]).unsqueeze(1)), dim=1)
        if self.test:
            H_inv = tgm.get_perspective_transform(four_point_new, four_point_org)
            gridy, gridx = torch.meshgrid(torch.linspace(0, self.sz[3]-1, steps=self.sz[3]), torch.linspace(0, self.sz[2]-1, steps=self.sz[2]))
            points = torch.cat((gridx.flatten().unsqueeze(0), gridy.flatten().unsqueeze(0), torch.ones((1, self.sz[3] * self.sz[2]))),
                            dim=0).unsqueeze(0).repeat(self.sz[0], 1, 1).to(four_point.device)
            points_new = H_inv.bmm(points)
            points_new = points_new / points_new[:, 2, :].unsqueeze(1)
            points_new = points_new[:, 0:2, :]
            flow_inv = torch.cat((points_new[:, 0, :].reshape(self.sz[0], self.sz[3], self.sz[2]).unsqueeze(1),
                            points_new[:, 1, :].reshape(self.sz[0], self.sz[3], self.sz[2]).unsqueeze(1)), dim=1)
            pre_shift = torch.zeros((1,4,2))

            pre_shift[:,0,0] = flow_inv[0,0,0,0]
            pre_shift[:,0,1] = flow_inv[0,1,0,0]
            pre_shift[:,1,0] = flow_inv[0,0,0,127]-127
            pre_shift[:,1,1] = flow_inv[0,1,0,127]
            pre_shift[:,2,0] = flow_inv[0,0,127,0]
            pre_shift[:,2,1] = flow_inv[0,1,127,0]-127
            pre_shift[:,3,0] = flow_inv[0,0,127,127]-127
            pre_shift[:,3,1] = flow_inv[0,1,127,127]-127
            return flow,pre_shift
        return flow



class ParametersUpdater(nn.Module):
    def __init__(self, args):
        super(ParametersUpdater, self).__init__()
        self.args = args
        self.sigma0 = 0.5
        self.eps = 1e-3
        self.gamma1 = 1
        self.gamma2 = 1
        self.gamma3 = 1

    def forward(self, delta, mu_x, sigma_x, mu_y, sigma_y, w):
        delta_x = delta[:, :self.args.gauss_num, :, :]
        _, M, _, _ = delta_x.shape
        # feed forward gradients
        delta_sigma_x = 0.5 * (((1 - M * w) * sigma_x ** 2 - self.sigma0 ** 2 - delta_x ** 2) / (M * sigma_x ** 3) + w * sigma_x / (self.sigma0 ** 2))
        delta_mu_x = -0.5 * delta_x * (1 / (M * sigma_x ** 2) + w / (self.sigma0 ** 2))
        beta_x = 0.5 * (-1 / (M * w + self.eps) + torch.log(self.sigma0 * M * w / sigma_x + self.eps) + (sigma_x ** 2 + delta_x ** 2) / (2 * self.sigma0 ** 2) + 0.5)
        
        delta_y = delta[:, self.args.gauss_num:, :, :]
        delta_sigma_y = 0.5 * (((1 - M * w) * sigma_y ** 2 - self.sigma0 ** 2 - delta_y ** 2) / (M * sigma_y ** 3) + w * sigma_y / (self.sigma0 ** 2))
        delta_mu_y = -0.5 * delta_y * (1 / (M * sigma_y ** 2) + w / (self.sigma0 ** 2))
        beta_y = 0.5 * (-1 / (M * w + self.eps) + torch.log(self.sigma0 * M * w / sigma_y + self.eps) + (sigma_y ** 2 + delta_y ** 2) / (2 * self.sigma0 ** 2) + 0.5)
        
        delta_w = beta_x - torch.sum(beta_x, dim=1, keepdim=True) / M + beta_y - torch.sum(beta_y, dim=1, keepdim=True) / M

        # clip the gradients
        delta_sigma_x = torch.clip(delta_sigma_x * self.gamma1, min=-3, max=3)
        delta_mu_x = torch.clip(delta_mu_x * self.gamma2, min=-128, max=128)
        delta_sigma_y = torch.clip(delta_sigma_y * self.gamma1, min=-3, max=3)
        delta_mu_y = torch.clip(delta_mu_y * self.gamma2, min=-128, max=128)
        delta_w = torch.clip(delta_w * self.gamma3, min=-1 / (M * 4), max=1 / (M * 4))

        # update & clip the parameters
        sigma_x = torch.clip(sigma_x - delta_sigma_x, min=0.1, max=16)
        sigma_y = torch.clip(sigma_y - delta_sigma_y, min=0.1, max=16)
        mu_x = mu_x - delta_mu_x
        mu_y = mu_y - delta_mu_y
        w = torch.clip(w - delta_w, min=0, max=1)
        # normalize
        w = w / torch.sum(w, dim=1, keepdim=True)
        return mu_x, sigma_x, mu_y, sigma_y, w
    

class Initialize_Flow(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, img, b):
        N, C, H, W = img.shape
        coords0 = coords_grid(N, H//b, W//b).to(img.device)
        coords1 = coords_grid(N, H//b, W//b).to(img.device)
        return coords0, coords1
    

def enhance(img, atm, Ica, para, filter):
    low = img[:, :3]
    high = img[:, 3:]
    p = para((low+1)/2)
    raw1 = (low+1)/2
    dark1 = DarkChannel_tensor(raw1)
    atm = AtmLight_tensor(raw1, dark1)
    Ica = DarkIcA_tensor(raw1, atm).unsqueeze(1)
    low = low.type(torch.cuda.DoubleTensor)
    out_high = filter((low+1)/2, p, atm, Ica)
    out_high = out_high * 2 - 1
    img = torch.cat((out_high, high), 1)
    return img, p

class Paraconv(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.convp = nn.Sequential(
            nn.Conv2d(2*5*self.args.gauss_num + 2, 16, 3, padding=1), 
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 5*self.args.gauss_num, 3, padding=1)
        )
    def forward(self, pre_para, new_para, disp):
        inp = torch.concat((pre_para, new_para, disp), dim = 1)
        out = self.convp(inp)
        N = self.args.gauss_num
        mu_x = out[:, :N, :, :]
        sigma_x = out[:, N:2*N, :, :]
        mu_y = out[:, 2*N:3*N, :, :]
        sigma_y = out[:, 3*N:4*N, :, :]
        weight = out[:, 4*N:5*N, :, :]
        return mu_x, sigma_x, mu_y, sigma_y, weight
        
        
        
class RHWF(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.device = args.device
        self.args = args

        self.encoder = RHWF_Encoder(output_dim=96, norm_fn='instance')
        self.convc = nn.Sequential(
            nn.Conv2d(145*self.args.gauss_num*self.args.sample_num, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU()
        )
        self.flowhead = nn.Sequential(
            nn.Conv2d(128 + 2*self.args.gauss_num, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 4*args.gauss_num, 3, padding=1)
        )
        self.ParametersUpdater = ParametersUpdater(args)
        self.index = torch.range(-(self.args.sample_num // 2), (self.args.sample_num // 2)).to(device=self.device)
        self.Paraconv = Paraconv(args)
        
        if self.args.lev0:
            self.initialize_flow_4 = Initialize_Flow()
            self.transformer_0 = FocusFormer_Attention(96, 1, 96, 96)
            self.kernel_list_0 = [0, 9, 5, 3, 3, 3] #此处0表示GM全局
            self.pad_list_0    = [0, 4, 2, 1, 1, 1]
            self.kernel_0 = 17
            self.pad_0 = 8
            self.update_block_4 = GMA_update(self.args, 32)

        
    def forward(self, image1, image2, atm1, atm2, Ica1, Ica2, para_net, filter_net, iters_lev0 = 0, iters_lev1= 0, test_mode=False):
        imgs = []
        imgs_en = []
        image1 = 2 * (image1[:, :3] / 255.0) - 1.0 #img shape[4, 6, 128, 128]包含着增强前和真值
        image2 = 2 * (image2[:, :3] / 255.0) - 1.0
        image1 = image1.contiguous()
        image2 = image2.contiguous()
        image2_org = image2
        image1_org = image1
        
        #save_img(torchvision.utils.make_grid((image1+1)/2*255), os.path.join('./watch', 'imag1.bmp'))
        images_concat = image1
        imgs.append(image1)
        image1, para1 = enhance(image1, atm1, Ica1, para_net, filter_net)
        #save_img(torchvision.utils.make_grid((image1+1)/2*255), os.path.join('./watch', 'imag1_enhance.bmp'))
        images_enhanced_concat = image1
        imgs_en.append(image1)
        fmap1_32, fmap1_64 = self.encoder(image1) # [B, 96, 32, 32]
        sz = fmap1_32.shape
        self.get_flow_now_4 = Get_Flow(sz)
        four_point_predictions = []
        final_disp_list = []

        if self.args.lev0:
            coords0, coords1 = self.initialize_flow_4(image1, 4)
            N, _, H, W = fmap1_32.shape
            mu_x = torch.zeros(N, self.args.gauss_num, 2, 2).to(fmap1_32.device)
            mu_y = torch.zeros(N, self.args.gauss_num, 2, 2).to(fmap1_32.device)
            sigma_x = torch.ones(N, self.args.gauss_num, 2, 2).to(
                    fmap1_32.device) * self.args.init_sigma / (
                                2 ** self.args.n_downsample)
            sigma_y = torch.ones(N, self.args.gauss_num, 2, 2).to(
                    fmap1_32.device) * self.args.init_sigma / (
                                2 ** self.args.n_downsample)
            weight = torch.ones(N, self.args.gauss_num, 2, 2).to(fmap1_32.device) / self.args.gauss_num
            
            for itr in range(iters_lev0):
                mu_x = mu_x.detach()
                mu_y = mu_y.detach()
                sigma_x = sigma_x.detach()
                sigma_y = sigma_y.detach()
                weight = weight.detach()
                corr_list = []
                for Snum in range(self.args.sample_num):
                    disp_x = mu_x + sigma_x * self.index[Snum]
                    disp_y = mu_y + sigma_y * self.index[Snum]
                    disp = torch.cat((disp_x, disp_y), dim=1)
                    flow = self.get_flow_now_4(disp, 4) - coords0.detach()
                    disp_med = F.upsample_bilinear(flow, None, [4, 4]) * 4              
                    disp_med = disp_med.detach()       
                    image2_warp = warp(image2_org, disp_med, self.device)
                    
                    if(self.index[Snum]==0 and test_mode): 
                        images_concat = torch.concat((images_concat, image2_warp), dim = 3)
                        imgs.append(image2_warp)
                    image2_warp, _ = enhance(image2_warp, atm2, Ica2, para_net, filter_net)
                    #save_img(torchvision.utils.make_grid((image2_warp+1)/2*255), os.path.join('./watch', 'enhanced_warp.bmp'))
                    
                    if(self.index[Snum]==0 and test_mode): 
                        images_enhanced_concat = torch.concat((images_enhanced_concat, image2_warp), dim = 3)
                        imgs_en.append(image2_warp)
                    fmap2_32_warp, _  = self.encoder(image2_warp)
                    fmap2_32 = fmap2_32_warp.float()   
                    
                    if itr < 6:
                        fmap1, fmap2 = self.transformer_0(fmap1_32, fmap2_32, self.kernel_list_0[itr], self.pad_list_0[itr])
                    else:
                        fmap1, fmap2 = self.transformer_0(fmap1_32, fmap2_32, 3, 1)
                    corr = F.relu(Correlation.apply(fmap1.contiguous(), fmap2.contiguous(), self.kernel_0, self.pad_0)) 
                    b, h, w, _ = corr.shape
                    corr_1 = F.avg_pool2d(corr.view(b, h*w, self.kernel_0, self.kernel_0), 2).view(b, h, w, 64).permute(0, 3, 1, 2)
                    corr_2 = corr.view(b, h*w, self.kernel_0, self.kernel_0)
                    corr_2 = corr_2[:,:,4:13,4:13].contiguous().view(b, h, w, 81).permute(0, 3, 1, 2)                                                  
                    corr = torch.cat([corr_1, corr_2], dim=1)
                    corr_list.append(corr)
                
                corr = torch.cat(corr_list, dim=1)
                corr = self.convc(corr) 
                inp = torch.concat((corr, flow), dim = 1)
                new_flow = self.flowhead(inp)
                delta_four_point = self.update_block_4(new_flow)
                mu_x, sigma_x, mu_y, sigma_y, weight = self.ParametersUpdater(delta_four_point, mu_x, sigma_x, mu_y, sigma_y, weight)
                # pre_para = torch.cat((mu_x, sigma_x, mu_y, sigma_y, weight), dim = 1)
                # new_para = torch.cat((mu_x_new, sigma_x_new, mu_y_new, sigma_y_new, weight_new), dim = 1)
                # mu_x, sigma_x, mu_y, sigma_y, weight = self.Paraconv(pre_para, new_para, delta_four_point)
                four_point_disp = torch.concat((mu_x, mu_y), dim = 1)
                four_point_predictions.append(four_point_disp)
        if test_mode:
            flow = self.get_flow_now_4(four_point_disp, 4) - coords0.detach()
            disp_med = F.upsample_bilinear(flow, None, [4, 4]) * 4              
            disp_med = disp_med.detach()
            
            image2_warp = warp(image2_org, disp_med, self.device)
            images_concat = torch.concat((images_concat, image2_warp), dim = 3)
            imgs.append(image2_warp)
            final = torch.concat((image1[:,0:1]*1.0, image2_warp[:,1:2]*1.0,(image1*1.0+image2_warp*1.0)[:,2:3]/2.),1)
            images_concat = torch.concat((images_concat, final), dim = 3)
            
            image2_warp, para2 = enhance(image2_warp, atm2, Ica2, para_net, filter_net)
            images_enhanced_concat = torch.concat((images_enhanced_concat, image2_warp), dim = 3)
            imgs_en.append(image2_warp)
            final = torch.concat((image1[:,0:1]*1.0, image2_warp[:,1:2]*1.0,(image1*1.0+image2_warp*1.0)[:,2:3]/2.),1)
            images_enhanced_concat = torch.concat((images_enhanced_concat, final), dim = 3)
            
            images_concat = (images_concat+1)/2*255
            images_enhanced_concat = (images_enhanced_concat+1)/2*255
        if test_mode:
            return four_point_disp, images_enhanced_concat, images_concat, imgs_en, imgs
        return four_point_predictions, final_disp_list



