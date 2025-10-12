import numpy as np
import torch
import cv2
import torch
import torch.nn as nn
import math
import torch.nn.functional as F
import time
# from util_filters import lrelu, rgb2lum, tanh_range, lerp
from enhance.util_filters import tanh_range,rgb2lum,lerp
# class DefogFilter(Filter):#Defog_param is in [Defog_range]
class Filters(nn.Module):#Defog_param is in [Defog_range]
    def __init__(self):
        super(Filters, self).__init__()
        # self.DeWater = DeHazeFilter()
        self.WB = ImprovedWhiteBalanceFilter()
        self.Gamma = GammaFilter()
        self.Tone = ToneFilter()
        self.Contrast = ContrastFilter()
        self.Sharpen = UsmFilter()
    def forward(self, img, img_features=None, defog_A=None, IcA=None, specified_parameter=None, high_res=None):
        # img = self.DeWater(img, img_features, defog_A, IcA, specified_parameter, high_res)
        # print(str(torch.max(img)), str(torch.min(img)))
        img = self.WB(img, img_features, defog_A, IcA, specified_parameter, high_res)
        # print(str(torch.max(img)), str(torch.min(img)))
        img = self.Gamma(img, img_features, defog_A, IcA, specified_parameter, high_res)
        # print(str(torch.max(img)), str(torch.min(img)))
        img = self.Tone(img, img_features, defog_A, IcA, specified_parameter, high_res)
        # print(str(torch.max(img)), str(torch.min(img)))
        img = self.Contrast(img, img_features, defog_A, IcA, specified_parameter, high_res)
        # print(str(torch.max(img)), str(torch.min(img)))
        img = self.Sharpen(img.double(), img_features, defog_A, IcA, specified_parameter, high_res)
        # time.sleep(1000)
        return img
        

     
        

class ImprovedWhiteBalanceFilter(nn.Module):
    def __init__(self):
        super(ImprovedWhiteBalanceFilter, self).__init__()
        # Filter.__init__(self, net, cfg)
        self.short_name = 'W'
        self.channels = 3
    def extract_parameters(self, features):
        # return features[:, self.get_begin_filter_parameter():(self.get_begin_filter_parameter() + self.get_num_filter_parameters())], \
        #    features[:, self.get_begin_filter_parameter():(self.get_begin_filter_parameter() + self.get_num_filter_parameters())]
        return features[:, 0:3], features[:, 0:3]
    def filter_param_regressor(self, features):
        log_wb_range = 0.5
        mask = torch.from_numpy(np.array(((0, 1, 1)), dtype=np.float32).reshape(1, 3))
        # print(features)
        # print(mask)
        # print(features)
        features = features * mask.to(features.device)
        # features = features
        # print(features)
        # print(features)
        # features = (features - torch.mean(features, dim=0, keepdim=True)) / torch.std(features, dim=0, keepdim=True)
        
        # print(features)
        color_scaling = torch.exp(tanh_range(-log_wb_range, log_wb_range)(features))
        # There will be no division by zero here unless the WB range lower bound is 0
        # normalize by luminance
        # color_scaling *= 1.0 / ( 1e-5 + 0.27 * color_scaling[:, 0] + 0.67 * color_scaling[:, 1] + 0.06 * color_scaling[:, 2])[:, None]
        color_scaling = color_scaling * 1.0 / ( 
            1e-5 + 0.27 * color_scaling[:, 0] + 0.67 * color_scaling[:, 1] + 
            0.06 * color_scaling[:, 2])[:, None]
        # print(color_scaling)
        # time.sleep(1000)\
        ################ gray world #####################
        # avg=torch.sum(features,dim=-1)
        # b_k = avg/features[:,2]
        # g_k = avg/features[:,1]
        # r_k = avg/features[:,0]
        # rgb_dot=torch.stack((r_k,g_k,b_k),-1)
        #################################################
        # print(rgb_dot.shape)
        # print("##############")
        # time.sleep(20)
        # return rgb_dot
        return color_scaling

    def process(self, img, param):
        return img * param[:, :, None, None]
    def forward(self, img, img_features=None, defog_A=None, IcA=None, specified_parameter=None, high_res=None):
        # assert (img_features is None) ^ (specified_parameter is None)
        filter_features, mask_parameters = self.extract_parameters(img_features)
        # print(filter_features)
        # time.sleep(1000)
        # print(str(torch.max(filter_features)), str(torch.min(filter_features)))
        filter_parameters = self.filter_param_regressor(filter_features)
        if high_res is not None:
            pass
        # print(str(torch.max(img)), str(torch.min(img)))
        # print(str(torch.max(filter_parameters)), str(torch.min(filter_parameters)))
        low_res_output = self.process(img, filter_parameters)
        # return low_res_output, filter_parameters
        return low_res_output

class GammaFilter(nn.Module):  #gamma_param is in [-gamma_range, gamma_range]

    def __init__(self):
        super(GammaFilter, self).__init__()
        # Filter.__init__(self, net, cfg)
        self.short_name = 'G'
        self.gamma_range=3
    def extract_parameters(self, features):
        return features[:, 3:4], features[:, 3:4]
    def filter_param_regressor(self, features):
        log_gamma_range = np.log(self.gamma_range)
        return torch.exp(tanh_range(-log_gamma_range, log_gamma_range)(features))

    def process(self, img, param):
        # param_1 = tf.tile(param, [1, 3])
        param_1 = param.repeat(1, 3)
        # torch.clamp(img, min=0.0001)s
        return torch.pow(torch.clamp(img, min=0.0001), param_1[:, :, None, None])
        # return img
    def forward(self, img, img_features=None, defog_A=None, IcA=None, specified_parameter=None, high_res=None):
        filter_features, mask_parameters = self.extract_parameters(img_features)
        filter_parameters = self.filter_param_regressor(filter_features)
        if high_res is not None:
            pass
        low_res_output = self.process(img, filter_parameters)
        return low_res_output

class ToneFilter(nn.Module):

    def __init__(self):
        super(ToneFilter, self).__init__()        
        self.curve_steps = 8
        self.short_name = 'T'
        self.tone_curve_range=(0.5, 2)

    def extract_parameters(self, features):
        return features[:, 4:12], features[:, 4:12]

    def filter_param_regressor(self, features):
        tone_curve = torch.reshape(
            features, shape=(-1, 1, self.curve_steps))[:, :, None, None]
        tone_curve = tanh_range(*self.tone_curve_range)(tone_curve)
        return tone_curve

    def process(self, img, param):
        # img = tf.minimum(img, 1.0)
        # param = tf.constant([[0.52, 0.53, 0.55, 1.9, 1.8, 1.7, 0.7, 0.6], [0.52, 0.53, 0.55, 1.9, 1.8, 1.7, 0.7, 0.6],
        #                       [0.52, 0.53, 0.55, 1.9, 1.8, 1.7, 0.7, 0.6], [0.52, 0.53, 0.55, 1.9, 1.8, 1.7, 0.7, 0.6],
        #                       [0.52, 0.53, 0.55, 1.9, 1.8, 1.7, 0.7, 0.6], [0.52, 0.53, 0.55, 1.9, 1.8, 1.7, 0.7, 0.6]])
        # param = tf.constant([[0.52, 0.53, 0.55, 1.9, 1.8, 1.7, 0.7, 0.6]])
        # param = tf.reshape(
        #     param, shape=(-1, 1, self.cfg.curve_steps))[:, None, None, :]

        tone_curve = param
        # tone_curve_sum = tf.reduce_sum(tone_curve, axis=4) + 1e-30
        tone_curve_sum = torch.sum(tone_curve, dim=4) + 1e-30
        total_image = img * 0
        for i in range(self.curve_steps):
            # total_image += tf.clip_by_value(img - 1.0 * i / self.cfg.curve_steps, 0, 1.0 / self.cfg.curve_steps) \
            #                 * param[:, :, :, :, i]
            total_image += torch.clamp(img - 1.0 * i / self.curve_steps, 0, 1.0 / self.curve_steps) \
                        * param[:, :, :, :, i]
        # p_cons = [0.52, 0.53, 0.55, 1.9, 1.8, 1.7, 0.7, 0.6]
        # for i in range(self.cfg.curve_steps):
        #   total_image += tf.clip_by_value(img - 1.0 * i / self.cfg.curve_steps, 0, 1.0 / self.cfg.curve_steps) \
        #                  * p_cons[i]
        # print(tone_curve_sum.shape)
        total_image *= self.curve_steps / tone_curve_sum
        img = total_image
        return img
    def forward(self, img, img_features=None, defog_A=None, IcA=None, specified_parameter=None, high_res=None):
        filter_features, mask_parameters = self.extract_parameters(img_features)
        filter_parameters = self.filter_param_regressor(filter_features)
        if high_res is not None:
            pass
        low_res_output = self.process(img, filter_parameters)
        return low_res_output


class ContrastFilter(nn.Module):

    def __init__(self):
        super(ContrastFilter, self).__init__()    
        self.short_name = 'Ct'
        self.num_filter_parameters = 1
    def extract_parameters(self, features):
        return features[:, 12:13], features[:, 12:13]
    def filter_param_regressor(self, features):
        return torch.tanh(features)

    def process(self, img, param):
        luminance = torch.clamp(rgb2lum(img), 0.0, 1.0)
        contrast_lum = -torch.cos(math.pi * luminance) * 0.5 + 0.5
        contrast_image = img / (luminance + 1e-6) * contrast_lum
        return lerp(img, contrast_image, param[:, :, None, None])

    def forward(self, img, img_features = None, defog_A=None, IcA=None, specified_parameter=None, high_res=None):
        filter_features, mask_parameters = self.extract_parameters(img_features)
        filter_parameters = self.filter_param_regressor(filter_features)
        if high_res is not None:
            pass
        low_res_output = self.process(img, filter_parameters)
        # low_res_output = torch.clamp(low_res_output, 0.0, 1.0)
        low_res_output=low_res_output/torch.max(low_res_output)
        return low_res_output



class UsmFilter(nn.Module):#Usm_param is in [Defog_range]
    def __init__(self):
        super(UsmFilter, self).__init__()
        self.short_name = 'UF'
        self.usm_range=(0.0, 5)
        self.num_filter_parameters = 1
        # self.kernel_i=self.make_gaussian_2d_kernel(5)
        # self.kernel_i = torch.tile(self.kernel_i[None, None, :, :], [1, 1, 1, 1]).double()
    def make_gaussian_2d_kernel(self,sigma, dtype=torch.float32):
        radius = 12
        x = torch.arange(-radius, radius + 1)
        x = x.float()
        k = torch.exp(-0.5 * torch.square(x / sigma))
        k = k / torch.sum(k)
        return torch.unsqueeze(k, 1) * k
    def filter_param_regressor(self, features):
        return tanh_range(*self.usm_range)(features)

    def extract_parameters(self, features):
        # return features[:, self.get_begin_filter_parameter():(self.get_begin_filter_parameter() + self.get_num_filter_parameters())], \
        #    features[:, self.get_begin_filter_parameter():(self.get_begin_filter_parameter() + self.get_num_filter_parameters())]
        return features[:, 13:], features[:, 13:]
    def process(self, img, param):
        kernel_i = self.make_gaussian_2d_kernel(5)
        # kernel_i = torch.tile(kernel_i[None, None, :, :], [1, 1, 1, 1]).double()
        # kernel_i = torch.repeat(kernel_i[None, None, :, :], [1, 1, 1, 1]).double()
        kernel_i = kernel_i[None, None, :, :].repeat([1, 1, 1, 1]).double().to(img.device)
        # kernel_i = kernel_i.to(img.device)

        # kernel_i = make_gaussian_2d_kernel(5)
        # print('kernel_i.shape', kernel_i.shape)
        # kernel_i = torch.tile(kernel_i[:, :, None, None], [1, 1, 1, 1])
        # kernel_i = torch.tile(kernel_i[:, :, None, None], [1, 1, 1, 1])
        # kernel_i = torch.tile(kernel_i[None, None, :, :], [1, 1, 1, 1])
        # print(kernel_i.shape)
        # time.sleep(1000)
        pad_w = (25 - 1) // 2
        # padded = tf.pad(img, [[0, 0], [pad_w, pad_w], [pad_w, pad_w], [0, 0]], mode='REFLECT')
        # outputs = []
        # for channel_idx in range(3):
        #     data_c = padded[:, :, :, channel_idx:(channel_idx + 1)]
        #     data_c = tf.nn.conv2d(data_c, kernel_i, [1, 1, 1, 1], 'VALID')
        #     outputs.append(data_c)
        # padded = F.pad(img, (0, 0,0,0, pad_w, pad_w, pad_w, pad_w), mode='reflect')
        padded = F.pad(img, (pad_w, pad_w, pad_w, pad_w), mode='reflect')
        # print(img.shape)
        # print(padded.shape)
        # time.sleep(1000)
        outputs = []
        for channel_idx in range(3):
            data_c = padded[:, channel_idx:(channel_idx + 1), :, :]
            data_c = F.conv2d(data_c, kernel_i, stride=1, padding=0)
            outputs.append(data_c)

        # output = torch.cat(outputs, axis=3)
        output = torch.cat(outputs, axis=1)
        img_out = (img - output) * param[:, : , None, None] + img
        # img_out = (img - output) * 2.5 + img

        return img_out
    def forward(self, img, img_features=None, defog_A=None, IcA=None, specified_parameter=None, high_res=None):
        # assert (img_features is None) ^ (specified_parameter is None)
        filter_features, mask_parameters = self.extract_parameters(img_features)
        # print(filter_features.shape)
        filter_parameters = self.filter_param_regressor(filter_features)
        if high_res is not None:
            pass
        low_res_output = self.process(img, filter_parameters)
        # return low_res_output, filter_parameters
        return low_res_output