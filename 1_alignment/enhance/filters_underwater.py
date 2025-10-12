import numpy as np
import torch
import cv2
import torch
import torch.nn as nn
import math
import torch.nn.functional as F
import time
from enhance.util_filters import tanh_range,rgb2lum,lerp
class Filters(nn.Module):
    def __init__(self):
        super(Filters, self).__init__()
        self.DeWater = DeHazeFilter()
        self.WB = ImprovedWhiteBalanceFilter()
        self.Gamma = GammaFilter()
        self.Tone = ToneFilter()
        self.Contrast = ContrastFilter()
        self.Sharpen = UsmFilter()
    def forward(self, img, img_features=None, defog_A=None, IcA=None, specified_parameter=None, high_res=None):
        img = self.DeWater(img, img_features, defog_A, IcA, specified_parameter, high_res)
        img = self.WB(img, img_features, defog_A, IcA, specified_parameter, high_res)
        img = self.Gamma(img, img_features, defog_A, IcA, specified_parameter, high_res)
        img = self.Tone(img, img_features, defog_A, IcA, specified_parameter, high_res)
        img = self.Contrast(img, img_features, defog_A, IcA, specified_parameter, high_res)
        img = self.Sharpen(img, img_features, defog_A, IcA, specified_parameter, high_res)
        return img
        

class DeHazeFilter(nn.Module):#Defog_param is in [Defog_range]
    def __init__(self):
        super(DeHazeFilter, self).__init__()
        # Filter.__init__(self, net, cfg)
        self.short_name = 'DF'
        self.begin_filter_parameter = 0
        self.num_filter_parameters = 1
    def extract_parameters(self, features):
        return features[:, 0:1], features[:, 0:1]
    def filter_param_regressor(self, features):
        return tanh_range(0.1, 1.0)(features)

    def process(self, img, param, defog_A, IcA):
        tx = 1 - param[:, :, None, None] * IcA
        tx_1 = tx.repeat(1, 3, 1, 1)
        return (img - defog_A[:, :, None, None]) / torch.clamp(tx_1, min=0.01) + defog_A[:, :, None, None]
    def forward(self, img, img_features=None, defog_A=None, IcA=None, specified_parameter=None, high_res=None):
        filter_features, mask_parameters = self.extract_parameters(img_features)
        filter_parameters = self.filter_param_regressor(filter_features)
        debug_info = {}
        low_res_output = self.process(img, filter_parameters, defog_A, IcA)
        return low_res_output
        
        

class ImprovedWhiteBalanceFilter(nn.Module):
    def __init__(self):
        super(ImprovedWhiteBalanceFilter, self).__init__()
        self.short_name = 'W'
        self.channels = 3
    def extract_parameters(self, features):
        return features[:, 1:4], features[:, 1:4]
    def filter_param_regressor(self, features):
        log_wb_range = 0.5
        mask = torch.from_numpy(np.array(((0, 1, 1)), dtype=np.float32).reshape(1, 3))
        features=features*mask.to(features.device)
        features = features
        color_scaling = torch.exp(tanh_range(-log_wb_range, log_wb_range)(features))
   
        color_scaling = color_scaling*1.0 / ( 
            1e-5 + 0.27 * color_scaling[:, 0] + 0.67 * color_scaling[:, 1] + 
            0.06 * color_scaling[:, 2])[:, None]
        return color_scaling

    def process(self, img, param):
        return img * param[:, :, None, None]
    def forward(self, img, img_features=None, defog_A=None, IcA=None, specified_parameter=None, high_res=None):
        filter_features, mask_parameters = self.extract_parameters(img_features)
        filter_parameters = self.filter_param_regressor(filter_features)
        if high_res is not None:
            pass
        low_res_output = self.process(img, filter_parameters)
        return low_res_output

class GammaFilter(nn.Module):  #gamma_param is in [-gamma_range, gamma_range]

    def __init__(self):
        super(GammaFilter, self).__init__()
        self.short_name = 'G'
        self.gamma_range=3
    def extract_parameters(self, features):
        return features[:, 4:5], features[:, 4:5]
    def filter_param_regressor(self, features):
        log_gamma_range = np.log(self.gamma_range)
        return torch.exp(tanh_range(-log_gamma_range, log_gamma_range)(features))

    def process(self, img, param):
        param_1 = param.repeat(1, 3)
        return torch.pow(torch.clamp(img, min=0.0001), param_1[:, :, None, None])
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
        return features[:, 5:13], features[:, 5:13]

    def filter_param_regressor(self, features):
        tone_curve = torch.reshape(
            features, shape=(-1, 1, self.curve_steps))[:, :, None, None]
        tone_curve = tanh_range(*self.tone_curve_range)(tone_curve)
        return tone_curve

    def process(self, img, param):

        tone_curve = param
        tone_curve_sum = torch.sum(tone_curve, dim=4) + 1e-30
        total_image = img * 0
        for i in range(self.curve_steps):
            total_image += torch.clamp(img - 1.0 * i / self.curve_steps, 0, 1.0 / self.curve_steps) \
                        * param[:, :, :, :, i]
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
        return features[:, 13:14], features[:, 13:14]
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
        low_res_output=low_res_output/torch.max(low_res_output)
        return low_res_output



class UsmFilter(nn.Module):#Usm_param is in [Defog_range]
    def __init__(self):
        super(UsmFilter, self).__init__()
        self.short_name = 'UF'
        self.usm_range=(0.0, 5)
        self.num_filter_parameters = 1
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
        return features[:, 14:], features[:, 14:]
    def process(self, img, param):
        kernel_i = self.make_gaussian_2d_kernel(5)
        kernel_i = torch.tile(kernel_i[None, None, :, :], [1, 1, 1, 1]).double()
        kernel_i = kernel_i.to(img.device)
        pad_w = (25 - 1) // 2
        padded = F.pad(img, (pad_w, pad_w, pad_w, pad_w), mode='reflect')
        outputs = []
        for channel_idx in range(3):
            data_c = padded[:, channel_idx:(channel_idx + 1), :, :]
            data_c = F.conv2d(data_c, kernel_i, stride=1, padding=0)
            outputs.append(data_c)
        output = torch.cat(outputs, axis=1)
        img_out = (img - output) * param[:, : , None, None] + img

        return img_out
    def forward(self, img, img_features=None, defog_A=None, IcA=None, specified_parameter=None, high_res=None):
        filter_features, mask_parameters = self.extract_parameters(img_features)
        filter_parameters = self.filter_param_regressor(filter_features)
        if high_res is not None:
            pass
        low_res_output = self.process(img, filter_parameters)
        return low_res_output