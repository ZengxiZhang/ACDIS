'''---------------------------------------------------------------------------
IFCNN: A General Image Fusion Framework Based on Convolutional Neural Network
----------------------------------------------------------------------------'''
import torch
import time
import math
import numpy as np
import cv2
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.transforms import Compose, CenterCrop, ToTensor, Resize
resize=Resize((256,256))
class CNNPP(torch.nn.Module):
    def __init__(self,is_training=False):
        super().__init__()
        self.conv1 = torch.nn.Sequential(nn.Conv2d(in_channels = 3, out_channels = 16, kernel_size=3, stride=2,padding=1),
                                        nn.LeakyReLU(True))
        self.conv2 = torch.nn.Sequential(nn.Conv2d(in_channels = 16, out_channels = 32, kernel_size=3, stride=2,padding=1),
                                        nn.LeakyReLU(True))
        self.conv3 = torch.nn.Sequential(nn.Conv2d(in_channels = 32, out_channels = 32, kernel_size=3, stride=2,padding=1),
                                        nn.LeakyReLU(True))
        self.conv4 = torch.nn.Sequential(nn.Conv2d(in_channels = 32, out_channels = 32, kernel_size=3, stride=2,padding=1),
                                        nn.LeakyReLU(True))
        self.conv5 = torch.nn.Sequential(nn.Conv2d(in_channels = 32, out_channels = 32, kernel_size=3, stride=2,padding=1),
                                        nn.LeakyReLU(True))

        self.filter = torch.nn.Sequential(torch.nn.Linear(in_features = 2048, out_features = 128),
                                            nn.LeakyReLU(True),
                                            nn.Dropout(p = 0.1),
                                            torch.nn.Linear(in_features = 128, out_features = 15))


    def forward(self, x):
        x = self.conv1(resize(x))
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = x.view(x.shape[0],-1)
        x = self.filter(x)
        return x

class CNNPP_lowlight(torch.nn.Module):
    def __init__(self,is_training = False):
        super().__init__()
        self.conv1 = torch.nn.Sequential(nn.Conv2d(in_channels = 3, out_channels = 16, kernel_size=3, stride=2,padding=1),
                                         nn.LeakyReLU(True))
        self.conv2 = torch.nn.Sequential(nn.Conv2d(in_channels = 16, out_channels = 32, kernel_size=3, stride=2,padding=1),
                                         nn.LeakyReLU(True))
        self.conv3 = torch.nn.Sequential(nn.Conv2d(in_channels = 32, out_channels = 32, kernel_size=3, stride=2,padding=1),
                                         nn.LeakyReLU(True))
        self.conv4 = torch.nn.Sequential(nn.Conv2d(in_channels = 32, out_channels = 32, kernel_size=3, stride=2,padding=1),
                                         nn.LeakyReLU(True))
        self.conv5 = torch.nn.Sequential(nn.Conv2d(in_channels = 32, out_channels = 32, kernel_size=3, stride=2,padding=1),
                                         nn.LeakyReLU(True))

        self.filter = torch.nn.Sequential(torch.nn.Linear(in_features = 2048, out_features = 64),
                                            nn.LeakyReLU(True),
                                            nn.Dropout(p = 0.1),
                                            torch.nn.Linear(in_features = 64, out_features = 14))


    def forward(self, x):
        x=resize(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = x.view(x.shape[0],-1)
        x = self.filter(x)
        return x