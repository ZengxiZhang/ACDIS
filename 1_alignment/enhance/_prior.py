import time
import numpy as np
import math
import cv2
def AtmLight(im, dark):
    [h, w] = im.shape[:2]
    imsz = h * w
    numpx = int(max(math.floor(imsz / 1000), 1))
    darkvec = dark.reshape(imsz, 1)
    imvec = im.reshape(imsz, 3)

    indices = darkvec.argsort(0)
    indices = indices[(imsz - numpx):imsz]

    atmsum = np.zeros([1, 3])
    for ind in range(1, numpx):
        atmsum = atmsum + imvec[indices[ind]]

    A = atmsum / numpx
    return A

def DarkIcA(im, A):
    im3 = np.empty(im.shape, im.dtype)
    for ind in range(0, 3):
        if A[0, ind]<0.001:
            A[0, ind]=0.001
        im3[:, :, ind] = im[:, :, ind] / (A[0, ind])
    return DarkChannel(im3)

def DarkChannel(im):
    r, g, b = cv2.split(im)
    dc = cv2.min(cv2.min(r, g), b)
    return dc

def DarkChannelNCHW(im):
    # 假设im是一个形状为N, C, W, H的tensor
    # 首先检查通道数C是否为3（RGB）
    if im.shape[1] != 3:
        raise ValueError("输入tensor的通道数必须为3")
    
    # 提取R, G, B通道
    r = im[:, 0, :, :]
    g = im[:, 1, :, :]
    b = im[:, 2, :, :]
    
    # 计算暗通道
    dc = torch.min(torch.min(r, g), b)
    
    # 返回形状为N, W, H的暗通道tensor
    return dc