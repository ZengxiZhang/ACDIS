import time
import numpy as np
import math
import cv2
import torch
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

def AtmLight_tensor(im, dark):
    N, C, H, W = im.shape
    imsz = H * W
    numpx = max(imsz // 1000, 1)  # 使用整数除法
    
    A = torch.zeros((N, 3), device=im.device, dtype=im.dtype)  # 确保A的设备和数据类型与输入一致

    for i in range(N):  # 对每张图片进行迭代
        darkvec = dark[i].reshape(-1)
        imvec = im[i].permute(1, 2, 0).reshape(-1, 3)  # 重新排列并reshape为(imsz, 3)

        _, indices = torch.topk(darkvec, numpx)  # 获取最亮的numpx个像素的索引

        atmsum = imvec[indices].sum(dim=0)  # 累加这些像素的值

        A[i] = atmsum / numpx  # 计算大气光平均值

    return A

def DarkIcA(im, A):
    im3 = np.empty(im.shape, im.dtype)
    for ind in range(0, 3):
        if A[0, ind]<0.001:
            A[0, ind]=0.001
        im3[:, :, ind] = im[:, :, ind] / (A[0, ind])
    return DarkChannel(im3)

def DarkIcA_tensor(im, A):
    N, C, H, W = im.shape
    im3 = torch.empty_like(im)
    A = A.clamp(min=0.001)  # 确保A中的每个元素都不小于0.001

    for ind in range(3):  # 遍历每个颜色通道
        im3[:, ind, :, :] = im[:, ind, :, :] / A[:, ind].view(N, 1, 1)

    return DarkChannel_tensor(im3)

def DarkChannel(im):
    r, g, b = cv2.split(im)
    dc = cv2.min(cv2.min(r, g), b)
    return dc

def DarkChannel_tensor(im):
    # 假设im是一个形状为N, C, W, H的tensor
    if im.shape[1] != 3:
        raise ValueError("输入tensor的通道数必须为3")
    
    r = im[:, 0, :, :]
    g = im[:, 1, :, :]
    b = im[:, 2, :, :]
    
    dc = torch.min(torch.min(r, g), b)
    return dc