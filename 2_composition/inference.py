# coding: utf-8
import argparse
import torch
from torch.utils.data import DataLoader
from network import build_model, Network
from dataset import *
import os
import numpy as np
import cv2


MODEL_DIR='model'
def test(args):

    os.environ['CUDA_DEVICES_ORDER'] = "PCI_BUS_ID"

    # dataset
    test_data = TestDataset(data_path=args.test_path)
    test_loader = DataLoader(dataset=test_data, batch_size=args.batch_size, num_workers=1, shuffle=False, drop_last=False)

    # define the network
    net = Network()
    net = net.to(args.gpu)


    model_path = 'model/epoch100_model.pth'
    checkpoint = torch.load(model_path, map_location='cpu')
    net.load_state_dict(checkpoint['model'])
    print('load model from {}!'.format(model_path))


    path_final_composition = os.path.join(args.test_path+ '/stitched_result')
    if not os.path.exists(path_final_composition):
        os.makedirs(path_final_composition)



    print("##################start testing#######################")
    net.eval()
    for i, batch_value in enumerate(test_loader):
        start = time.time()
        warp1_tensor = batch_value[0].float()
        warp2_tensor = batch_value[1].float()
        mask1_tensor = batch_value[2].float()
        mask2_tensor = batch_value[3].float()
        name = batch_value[4][0]
        width = int(batch_value[5])
        height = int(batch_value[6])

        warp1_tensor = warp1_tensor.to(args.gpu)
        warp2_tensor = warp2_tensor.to(args.gpu)
        mask1_tensor = mask1_tensor.to(args.gpu)
        mask2_tensor = mask2_tensor.to(args.gpu)


        with torch.no_grad():
            batch_out = build_model(net, warp1_tensor, warp2_tensor, mask1_tensor, mask2_tensor)

        stitched_image = batch_out['stitched_image']

        stitched_image = ((stitched_image[0]+1)*127.5).cpu().detach().numpy().transpose(1,2,0)
        stitched_image=cv2.resize(stitched_image,(width,height))

        path = os.path.join(path_final_composition, name)
        cv2.imwrite(path, stitched_image)
    
        print(path)

        print(time.time()-start)
        print('i = {}'.format( i+1))



if __name__=="__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument('--gpu', type=str, default = 'cuda:0')
    parser.add_argument('--batch_size', type=int, default = 1)
    parser.add_argument('--test_path', type=str, default = '../results/haze')

    print('<==================== Loading data ===================>\n')

    args = parser.parse_args()
    print(args)

    test(args)