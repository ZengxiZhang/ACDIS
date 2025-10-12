# Image Stitching in Adverse Condition: A Bidirectional-Consistency Learning Framework and Benchmark

 **[NeurIPS, 2025]** “Image Stitching in Adverse Condition: A Bidirectional-Consistency Learning Framework and Benchmark”. Zengxi Zhang, Junchen Ge, Zhiying Jiang, Miao Zhang, Jinyuan Liu*.

## Overview
![Abstract](visualize/structure.png)
## Updates

[2025-09-05] The proposed RIVIR dataset is available
[2025-09-07] The testing code for RIVIR is available


## Clone the Repository

```
git clone https://github.com/ZengxiZhang/ACDIS.git
cd ./ACDIS
```

## Environment Setup

The demo has been tested on CUDA version of 12.1.

```
cd ./ACDIS
conda create -n acdis python==3.9
conda activate acdis
sh install.sh
```

## Parameters Download

Download the pre-trained enhancement model and put it in 1_alignment/enhancement/snapshot/:
  - [Google Drive](https://drive.google.com/file/d/1_eW4rjm_xaOn6AcnTdgTkZ1lghXk37mE/view?usp=sharing)
  - [Baidu Yun](https://pan.baidu.com/s/19X47apO4wgS9Biy1NGm2VA?pwd=d782)

Download the pre-trained alignment model and put it in 1_alignment/snapshot/:
  - [Google Drive](https://drive.google.com/file/d/1awDztH70PLSgkx61fgCJnvheqR117xxS/view?usp=sharing)
  - [Baidu Yun](https://pan.baidu.com/s/1LSkufaRiWqDXY6b1yhpmJA?pwd=ng2l)

Download the pre-trained composition model and put it in 2_composition/model/:
  - [Google Drive](https://drive.google.com/file/d/1pCvir2n30Hq4nbPZXnp63UxYXt_1E5rT/view?usp=sharing)
  - [Baidu Yun](https://pan.baidu.com/s/10VFKJupPe8tJzRRpS1TW0Q?pwd=3ofb)


## Quick Test

take haze environment for example:
```
cd 1_alignmnent
python inference_haze.py
cd ../2_composition
python inference.py
```

## Dataset (ASIS dataset)
![Abstract](visualize/dataset.png)
we released an Adverse Scene Image Stitching Dataset~(ASIS) that integrates in low light, haze and underwater environments. A visual representation of the dataset is shown in (c) of above figure. ASIS contains 2,250 pairs of images, including 750 images each of low-light, underwater, and haze environments, covering 17 scenes such as caves, wrecks and fields. 

It is worth mentioning that some of the sources of these data come from the Internet and some come from independent photography. The captured images are far from planar structures, which ensures the disparity diversity of the proposed ASIS dataset.

![Abstract](visualize/dataset_generation.png)
We further generate the homography reference of ASIS, the generation process is shown in above figure. (The reference document contains the offset of the endpoint)
## Dataset Download
  - [Google Drive](https://drive.google.com/file/d/1YUhftGg9xip5Ff7qxtSo30fdnANXos1j/view?usp=sharing)
  - [Baidu Yun](https://pan.baidu.com/s/1pzxIGRQI9vA4DZH8aXzZAw?pwd=6a1d)
## Citation
If you find our work useful in your research, please cite our paper:
```
@article{zhang2026acdis,
  title={Image Stitching in Adverse Condition: A Bidirectional-Consistency Learning Framework and Benchmark},
  author={Zhang, Zengxi and Ge, JunChen and Jiang, Zhiying and Ma, Long and Liu, Jinyuan and Fan, Xin and Liu, Risheng},
  journal={Advances in Neural Information Processing Systems},
  year={2025},
}

```