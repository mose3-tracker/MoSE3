<div align="center">
<h1>MoSE3: Learning World-Space SE(3) at Every Pixel</h1>
<h3>NeurIPS 2026 (Spotlight)</h3>

<a href="https://arxiv.org/abs/2610.03716"><img src="https://img.shields.io/badge/Paper-MoSE3-b31b1b" height="20" alt="Paper"></a>
<a href="https://mose3-tracker.github.io/"><img src="https://img.shields.io/badge/Project-Website-green" height="20" alt="Project Page"></a>
<a href="https://huggingface.co/mose3-tracker/MoSE3"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-blue" height="20" alt="Model"></a>
<a href="https://huggingface.co/datasets/mose3-tracker/Art-Kubric"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-blue" height="20" alt="Dataset"></a>

[Jiahuan Cheng](https://joannaccjh.github.io/)\*, [Zhiyi Li](https://sky-lzy.github.io/)\*, [Tian Xia](https://tianx-ia.github.io/)\*, [Ruojin Cai](https://ruojincai.github.io/), [Yilun Du](https://yilundu.github.io/), [Qianqian Wang](https://qianqianwang68.github.io/)

\* Equal contribution
</div>

# MoSE3 Training

This branch trains MoSE3 from pretrained [π³](https://github.com/yyfz/Pi3) weights with the losses of the paper.
To run MoSE3 on your own videos, see the [main branch](https://github.com/mose3-tracker/MoSE3).

## Installation

```bash
git clone -b training https://github.com/mose3-tracker/MoSE3.git
cd MoSE3
```

Set up the conda environment and PyTorch as in the main branch's
[Installation](https://github.com/mose3-tracker/MoSE3#installation). Then, in the same environment, install the
training dependencies:

```bash
pip install torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements_train.txt
```

## Data

Download [Kubric](https://huggingface.co/datasets/facebook/CoTracker3_Kubric) (CoTracker3 release),
[Art-Kubric](https://huggingface.co/datasets/mose3-tracker/Art-Kubric),
[Syn4D](https://huggingface.co/datasets/Syn4D/Syn4D), [SynthVerse](https://github.com/weiguangzhao/SynthVerse),
[PointOdyssey](https://pointodyssey.com) and [Dynamic Replica](https://github.com/facebookresearch/dynamic_stereo)
into `data/`:

```
data/
  kubric/
  art_kubric/
  syn4d/
  synthverse/
  point_odyssey/
  dynamic_replica/
```

## Training

Training logs to Weights & Biases, so run `wandb login` first. To turn this off, add `log.use_wandb=false` to the
command in the script.

```bash
bash training/train.sh
```

- This trains on one node with 4 GPUs at a learning rate of 5e-5 and writes to `outputs/mose3/`.
- Edit the script to change the GPU count, run name or data folder.
- The code is only tested with one clip (16–24 frames) per GPU, so the batch size is the number of GPUs.

On several nodes, submit `sbatch training/train_multi.sh` from the repository root (16 nodes x 4 GPUs,
learning rate 8e-5). Edit its `#SBATCH` lines for your cluster.

## Changes from the paper model

For more stable training, the track decoder uses a residual AdaLN gate and QK-norm (`model.track_qk_norm`).

## Running a trained model

This branch's `inference.py` also takes a training checkpoint, one of the `checkpoint_N` folders in
`outputs/<name>/ckpts/`. The other options are as in the main branch's [Run](https://github.com/mose3-tracker/MoSE3#run):

```bash
python inference.py --ckpt /path/to/checkpoint_N --video examples/spin.mp4 --num_frames 40
```

## Citation

```bibtex
@inproceedings{cheng2026mose3,
  title     = {{MoSE3}: Learning World-Space {SE(3)} at Every Pixel},
  author    = {Cheng, Jiahuan and Li, Zhiyi and Xia, Tian and
               Cai, Ruojin and Du, Yilun and Wang, Qianqian},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## License

The code is released under the BSD 3-Clause license, except for a few third-party files that keep
their own licenses (some non-commercial), listed in [LICENSE](LICENSE). The model weights include
π³'s weights and are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
