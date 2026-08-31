# WCC4MS

[中文说明](README_zh-CN.md)

Official PyTorch implementation of **Wavelet-Driven Cross-Domain Consistency for
Mixed-Supervised 3D Tumor Segmentation**.

This repository contains the official WCC4MS model, KernelWave transform,
mixed-supervised training pipeline, evaluation protocol, and inference tools.

## What is implemented

- Differentiable, dependency-free, two-level 3D Haar decomposition and reconstruction.
- KernelWave smooth/sharp views by scaling all high-frequency subbands with
  `1 / delta` and `delta`; the paper setting is `delta = 4`.
- A shared-weight 3D U-Net evaluated on both KernelWave views.
- Mask-routed Dice supervision and box-routed auxiliary 3D detection supervision.
- Cross-view Bernoulli KL consistency for segmentation and detection outputs.
- A non-adversarial domain-classification regularizer.
- Expected 1:2 mask-to-box sampling, mixed batches, AMP, cosine scheduling, checkpointing,
  and two-GPU `torchrun` support.
- Candidate-centered training/evaluation, DSC and physical-spacing-aware HD95.

The official implementation is organized as follows.

| Paper component | Code |
|---|---|
| Eqs. (1-6), KernelWave | `src/wcc4ms/wavelet.py` |
| Dual-branch 3D U-Net and task heads | `src/wcc4ms/model.py` |
| Eqs. (7-11), joint objective | `src/wcc4ms/losses.py` |
| 96-cubed lesion patches and mixed sampling | `src/wcc4ms/data.py` |
| SGD, cosine schedule, 80 epochs | `configs/wcc4ms_unet.yaml` |

## Installation

Python 3.9+ and CUDA-capable PyTorch are recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

The paper used PyTorch 2.1.1 and two 24 GB RTX 4090 GPUs. The default model and
96-cubed batch size are memory intensive; reduce `batch_size` or `base_channels`
for smaller GPUs.

## Data manifest

The public datasets are not redistributed. Prepare one CSV row per lesion
candidate. Volumes may be `.npy`, `.npz`, `.nii`, or `.nii.gz`.

```csv
case_id,image,label_type,annotation,domain,spacing_z,spacing_y,spacing_x
lidc_0001,/data/lidc/image.npy,mask,/data/lidc/mask.npy,0,1.0,0.7,0.7
pn9_0001,/data/pn9/image.npy,box,"40,42,38,58,61,60",3,1.0,0.7,0.7
```

- `label_type=mask`: `annotation` is a binary mask with the same shape as the image.
- `label_type=box`: `annotation` is `z1,y1,x1,z2,y2,x2` in voxel coordinates, with
  exclusive upper corners. It may instead be a JSON file containing a six-value list
  or `{"box": [...]}`.
- `domain` is a zero-based dataset/domain ID smaller than `model.num_domains`.
- Spacing is optional and defaults to one. It is required for HD95 in millimeters.
- Relative paths are resolved against the manifest directory.
- NIfTI arrays are converted from nibabel's `(X,Y,Z)` order to `(Z,Y,X)`. NumPy arrays
  are assumed to already use `(Z,Y,X)`.

The dataset derives a box from each strong mask, centers a 96-cubed patch on the
lesion, and pads at image boundaries. For a fair comparison, split patients before
creating lesion rows. As in the paper, PN9 box samples should appear only in the
training manifest.

## Train

Edit the manifest paths and domain count in `configs/wcc4ms_unet.yaml`, then run:

```bash
wcc4ms-train --config configs/wcc4ms_unet.yaml
```

Two GPUs:

```bash
torchrun --standalone --nproc_per_node=2 \
  -m wcc4ms.train --config configs/wcc4ms_unet.yaml
```

Resume:

```bash
wcc4ms-train --config configs/wcc4ms_unet.yaml \
  --resume runs/wcc4ms_unet/last.pt
```

The run directory contains the resolved config, JSONL metrics, `last.pt`, `best.pt`,
and periodic checkpoints.

## Evaluate

Only mask rows contribute to DSC and HD95.

```bash
wcc4ms-evaluate \
  --config configs/wcc4ms_unet.yaml \
  --checkpoint runs/wcc4ms_unet/best.pt \
  --manifest /data/lidc/test.csv
```

The paper states that only the segmentation branch is used at inference. Therefore
the default is a single pass over the original candidate patch. `--view mean` is
provided as an optional smooth/sharp test-time ensemble and should not be used when
matching the default protocol.

## Predict one localized candidate

The method assumes a first-stage detector has already localized each lesion.

```bash
wcc4ms-predict \
  --config configs/wcc4ms_unet.yaml \
  --checkpoint runs/wcc4ms_unet/best.pt \
  --input /data/case.npy \
  --center 120 256 256 \
  --output prediction.npy \
  --restore-full-volume
```

Use `--box z1 y1 x1 z2 y2 x2` instead of `--center`, and add `--probability` to
save probabilities rather than a thresholded mask.

## Official experiment configuration

| Setting | Value |
|---|---:|
| Patch size | 96 x 96 x 96 |
| Haar decomposition level | 2 |
| Wavelet gain `delta` | 4 |
| Mask:box sampling | 1:2 in expectation |
| Batch size | 8 |
| Epochs | 80 |
| Optimizer | SGD |
| Learning rate / momentum / weight decay | 0.01 / 0.9 / 1e-4 |
| Scheduler | Cosine annealing |
| Loss weights `(Dice, detection, KL, domain)` | `(1, 1, 0.5, 0.1)` |

## Official implementation details

The released implementation uses the following settings:

1. **Backbone.** A five-resolution 3D U-Net with instance normalization and base
   width 16.
2. **Detection head.** The auxiliary head uses an FCOS-inspired bottleneck grid.
   The lesion center selects one positive cell; classification uses sigmoid focal
   loss with `gamma=1`, and regression uses `1 - IoU` on normalized 3D corners.
3. **View weights.** Smooth and sharp views share network weights, making Eq. (9)
   an input-view consistency objective and retaining one inference network.
4. **CT normalization.** CT intensities are clipped from `[-1000, 400]` HU and
   scaled to `[0,1]`. `zscore` and `none` remain available for controlled ablations.
5. **KL direction.** The default computes the directional KL written in Eq. (9).
   Set `symmetric_kl: true` for a symmetric variant.

For paper-table evaluation, use the official patient-level splits, annotation
conversion, preprocessing settings, and random seeds together with the default config.

## Tests

```bash
pytest
```

Tests cover odd-sized perfect Haar reconstruction, autograd, mixed-supervision routing,
3D box targets, the full forward graph, and backward propagation.

## Citation

## Please cite the paper when using this implementation:

## License

MIT. Dataset licenses and clinical-use restrictions remain the responsibility of users.
This research code is not a medical device.
