# Transfer of simulated mouse dLGN representations to a vision transformer

This directory implements the experiment in Figure 7 and reproduces Table 1. A vision transformer learns pairwise relationships among 1,900 geometric shapes from simulated mouse dLGN responses. We then compare that initialization with random initialization on three grayscale classification tasks.

## Reproduce the table on CPU

From this directory, run the following with Python 3.9 or later. This calculation uses only the standard library. It requires no training images, model weights or GPU.

```bash
python analyze.py
```

The input, [epochs.csv](reference/epochs.csv), contains 6,000 observed Top-1 accuracies in percent. The output should match [table1.csv](reference/table1.csv). The table below reports mean ± sample SD over 10 paired seeds. P values are adjusted within each metric.

| Dataset | Early nAULC, random | Early nAULC, dLGN | P | Peak Top-1, random | Peak Top-1, dLGN | P |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR-10 | 51.83 ± 0.58 | 53.56 ± 0.63 | 0.0059 | 68.02 ± 0.65 | 69.53 ± 0.63 | 0.0059 |
| MNIST | 96.38 ± 0.29 | 97.20 ± 0.22 | 0.0059 | 99.28 ± 0.04 | 99.30 ± 0.06 | 0.6914 |
| ImageNet-100 | 27.73 ± 0.87 | 28.61 ± 0.91 | 0.0977 | 60.56 ± 0.87 | 60.97 ± 0.79 | 0.6914 |

Early nAULC integrates Top-1 accuracy over epochs 1 through 10 with the trapezoidal rule and divides by nine intervals. Peak Top-1 takes the maximum separately for each run over epochs 1 through 100. The evaluation splits are the CIFAR-10 and MNIST test sets and the ImageNet-100 validation set. Peak values summarize repeated evaluations. Each paired test compares the absolute mean difference with all 1,024 sign assignments, including ties. Holm correction covers three datasets separately for each metric. Differences are in percentage points.

## Training environment

Use a dedicated Linux environment, separate from the dLGN simulator. The reference training used Python 3.9, PyTorch 2.7, BF16 mixed precision and CUDA GPUs. The requirements pin the main packages. Install a PyTorch build compatible with your GPU driver.

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
OMP_NUM_THREADS=2 python -m unittest -v test_vit
```

The tests run on CPU and include a ViT forward and backward pass, a temporary checkpoint and a classifier update. Full training requires CUDA. The scripts are a focused implementation of the final experiment, with the configuration in the code. Results of new training runs may vary with the hardware and software.

## Data

The archive contains the actual training target [target_rdm.npy](reference/target_rdm.npy), a float32 matrix with 1,900 rows and columns. Images, raw spike files and model checkpoints are external inputs. Use authorized copies of the image datasets. Keep data and run outputs outside version control.

| Path | Required contents |
|---|---|
| data/shape/ | Correctly paired Shape PNGs, prepared below |
| data/cifar10/cifar-10-batches-py/ | torchvision CIFAR-10, 50,000 train and 10,000 test |
| data/mnist/MNIST/raw/ | torchvision MNIST, 60,000 train and 10,000 test |
| data/imagenet100/train/ and data/imagenet100/val/ | ImageFolder trees with the [same 100 class IDs](reference/imagenet100.txt), 128,320 train and 5,000 validation |

### Shape image pairing

Use the HDF5 MATLAB file containing ShapeStimi, with shape (160, 160, 9500) as read by h5py and pixel values on the 0 to 64 scale. For zero-based RDM row j, take slice 5j and save it under the four-digit simulation ID 5j + 1. Thus 0001.png comes from slice 0 and 0006.png from slice 5. Do not use the simulation ID directly as a Python slice index. Every decoded RGB image is checked against the [pixel digest manifest](reference/shape.sha256).

```bash
python prepare.py --mat /path/to/ShapeStimi.mat
# Alternatively, verify already prepared images
python prepare.py --images data/shape
```

### Optional reconstruction of the neural target

The supplied matrix is sufficient for training. To reconstruct it from simulations, use either four trials or their average spike counts (ASC). Each HDF5 file contains spikes/lgn/node_ids and spikes/lgn/timestamps in ms. IDs are zero based. The original counting rule keeps spikes after 50 ms in recordings ending before 300 ms. Average counts across trials 0 to 3 for each of 34,096 neurons. Normalize each population vector to unit length and subtract pairwise dot products from one. No per-neuron standardization is applied.

```bash
# Expected layout: trial0/0001/lgn_0001_spikes.h5 through trial3/9496/lgn_9496_spikes.h5
python prepare.py --trials /path/to/trials --workers 8 --output data/from_spikes.npy
# Alternatively, supply 0001_ASC.npy through 9496_ASC.npy, each of shape (34096,)
python prepare.py --asc /path/to/asc --output data/from_asc.npy
```

Both commands check the rebuilt matrix against the archived matrix with an absolute tolerance of 0.000005 for floating point differences. Use a new output filename for each invocation.

## Run the experiment

Check class mappings, split sizes and example tensors before allocating a training job.

```bash
for ds in cifar10 mnist imagenet100; do
  python classify.py --seed 1 --dataset "$ds" --root "data/$ds" --check
done
```

Each seed starts with independent Shape pretraining. A single checkpoint initializes all three downstream tasks for that seed. The paired baseline starts from random weights with the same classification head initialization and training settings. No neural loss is used during classification.

```bash
# One seed on one GPU
CUDA_VISIBLE_DEVICES=0 bash run_seed.sh 1

# All ten reference seeds, sequentially on a two-GPU host
set -e
CUDA_VISIBLE_DEVICES=0,1 bash run_seed.sh 0
for seed in 1 2 3 4 5 7 8 9 10; do
  CUDA_VISIBLE_DEVICES=0 bash run_seed.sh "$seed"
done
python analyze.py --runs runs > new_table1.csv
```

Seed 0 used two GPUs for Shape pretraining with 32 images per device and a differentiable gather before the loss. Seeds 1–5 and 7–10 used one GPU with 64 images. Classification always uses one GPU. To run seed 0 on a single GPU, set DEVICES=1, which changes the historical device configuration. The shell launcher accepts DATA and RUNS directories and uses flock to prevent duplicate jobs. Reuse an output directory only for the same protocol. It resumes Shape from the last checkpoint and skips completed classification CSVs. Move incomplete classification CSVs aside to restart that condition from epoch 1.

To run stages independently, use the following commands in a fresh output directory.

```bash
python pretrain.py --seed 1 --runs runs_alt
python classify.py --seed 1 --runs runs_alt --dataset cifar10 --root data/cifar10 --condition both
```

The checkpoint is runs_alt/seed_1/shape/backbone.pt. Each dataset has baseline.csv and pretrained.csv. The per-run test_acc column stores fractions, including ImageNet validation accuracy. The archived epochs.csv stores percentages.

## Protocol

* **Shape.** Randomly initialized timm ViT-B/16, resize to 256, random crop to 224 and ImageNet normalization. Concatenate the CLS tokens of blocks 0, 1 and 2 into 2,304 features. Minimize MSE between corresponding strict upper triangles of the batch cosine distance matrices. Train 300 epochs with AdamW, weight decay 0.1 and OneCycleLR stepped after every update with peak learning rate 0.0001. Drop the incomplete batch.
* **Classification.** Replace the head and optimize all parameters for 100 epochs with cross entropy, AdamW, fixed learning rate 0.0001 and weight decay 0.01. Convert to grayscale and replicate across three channels before normalization. Use BF16 mixed precision for training and evaluation.

| Dataset | Batch | Training transforms before grayscale | Evaluation transforms before grayscale | Channel mean and SD |
|---|---:|---|---|---|
| CIFAR-10 | 64 | Resize 224, horizontal flip at random | Resize 224 | (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010) |
| MNIST | 128 | Resize 224, random crop 224 with padding 8 | Resize 224 | 0.5 and 0.5 in each channel |
| ImageNet-100 | 256 | Random resized crop 224, horizontal flip at random | Resize 256, center crop 224 | (0.485, 0.456, 0.406), (0.229, 0.224, 0.225) |

ImageNet-100 accumulates gradients over microbatches of up to 128 images, weighting by their share of the logical batch. Evaluation uses batches of 128.

## Provenance

The research workflow was developed in a local version of [brain-distill](https://github.com/hoshumu/brain-distill). This directory isolates the final dLGN experiment and its derived results. The upstream training repository, its weights and third-party datasets are not bundled. The archived scores are from the original runs. A rerun writes separate outputs.
