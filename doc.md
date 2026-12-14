# CRFSegNet Satellite image implementation

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)
![TorchGeo](https://img.shields.io/badge/TorchGeo-enabled-2e8b57.svg)
![Dataset](https://img.shields.io/badge/dataset-LoveDA-orange.svg)
![License](https://img.shields.io/badge/license-see%20licences.txt-lightgrey.svg)

My implementation of *CRFSegNet*, neural network for semantic segmentation adapted to high-resolution satellite images from *LoveDA* dataset.




## Abstract


This project implements **CRFSegNet**, an efficient segmentation architecture that replaces the costly self-attention of transformers with simple **pooling-based token mixing** (PoolFormer). Multi-scale features are fused by a **Feature Pyramid Network** and enriched with global context by a **Pyramid Pooling Module**. Training uses a combined **Cross-Entropy + Dice** loss with class weighting and an **auxiliary supervision head**. The model is trained and evaluated on **LoveDA** and reported with mIoU, per-class IoU, Precision, Recall and F1.

References:
This project is an independent implementation based on the following works:
CRFSegNet — original article describing the architecture: https://www.sciencedirect.com/science/article/pii/S1365160925000152 
PoolFormer (S12) — official implementation and pretrained weights: https://github.com/sail-sg/poolformer



## Installation
```bash
git clone «repository-url»
cd «repository»
conda env create -f environment.yml
conda activate «env-name»
python -c "import torch; print(torch.cuda.is_available())"  
```


## Data
Datasets are downloaded by TorchGeo into data/ on first use. This version is build to work with LoveDA dataset, which more preicse descirption you can find: https://www.kaggle.com/datasets/mohammedjaveed/loveda-dataset


## How to run

**Training**

```bash
python -m src.train --config configs/<configuration>.yaml --seed <seed>
```

**Prediction on a single image**

```bash
python -m src.predict --run runs/<run_dir> --input <image.png> --output <output_path>
```

Results of each run are stored in `runs/<run_dir>/`.

---



## Analysis of results
Notebook ``results.ipynb`` contains procedures allowing to view, compare and analyse result metrics. It draws training curves and other charts.


## Model theory

CRFSegNet follows the classic **encoder → neck → decoder** design:

```mermaid
flowchart LR
    A[Input image] --> B[PoolFormer backbone]
    B -->|C2, C3, C4, C5| C[FPN neck]
    C --> D[PPM + decoder]
    D --> E[Segmentation map]
    B -.-> F[Auxiliary head]
    F -.-> G[Aux loss]
```

### 1. Backbone — PoolFormer
PoolFormer is based on the *MetaFormer* idea: the strength of transformers comes mostly from their general architecture rather than from attention itself. The attention module is therefore replaced with a very simple **average pooling** token mixer, followed by a channel MLP. This gives a hierarchical, low-cost feature extractor producing feature maps at strides 4, 8, 16 and 32.

### 2. Neck — Feature Pyramid Network (FPN)
Backbone features of different resolutions are projected to a common channel width and merged through a **top-down pathway with lateral connections**. Deep features (rich semantics, low resolution) are combined with shallow ones (fine detail), which helps with objects of very different size such as buildings and large forests.

### 3. Decoder — Pyramid Pooling Module (PPM)
PPM pools the deepest feature map at several grid sizes (e.g. 1×1, 2×2, 3×3, 6×6), upsamples the results and concatenates them with the original features. This injects **global scene context** and reduces confusion between visually similar classes (e.g. barren vs. agriculture).

### 4. Auxiliary head
An additional segmentation head is attached to an intermediate feature level during training. Its loss is added to the main loss, which improves gradient flow and speeds up convergence. It is not used at inference.

### 5. Loss function

```
L = L_CE (class-weighted) + L_Dice + λ · L_aux
```

## Metrics
//

## Project structure
configs/                                            confiugration of runs
data/                                                downloaded dataset
notebooks/results.ipynb                  notebook directory with result analysis 
runs/                                                direcory for runs (each run separate directory)   
screens/                                           directory for screenshots used in results notebook
src/
    datasets.py                                  builds datasets for training, augmentation, holdout 
    losses.py                                      CE loss, dice loss, aux loss, class weights
    metrics.py                                    results metrics, confusion matrices, IoU/P/R/F1
    train.py                                        training flow
    predict.py                                    file level prediction
    model/
        poolformer.py                         backbone of model
        fpn.py                                      neck of model
        ppm.py                                    ppm + decoder
        crfsegnet.py                            crfsegnet build with auxillary head
        models.py                               final model implementation + additional models

environment.yml, .gitignore, licences.txt, doc.md


## Code description 

### datasets.py
Responsible for parameters of dataset, such as defining classes and its number, normaliztaion stats. It defines ``LoveDASeg`` class with torchgeo library, it remaps classes allowing further training. Class contains augemntation implementation such as ``color_jitter``, randomly changing contrast saturation and brightness, random scaling process, random flips (horizontal and vertical) and rotation, all of those work only on training set. ``Holdout_split`` is used to split dataset into training and validation sets, with base values are 85% is training set, and rest 15% is validation set. ``build_datasets(cfg)``, is used to prepere datasets, where ``cfg`` is a configuration, training is going to be based on.

### losses.py
Responsible for loss functions and weight estimation of given class in segmentation. Class ``SegLoss`` consist CrossEntropyLoss, as well DiceLoss and auxillary loss computed by auxiliary head. ``estimate_class_weights`` is used to balance classes in LoveDA dataset, based on random n samples.

### train.py

Core training pipepline, reads configuration, builds datasets, model, usess loss and optimizer, runs training and saves result
Training is initialized by creating directory for given run, directory features:
- saved model
- class weights
- config
- metrics for each epoch
- summary of run


### `model/`

| File | Role |
|------|------|
| `poolformer.py` | PoolFormer backbone (pooling token mixer + channel MLP) |
| `fpn.py` | FPN neck (lateral connections, top-down fusion) |
| `ppm.py` | Pyramid Pooling Module and decoder head |
| `crfsegnet.py` | Assembles backbone, neck, decoder and auxiliary head |
| `models.py` | Final model builder and additional (baseline) models |


### `predict.py`
Loads a trained run from `runs/<run_dir>` and produces a segmentation mask for a single input image.





