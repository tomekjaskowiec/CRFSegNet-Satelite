# CRFSegNet Satellite image implementation

## Abstract






## Installation
```bash
git clone «repository-url»
cd «repository»
conda env create -f environment.yml
conda activate «env-name»
python -c "import torch; print(torch.cuda.is_available())"   # should print True
```


## Data
Datasets are downloaded by TorchGeo into data/ on first use. This version is build to work with LoveDA dataset, which more preicse descirption you can find: https://www.kaggle.com/datasets/mohammedjaveed/loveda-dataset


## How to run
Run training/prediction through console with:
```bash
python -m src.train --config configs/[configuration.yaml] --seed [seed]
python -m src.predict --run runs/[run_dir] --input [image.png] --output [output_path]``
```
Results of run can be found in runs/


## Analysis of results
Notebook ``results.ipynb`` contains procedures allowing to view, compare and analyse result metrics. It draws training curves and other charts.


## Model theory

//teoria modelu - tlumaczenie z artkuluy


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

### training.py

Core training pipepline, reads configuration, builds datasets, model, usess loss and optimizer, runs training and saves result
Training is initialized by creating directory for given run, directory features:
- saved model
- class weights
- config
- metrics for each epoch
- summary of run


### Model







