# CRFSegNet Satellite image implementation

## abstact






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


## Model theory

//teoria modelu - tlumaczenie z artkuluy






