
## struktura środowiska 

set-seg/
├── configs/
│   ├── smoke_test.yaml
│   └── loveda_baseline.yaml
├── data/loveda/              
├── weights/                  
├── runs/                  
├── src/
│   ├── __init__.py
│   ├── models.py
│   ├── datasets.py
│   ├── train.py
│   ├── predict.py
│   ├── visualize.py
│   └── runs.py
├── requirements.txt
└── .gitignore



## specyfikacja satelitarna

-obrazy 256x256x
-tylko rgb
-pomijamy klase 0 bo to tło?





## train.py









documention here

NUM_CLASSES = 8  # LoveDA: 0 = no-data, 1..7 = klasy
IGNORE = 0       # klasa 0 ignorujemy w loss i metrykach
CROP = 256          #trening na 256x256 px

wszystkie parametry do egezekucji uczenia, *love da ma 8 klas* 

