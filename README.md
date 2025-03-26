
# masked-UNet3D

Project storing a modified version of the U-Net3D, the masked-UNet3D, to learn single-cell geometric division rules from synthetic and real data.

## Installation
1. Install the repository
```
git clone https://private-gitandreylab.versailles.inrae.fr/adurrmeyer/masked-unet.git
```
2. Setup the virtual environment and install the required modules.\
Activating the environment is necessary when running a code that accesses masked_unet.
```
python3 -m venv env_unet    # create the virtual environment 
source env_unet/bin/activate    # activate the environment (use 'deactivate' to close it)
pip install -r masked-unet/requirements.txt
```
3. Install the package.
```
pip install masked-unet
```

## Scripts/
Contains the different scripts used in the paper to construct the synthetic shape dataset, to train the masked-UNet and to evaluate it.\
The scripts can be called with parameters "h" or "--help" to display additional information.

- ### create_synthetic_dataset.py creates a directory filled with .tif mask images of synthetic shapes (ellipsoids, cuboids, etc) with the expected geometric properties.


```
python masked_unet/scripts/create_synthetic_datasets.py dataset Ellipsoid parametric grid a:10,15,2 b:15,20, c:5
```
This command creates a dataset with all ellipsoids for which the principal axes a,b,c (integer values) satisfy the given ranges.  
a$\in$[10,12,14] x b$\in$[15,16,17,18,19] x c$\in$[0,1,2,3,4,5].
 
- ### dataset_operations.py 
- ### evaluate_model.py 
- ### split_dataframe.py
- ### train_model.py
- ### k_fold_training_JZ.py

## Use-cases from command line
### Prepare synthetic cuboids dataset
```
# create synthetic shapes
python masked_unet/scripts/create_synthetic_datasets.py mothers Cuboid geometric random 500 a:1,3 b:1,3 c:24000,120000
# split synthetic shapes
python masked_unet/scripts/dataset_operations.py daughters mothers/Cuboid*.tif Hertwig 
# construct main dataset
python masked_unet/scripts/dataset_operations.py . mothers/Cuboid.csv JoinDatasets --daughters daughters/Hertwig.csv
# Split into training and test sets
python masked_unet/scripts/split_dataframe.py dataset.csv --train_ratio 0.8 --test_val_ratio 0.5
```
The first command line creates a dataset in the directory 'mothers' containing 500 cuboids with randomly selected elongation $\in$ [1,3] , flatness $\in$ [1,3] and volume $\in$ [24000,120000].
The files are listed in 'mothers/Cuboid.csv' along with additional information.

The second command creates a directory 'daughters' in which it stores the shapes selected by the regex 'mothers/Cuboid*.tif' divided by the Hertwig's division rule.
The files are listed in 'daughters/Hertwig.csv'.

The third command takes the dataset 'Cuboid.csv' as the dataset containing the mother cells, the dataset 'Hertwig.csv' as the dataset containing the daughter cells, and merge them together such that the 'files' column in 'Cuboid.csv' correspond to the 'input_file' column in 'Hertwig.csv'
The outcome is a merged dataset 'join_datasets.csv' containing the columns 'mother' indicating the mother path, 'daughter' for the daughter path, and 'division_key' to indicate the division id by using the longest common prefix of both.
This step is not generalist so I advise to execute this merging step manually or with scripting, as long as it contains 'mother', 'daughter', and 'division_key' columns.

The last command takes the main dataset 'join_datasets.csv' and split it into 'train.csv','test.csv', and 'val.csv' corresponding respectively to 80%, 10% and 10% of the original dataset.
This is specified by prompting the training set to take 80% of the dataset, and the test and val sets to take 50% of the rest.

### Prepare embryo cells
``` 
# Open the dataset
unzip embryo.zip && cd embryo
python make_dataset.py 
# Split into training and test sets
python masked_unet/scripts/split_dataframe.py dataset.csv --train_ratio 0.8 --test_val_ratio 0.5
```

### Prepare embryo cells divided by Errera
``` 
# Open the dataset
unzip embryoErrera.zip && cd embryoErrera
python make_dataset.py
# Split into training and test sets
python masked_unet/scripts/split_dataframe.py dataset.csv --train_ratio 0.8 --test_val_ratio 0.5
```

### Train the model
```
python masked_unet/scripts/train_model.py train.csv val.csv 50 --val_every 2 --label_invariance --translation_invariance --rotation_invariance
```
Train a masked-unet for 50 epochs on the training set 'train.csv' with the validation set 'val.csv' and perform validation every two epochs.\
Apply label invariance by using a specific loss.\
**Apply translation invariance by using the masked-UNet**.\
Apply rotation invariance by using data augmentation.\
The final model is saved as 'model.pt', and directories 'tensorboard_logs', 'Checkpoints', 'TrainingPreds' are created to store logs.

### Evaluate the model
```
python masked_unet/scripts/evaluate_model.py model.pt test.csv --random_label_swap --random_rotate --clean_preds --output_dir TestPreds
```
Evaluates the saved model 'model.pt' on the test dataset 'test.csv', also applies random rotation and label swapping during inference.\
The predictions are saved in the output directory 'TestPreds' and listed in 'TestPreds/test.csv' along with additional metrics.\
Additional metrics are computed on cleaned predictions (removes smallest connected components if more than 2).

### Run a K-fold training

```
python masked_unet/scripts/k_fold_training_JZ.py config.yaml dataset.csv --k 10 --name KFOLD --gpus_per_trial 2
```
This command launches a KFold with 10 repetitions and and stores it in the directory 'KFOLD'.
Attributes 2gpus per training.

## Script Use-cases
If you want to create your own scripts or notebooks using masked_unet you can import it as long as you installed the package.
```
# python script to instanciate a MaskedUNet3D and print it
from masked_unet.model.Unet3D import MaskedUNet3D
m = MaskedUNet3D(in_channels=3, out_channels=3, f_maps=16, num_groups=16, num_levels=5)
print(m)
...
```