
# masked-UNet3D

Project storing a modified version of the U-Net3D, the masked-UNet3D, to learn single-cell geometric division rules from synthetic and real data.
Code related to the paper "[Deep learning of geometrical cell division rules](https://arxiv.org/abs/2507.22587)".

Works with python 3.11
## Installation
1. Install the repository
```
git clone https://github.com/alexdurrm/masked-UNet3D.git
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

### create_synthetic_dataset.py
Creates a directory filled with .tif mask images of synthetic shapes (ellipsoids, cuboids, etc) with the expected geometric properties.

```
python masked_unet/scripts/create_synthetic_datasets.py dataset Ellipsoid parametric grid a:10,15,2 b:15,20 c:3,6,2
```
This command creates a directory dataset with all ellipsoids for which the principal axes a,b,c (integer values) satisfy the given ranges.  
a$\in$[10,12,14] x b$\in$[15,16,17,18,19] x c$\in$[3,5].

```
python masked_unet/scripts/create_synthetic_datasets.py dataset2 Cuboid parametric grid a:15,20 b:a,25 c:20,30
```
This command creates a directory dataset2 with all cuboids for which the principal axes a,b,c (integer values) satisfy the given ranges.  
a$\in$[15,20] x b$\in$[a,25] x c$\in$[20,30].


```
python masked_unet/scripts/create_synthetic_datasets.py dataset3 Ellipsoid geometric random 20 a:1,3 b:1,3 c:2000,20000
```
This command creates a directory dataset3 with 20 Ellipsoids for which the principal elongation a, flatness b and volume c are randomly sampled in  
a$\in$(1,3) x b$\in$(1,3) x c$\in$(2000,20000).
 
### dataset_operations.py 
Script to apply transformations on a list of image files.

```
python masked_unet/scripts/dataset_operations.py daughters/ dataset/*.tif Hertwig --mother_label 1
```

This command takes all the .tif images in directory dataset, divides the region labeled 1 using Hertwig rule, and saves
the outcomes in daughters directory.

```
python masked_unet/scripts/dataset_operations.py dataset/ dataset/Ellipsoid.csv JoinDatasets --daughters daughters/Hertwig.csv
```
This command takes the Ellipsoid.csv file containing the path to the mother cells, the Hertwig.csv file containing the path to the daughters, and merge them in a join_datasets.csv file containing mother and daughter paths.

```
python masked_unet/scripts/dataset_operations.py dataset_cropped/ dataset/*.tif cropping --no-suffix --bg-label 0
```
This command crops all the .tif files found in dataset directory, and saves the cropped images in the dataset_cropped directory, saves a Cropped.csv files additionally.
The background label used to crop the roi is considered to be 0 by default.

### split_dataframe.py

Script to split a dataframe in training/test/val sets. Can also indicate which column values to keep together or equally
distribute.

```
python masked_unet/scripts/split_dataframe.py dataset/join_datasets.csv --train_ratio 0.8 --test_val_ratio 0.5
```
Splits the main_dataset in 3 datasets : train.csv (80%), test.csv (10%), and val.csv (10%).

### train_model.py
Script to train a simple UNet or masked-UNet on training and validation datasets.

```
python masked_unet/scripts/train_model.py train.csv val.csv 5 --iter_type epoch --batch_size 5 --lr 0.001 --gamma_scheduler 0.98 --devices cuda:0  --f_maps 8 --num_levels 3 --num_groups 8 --val_every 1 --ckpt_every 1 --sample_every 1
```
Train a UNet for 5 epochs, perform validation, checkpoint, and logs every 1 epoch. No augmentation is applied.

```
python masked_unet/scripts/train_model.py train.csv val.csv 5 --iter_type epoch --batch_size 5 --use_mask --label_invariant_loss --label_invariant_met --random_label_swap --random_flipping --random_rotation --random_scaling 0.5 2 --random_padding 0 5
```
Train a masked-UNet for 5 epochs, perform validation, checkpoint, and logs every 1 epoch. 
Also uses label invariant loss and metrics. 
Apply data augmentation with label ordering, random symmetry, rotation, rescaling (rescaling factor between 0.5 and 2), and padding (between 0 and 5).

```
python masked_unet/scripts/train_model.py  train.csv val.csv 5 [similar arguments as previous training] --resume_from Checkpoints/checkpoint_E3_S9.pt --load_optimizer --load_scheduler
```
Resume training for the model found in checkpoint file Checkpoints/checkpoint_E3_S9.pt. Uses the same optimizer and scheduler as in the Checkpoint.
Should have similar arguments as the previous training to avoid incoherence.

### evaluate_model.py
Script to evaluate a trained UNet on a test dataset, performs inference and optional data augmentation and metric computation.

```
python masked_unet/scripts/evaluate_model.py model.pt --use_mask test.csv --random_label_swap --random_rotation --random_flipping --random_scaling 0.5 1.5 --random_padding 1 5 --clean_preds
```

Load the masked-UNet saved at model.pt, infer the inputs in test.csv dataset, randomly apply diverse transformations during the inference (label swap, rotation, axis-flip, rescaling, padding).
The predictions are cleaned by enforcing two connected components. The predictions are evaluated and the results saved in TestPreds/test.csv.
**--use_mask indicates that we want to use the data pipeline specific to the masked-UNet.**  

### k_fold_training_JZ.py
Script to perform k training in parallel.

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
python masked_unet/scripts/split_dataframe.py join_datasets.csv --train_ratio 0.8 --test_val_ratio 0.5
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
python masked_unet/scripts/train_model.py train.csv val.csv 50 --use_mask --label_invariant_loss --label_invariant_met --val_every 2 --random_label_swap --random_flipping --random_rotation
```
Train a masked-unet for 50 epochs on the training set 'train.csv' with the validation set 'val.csv' and perform validation every two epochs.
The final model is saved as 'model.pt', and directories 'tensorboard_logs', 'Checkpoints', 'TrainingPreds' are created to store logs.

### Evaluate the model
```
python masked_unet/scripts/evaluate_model.py model.pt test.csv --use_mask --random_label_swap --random_flipping --random_rotation --clean_preds --output_dir TestPreds
```
Evaluates the saved model 'model.pt' on the test dataset 'test.csv', also applies random rotation and label swapping during inference.\
The predictions are saved in the output directory 'TestPreds' and listed in 'TestPreds/test.csv' along with additional metrics.\
Additional metrics are computed on cleaned predictions (removes smallest connected components if more than 2).

### Run a K-fold training

```
python masked_unet/scripts/k_fold_training_JZ.py config_example.yaml dataset/join_datasets.csv --k 3 --name testKFold --cpus_per_trial 4 --gpus_per_trial 1
```
This command launches a KFold with k=3 repetitions and stores it in the directory 'testKFOLD'.
Attributes 4cpus and 1gpus per training.

## Script Use-cases
If you want to create your own scripts or notebooks using masked_unet you can import it as long as you installed the package.
```
# python script to instanciate a MaskedUNet3D and print it
from masked_unet.model.Unet3D import MaskedUNet3D
m = MaskedUNet3D(in_channels=3, out_channels=3, f_maps=16, num_groups=16, num_levels=5)
print(m)
```

## Reproducing the paper figures

Two notebooks were given to reproduce the main paper figures, Training, and Analysis.
They require a few inputs from the user, mainly selecting the dataset path and the cell divisions to use. 
