# Single-positive Multi-label Learning with Label Cardinality

This part of the repository contains the code for the implementation of the image denoising task.

***

## Dataset Preparation
We use the `MNIST` and `FashionMNIST` datasets for our experiments. 
The code uses ``torchvision`` package to automatically download these datasets when needed during experiment runs.

***
## Running Experiments
To train and evaluate one of the adaptation methods, run:

```bash
python main.py -d {DATASET} -alm {ADAPTATION-LOSS-MODE} -l {LAMBDA}
```
#### Command-line arguments:

1. `{dataset_name}`: Dataset to use. 

    *default*: `fashion_mnist` | *Options*: `fashion_mnist`, or `mnist`
    
2. `{adapt_loss_mode}`: Distance function / loss for adaptation. 

    *default*: `geo_adapt` | *Options*: `ddc`, `coral`, `log_coral`, `cmd`, `homm`, or `geo_adapt`
    
3. `{lambda}`: Weighting factor for the adaptation loss. 

    *default*: `0.1`

There are many more parameters that can be used to customize the experiment. 
To see all the available parameters, Please look into the `config.py` file.
#### Example:
Train and evaluate on the `mnist` dataset using our method, `geo_adapt`, with other default settings:

```bash
python main.py -d 'mnist'
```
***