# Single-positive Multi-label Learning with Label Cardinality 

This part of the repository contains the code for the implementation of the image classification task. 

***

## Dataset Preparation
We use the common benchmark datasets for unsupervised domain adaptation: `Office-31` and `VisDA-2017`.

For `VisDA-2017`, you can download the data from [this link](https://github.com/VisionLearningGroup/taskcv-2017-public/tree/master/classification).
For the test domain, the ground truth labels, `image_list.txt`, can be downloaded separately from [this link](https://raw.githubusercontent.com/VisionLearningGroup/taskcv-2017-public/master/classification/data/image_list.txt). 

The structure of the test domain in this dataset does not follow that of the other domains. 
Therefore, there is a need to preprocess the test domain. For convenience, we have provided an example Python script, `test_data_processing.py`,
for preprocessing.

For `Office-31`, you can download the data from [this link](https://drive.google.com/file/d/0B4IapRTv9pJ1WGZVd1VDMmhwdlE/view?resourcekey=0-gNMHVtZfRAyO_t2_WrOunA).

The domain folders should be placed inside the corresponding dataset folder in the `data` directory. 

Once the datasets are prepared, follow the instructions below to run our method.

***

## Running Experiments
To train and evaluate one of the adaptation methods, run:

```bash
python main.py -d {DATASET} -s {SOURCE-DOMAIN} -t {TARGET-DOMAIN} -am {ADAPTATION-method} -l {LAMBDA}
```
#### Command-line arguments:

1. `{dataset_name}`: Dataset to use. 

    *default*: `visda2017` | *Options*: `office31`, or `visda2017`

2. `{source_domain}`: Source domain to use.

    *default*: `train` | *Options*: For `visda2017`, [`train`, `validation`, `test`]. For `office31`, [`amazon`, `dslr`, `webcam`]

3. `{target_domain}`: Target domain to use.
    
    *default*: `test` | *Options*: The same as in the source domain.

4. `{adapt_method}`: Distance loss for adaptation. 

    *default*: `geo_adapt` | *Options*: `ddc`, `coral`, `log_coral`, `cmd`, `homm`, or `geo_adapt`

5. `{lambda}`: Weighting factor for the adaptation loss.

    *default*: `0.1`

There are many more parameters that can be used to customize the experiment. 
To see all the available parameters, Please look into the `main.py` file.

#### Example:
Train and evaluate on the `visda2017` dataset using our method, `geo_adapt`, by running:

```bash
python main.py -d 'visda2017' -s 'train' -t 'test' -am 'geo_adapt'
```

***

## Acknowledgement
Parts of our implementation for the image classification task are built on this [repository](https://github.com/Correr-Zhou/SPML-AckTheUnknown).

