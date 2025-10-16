import os
import shutil
from pathlib import Path

root_data_folder = Path('./data/')
dataset_folder = 'visda2017'
org_test_data_folder = 'test'
test_gt = 'image_list.txt'

# Create the destination path
dest_path = root_data_folder / dataset_folder / org_test_data_folder
dest_path.mkdir(parents=True, exist_ok=True)

class_dict = {
    0: 'aeroplane', 1: 'bicycle', 2: 'bus', 3: 'car', 4: 'horse', 5: 'knife',
    6: 'motorcycle', 7: 'person', 8: 'plant', 9: 'skateboard', 10: 'train', 11: 'truck'
}

created_dirs = set()

with open(root_data_folder / org_test_data_folder / test_gt, 'r') as f:
    for line in f:
        img_info, label_str = line.strip().split(' ', 1)
        label = int(label_str)

        class_name = class_dict[label]
        img_path = dest_path / class_name
        if class_name not in created_dirs:
            img_path.mkdir(exist_ok=True)
            created_dirs.add(class_name)

        src_file = root_data_folder / org_test_data_folder / img_info
        shutil.copy2(src_file, img_path)