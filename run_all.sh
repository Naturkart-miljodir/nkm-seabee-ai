#!/bin/bash

# site="multi_all"
# operator="x"
# year="202x"
# sensor="msi"

site="runde"
operator="spectrofly"
year="2022"
sensor="msi"

# Set the input YAML file
config_file="config/config_docker_${site}_${year}_${sensor}_${operator}.yaml"
out_dir="output/${site}_${year}_${sensor}_${operator}"
prod_config="config/production_${site}_${year}_${sensor}_${operator}.yaml"
train_config="config/train_${site}_${year}_${sensor}_${operator}.yaml"


nrseabee_seg_preproc -c $config_file -o $out_dir/preproc.yaml $train_config
nrseabee_seg_EDA -c $config_file -o $out_dir/eda.yaml $out_dir/preproc.yaml
nrseabee_seg_train -c $config_file -o $out_dir/train.yaml $out_dir/eda.yaml
nrseabee_seg_test -c $config_file -o $out_dir/test.yaml $out_dir/train.yaml

nrseabee_seg_preproc -c $config_file -o $out_dir/preproc_production.yaml $prod_config
nrseabee_seg_production -c $config_file -o $out_dir/production.yaml $out_dir/preproc_production.yaml
nrseabee_seg_postproc -c $config_file -o $out_dir/postproc_production.yaml $out_dir/production.yaml

