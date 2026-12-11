#!/usr/bin/env bash

set -e

# DATADIR=/nr/samba/jodata9/pro/seabee/data/2020_niva_frisk_oslofjord/raster/resampled_5cm/training_data/
DATADIR=/nr/bamjo/jodata9/pro/seabee_to_be_removed_soon/data/ml_training_data_annotation_v1-1/
PRETRAINEDDIR=/nr/bamjo/projects/SeaBee/pretrained_models/
MODELDIR=/nr/bamjo/projects/SeaBee/models/
WORKDIR=/store/pro/seabee/proc/docker/work
RESULTDIR=/store/pro/seabee/proc/docker/results

run_cmd() {
    docker run --rm -it \
        -v $WORKDIR:/data/work \
        -v $DATADIR:/data/input \
        -v $PRETRAINEDDIR:/data/pretrained \
        -v $MODELDIR:/data/models \
        -v $RESULTDIR:/data/results \
        --gpus all --ipc host \
        --user $(id -u):$(id -g) \
        jarlehr/nrseabee:latest \
		"$@"
}

input=${WORKDIR}/input.yml
output=${WORKDIR}/output.yml

mkdir -p ${WORKDIR}
cp ${1:-config/test/prod_multi_all_202x_msi_x.yaml} $input
run_cmd /data/work/output.yml /data/work/input.yml

# CONFIG=/data/config_docker.yaml
#
# run_cmd python seg_01_prepare.py -yaml ${CONFIG};
# run_cmd python seg_02_EDA.py -bands 1 2 3 -yaml ${CONFIG} --show_random
# run_cmd python seg_03_makeLists.py -yaml ${CONFIG} -test_ids 0 5 -val_ids 2
# run_cmd python seg_04_train.py -yaml ${CONFIG}
#
# modeldir=$(cd $DATADIR; find output -iname 'model_best.pth' | xargs -n1 dirname | sort | tail -n1)
# run_cmd python seg_05_test.py --eval -model /data/${modeldir}/model_best.pth
