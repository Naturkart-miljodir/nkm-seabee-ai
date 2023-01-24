#!/usr/bin/env bash

set -e

DATADIR=/nr/samba/jodata9/pro/seabee/data/2020_niva_frisk_oslofjord/raster/resampled_5cm/training_data/
WORKDIR=/nr/samba/jodata9/pro/seabee/usr/jarle/data/oslofjord2

run_cmd() {
    docker run --rm -it \
        -v $DATADIR:/data/input \
        -v $WORKDIR:/data/work \
        --gpus all --ipc host \
        nr-seabee:latest \
		"$@"
}

input=${WORKDIR}/input.yml
output=${WORKDIR}/output.yml

mkdir -p ${WORKDIR}
cp ${1} $input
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
