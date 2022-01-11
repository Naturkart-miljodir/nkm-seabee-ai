#!/usr/bin/env bash

set -e

DATADIR=${1:-/nr/samba/jodata9/pro/seabee/usr/jarle/data/oslofjord}

run_cmd() {
    docker run --rm -it \
        -v $DATADIR:/data/ \
        --gpus all --ipc host \
        nr-seabee-11.1-3.8.6 \
		"$@"
}

CONFIG=/data/config_docker.yaml

run_cmd python seg_01_prepare.py -yaml ${CONFIG};
run_cmd python seg_02_EDA.py -bands 1 2 3 -yaml ${CONFIG} --show_random
run_cmd python seg_03_makeLists.py -yaml ${CONFIG} -test_ids 0 5 -val_ids 2
run_cmd python seg_04_train.py -yaml ${CONFIG}

modeldir=$(cd $DATADIR; find output -iname 'model_best.pth' | xargs -n1 dirname | sort | tail -n1)
run_cmd python seg_05_test.py --eval -model /data/${modeldir}/model_best.pth
