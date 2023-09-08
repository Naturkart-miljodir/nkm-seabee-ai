#!/usr/bin/env bash

show_help() {
    echo "usage: $0 [-h] output input"
}

TASKS="detection segmentation"
MODES="train production"
LOGDIR="/data/work/log"
LOGFILE="${LOGDIR}/$(date -u '+%Y%m%dT%H%M%S').log"

run_pl() {
    mkdir -p configs
    oconfig=$1
    iconfig=$2
    shift 2
    iconf=$iconfig
    for step in "${@}"; do
        oconf=configs/${step}.yaml
        ${step} -c config/config_docker.yaml -o $oconf $iconf
        if [ $? -ne 0 ]; then
            echo "step ${step} failed"
            return 1;
        fi
        results+=($oconf)
        iconf=$oconf
    done
    if [ "${oconfig}" = "-" ]; then
        cat ${oconf}
    else
        cp ${oconf} ${oconfig}
    fi
}


detection_train() {
    echo "detection train"
}


detection_production() {
    echo "detection production"
    run_pl $1 $2 \
        nrseabee_det_preproc \
        nrseabee_det_test \
        nrseabee_det_postproc
}


segmentation_train() {
    echo "segmentation train"
    run_pl $1 $2 \
        nrseabee_seg_preproc \
        nrseabee_seg_EDA \
        nrseabee_seg_train \
        nrseabee_seg_test \
        nrseabee_seg_postproc
}


segmentation_production() {
    echo "segmentation production"
    run_pl $1 $2 \
        nrseabee_seg_preproc \
        nrseabee_seg_production \
        nrseabee_seg_postproc
}

if [ ! -z "${MINIO_ACCESS_KEY}" ]; then
    mc alias set seabeeio ${MINIO_URL} ${MINIO_ACCESS_KEY} ${MINIO_SECRET_KEY}
    mc admin info seabeeio
fi


while :; do
    case $1 in
        -h|--help)
            show_help
            exit
            ;;
        --bash)
            shift
            bash "$@"
            exit
            ;;
        -?*)
            show_help
            echo "Unknown option \"$1\""
            exit 1
            ;;
        --)
            shift
            break
            ;;
        *)
            break
            ;;
    esac
    shift
done

if [ $# -ne 2 ];then
    echo "Exactly 2 arguments required"
    show_help
    exit 1;
fi

oconfig=$1
iconfig=$2

if [[ $iconfig =~ ^https?:// ]];then
    echo "Downloading config from ${iconfig}"
    wget -O input.yaml ${iconfig}
    iconfig=input.yaml
fi

mkdir -p /data/work
mkdir -p /data/models
mkdir -p /data/pretrained
mkdir -p /data/results


cat ${iconfig}
task=$(yq .task ${iconfig})
echo "task: $task"
if [ "$task" = "null" ]; then
    echo "'task' is required"
    exit 1;
elif echo "${TASKS}" | grep -Fvwq "${task}"; then
    echo "'task' must be one of: ${TASKS}"
    exit 1;
fi

mode=$(yq .mode ${iconfig})
if [ "$mode" = "null" ]; then
    echo "'mode' is required"
    exit 1;
elif echo "${MODES}" | grep -Fvwq "${mode}"; then
    echo "'mode' must be one of: ${MODES}"
    exit 1;
fi

${task}_${mode} ${oconfig} ${iconfig}

if [ ! -z "${MINIO_ACCESS_KEY}" -a ! -z "${MINIO_BUCKET_RESULTS}" ]; then
    mc cp --recursive /data/results/ \
        seabeeio/${MINIO_BUCKET_RESULTS}/
fi
