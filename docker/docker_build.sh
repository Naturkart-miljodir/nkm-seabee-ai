#!/usr/bin/env bash

CUDAVERSION=11.3.1
PYTHONVERSION=3.8.12

if [ $# -ge 1 ]; then
    CUDAVERSION=$1;
fi
if [ $# -ge 2 ]; then
    PYTHONVERSION=$2;
fi

scriptdir=$(dirname $0)
dockerfile=${scriptdir}/Dockerfile

echo $PYTHONVERSION
docker build  -f ${dockerfile} --build-arg CUDAVERSION=${CUDAVERSION} \
       --build-arg PYTHONVERSION=${PYTHONVERSION} \
       -t nr-seabee-${CUDAVERSION}-${PYTHONVERSION} $(dirname $0)/..
