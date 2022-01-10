#!/usr/bin/env bash

CUDAVERSION=11.1
PYTHONVERSION=3.8.6

if [ $# -ge 1 ]; then
    CUDAVERSION=$1;
fi
if [ $# -ge 2 ]; then
    PYTHONVERSION=$2;
fi

docker build --force-rm --no-cache --build-arg CUDAVERSION=${CUDAVERSION} \
       --build-arg PYTHONVERSION=${PYTHONVERSION} \
       -t nr-seabee-${CUDAVERSION}-${PYTHONVERSION} $(dirname $0)
