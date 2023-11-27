#!/usr/bin/env bash

PYTHONVERSION=3.8.12

if [ $# -ge 2 ]; then
    PYTHONVERSION=$1;
fi

scriptdir=$(dirname $0)
dockerfile=${scriptdir}/Dockerfile

echo $PYTHONVERSION
docker build  -f ${dockerfile} \
       --build-arg PYTHONVERSION=${PYTHONVERSION} \
       -t jarlehr/nrseabee $(dirname $0)/..
