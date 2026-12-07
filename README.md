# SeaBee 

This repository contains a config based semantic segmentation AI system for drone-based Norwegian coastal mapping. 
<!--1. copy pretrained models to a local directory where you want to keep them for reuse, for example /home/name/base_models/-->
<!--2. Edit ./model/backbone_resnet.py, and go to Line 23, change "model_paths" according to the directory where those resnet models are-->

## Marint Naturkart (Marine Nature Mapping)

This AI system is used in the "Marint Naturkart" project for drone-based habitat mapping.

The resulting drone-derived habitat maps are used as training data for satellite-based habitat mapping (see [github.com/naturkart-miljodir/fieldgeo](https://github.com/Naturkart-miljodir/fieldgeo)), enabling habitat mapping to be scaled up to the entire Norwegian coast.

The satellite-derived habitat map is then combined with other habitat distribution models (see [github.com/naturkart-miljodir/niva-marint-naturkart](https://github.com/Naturkart-miljodir/niva-marint-naturkart)) to classify marine nature types at the main type level according to [NiN 3.0](https://artsdatabanken.no/naturtyper/natur-i-norge/NIN-3.0-T-C-PE-NA-MB-NA-M).

### Releases

#### v1.0.0 – SeaBee Drone Predictions for Marine Naturkart 2026

**Delivery date:** December 2026

- **Code delivery:** [GitHub Release v1.0.0](https://github.com/Naturkart-miljodir/nkm-seabee-ai/releases/tag/v1.0.0)
- **Report and Data delivery:** [Report and Drone-derived habitat maps](https://dataleveranser.miljodirektoratet.no/nedlasting/c1a365bf-ddfd-49ed-af75-a6f9da8ad011/)

## Setup

The "setuptools" library is used to create an installable package which may be installed in a virtual environment like this:

```
python3 -m venv env
source env/bin/activate
pip install -e .
```

For torch one should check which version to install according to the compatible cuda verison, and install separately.

## Test

Install tox:

```
pip install tox
```

and run test scheme with

```
tox
```

## Segmentation

### Train

Create input definition file (input.yaml) and an optional config file (config.yaml) to override some of the configs in `seg_defaults.py`. Then run:

```
nrseabee_seg_preproc -c config.yaml -o preproc.yaml input.yaml
nrseabee_seg_EDA -c config.yaml -o eda.yaml preproc.yaml
nrseabee_seg_train -c config.yaml -o train.yaml eda.yaml
nrseabee_seg_test -c config.yaml -o test.yaml train.yaml
nrseabee_seg_postproc -c config.yaml -o output.yaml test.yaml
```

### Production

Create input definition file (input.yaml) and an optional config file (config.yaml) to override some of the configs in `seg_defaults.py`. Then run:

```
nrseabee_seg_preproc -c config.yaml -o preproc.yaml input.yaml
nrseabee_seg_test -c config.yaml -o test.yaml preproc.yaml
nrseabee_seg_postproc -c config.yaml -o output.yaml test.yaml
```

## Detection

TODO: Update and improve this.  For now, it is more-or-less copy-pasted from that found under Segmentation.

### Train

Create input definition file (input.yaml) and an optional config file (config.yaml) to override some of the configs in `det_defaults.py`. Then run:

```
nrseabee_det_preproc -c config.yaml -o preproc.yaml input.yaml
nrseabee_det_train -c config.yaml -o train.yaml eda.yaml
nrseabee_det_test -c config.yaml -o test.yaml train.yaml
nrseabee_det_postproc -c config.yaml -o output.yaml test.yaml
```

### Production

Create input definition file (input.yaml) and an optional config file (config.yaml) to override some of the configs in `det_defaults.py`. Then run:

```
nrseabee_det_preproc -c config.yaml -o preproc.yaml input.yaml
nrseabee_det_test -c config.yaml -o test.yaml preproc.yaml
nrseabee_det_postproc -c config.yaml -o output.yaml test.yaml
```

## Docker

Use docker/docker_build.sh to build the software as a docker image.

## Kubernetes

Install:
- kubectl
- nird-toolkit-auth-helper (https://github.com/UNINETTSigma2/nird-toolkit-auth-helper)

Download the "minimal kubeconfig" to ~/.kube/config and run:

  kubectl config use-context nird-trd
  kubectl config set-context --current --namespace=seabee-ns9879k

Deploying is then possible with:

  kubectl apply -k deployment
