# SeaBee

A config based semantic segmentation AI system for drone-based Norwegian coastal mapping
<!--1. copy pretrained models to a local directory where you want to keep them for reuse, for example /home/name/base_models/-->
<!--2. Edit ./model/backbone_resnet.py, and go to Line 23, change "model_paths" according to the directory where those resnet models are-->

## Setup

Install [uv](https://docs.astral.sh/uv/). Then create the environment and install the package:

```
uv sync
```

This installs torch for CUDA 12.6 from the PyTorch index (see `pyproject.toml`). Run the CLIs with `uv run`, for example `uv run nrseabee_seg_train ...`, or activate `.venv`.

### Optional THOR support

`uv sync` installs SeaBee without THOR. To use `MODEL.NAME: thor`, install the
optional dependencies:

```bash
uv sync --extra thor
```

The extra installs `thor-terratorch-ext` and its THOR/TerraTorch dependencies
from the sources pinned in `pyproject.toml` and `uv.lock`. No sibling checkout
is required. Use `uv run --extra thor nrseabee_seg_train ...` for THOR training.

Without the extra, other models remain available. Selecting THOR raises an
error with the install command. THOR model tests skip when the extra is absent.

## Test

```
uv run pytest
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
