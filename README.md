# PyTorchFire: A GPU-Accelerated Wildfire Simulator with Differentiable Cellular Automata

[![Hatch project](https://img.shields.io/badge/%F0%9F%A5%9A-Hatch-4051b5.svg)](https://github.com/pypa/hatch)
[![PyPI - Version](https://img.shields.io/pypi/v/pytorchfire)](https://pypi.org/project/pytorchfire/)
[![Read the Docs](https://readthedocs.org/projects/pytorchfire/badge/)](https://pytorchfire.readthedocs.io/)

[![Paper DOI](https://img.shields.io/badge/Paper%20DOI-10.1016%2Fj.envsoft.2025.106401-blue)](https://doi.org/10.1016/j.envsoft.2025.106401)
[![Paper license](http://mirrors.creativecommons.org/presskit/buttons/80x15/svg/by.svg)](http://creativecommons.org/licenses/by/4.0/)
[![Code DOI](https://img.shields.io/badge/Code_DOI-10.5281%2Fzenodo.13132218-blue)](https://doi.org/10.5281/zenodo.13132218)
[![Dataset DOI](https://img.shields.io/badge/Dataset_DOI-10.17632%2Fnx2wsksp9k.2-blue)](https://doi.org/10.17632/nx2wsksp9k.2)

## Overview

**PyTorchFire** is an open-access, GPU-accelerated wildfire simulator built on a differentiable Cellular Automata (CA) model in PyTorch. It runs high-resolution wildfire simulations in milliseconds and supports gradient-based parameter calibration directly against observed fire perimeters.

**Companion data pipeline — [FireDataForge](https://github.com/xiazeyu/FireDataForge):** Given an MTBS Event ID, FireDataForge retrieves and aligns 11 wildfire data sources (perimeters, weather, fuels, terrain, satellite imagery) onto a common grid as `.npz` arrays ready for `pytorchfire.load_event`.

## Getting Started

### Notebooks

- Wildfire Prediction: [examples/prediction.ipynb](https://github.com/xiazeyu/PyTorchFire/blob/main/examples/prediction.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xiazeyu/PyTorchFire/blob/main/examples/prediction.ipynb)
- Parameter Calibration: [examples/calibration.ipynb](https://github.com/xiazeyu/PyTorchFire/blob/main/examples/calibration.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xiazeyu/PyTorchFire/blob/main/examples/calibration.ipynb)

### Installation

```shell
pip install pytorchfire                    # minimal
pip install 'pytorchfire[examples]'        # with example dependencies (tqdm, h5py, etc.)
pip install 'pytorchfire[firedataforge]'   # with the FireDataForge data pipeline (>=0.3)
```

### Quick Start

Simulation:

```python
from pytorchfire import WildfireModel

model = WildfireModel().cuda()
# model.reset(seed=seed)
for _ in range(100):
    model.compute()
```

Calibration (subclass [`BaseTrainer`](https://pytorchfire.readthedocs.io/en/latest/reference/trainer/) to supply your own target and data loop):

```python
from pytorchfire import WildfireModel, BaseTrainer

model = WildfireModel()
trainer = BaseTrainer(model)
trainer.train()
trainer.evaluate()
```

### Real Fires via FireDataForge

Generate an event with FireDataForge (`firedataforge CA3432611848120191010`), then load it directly — reading event outputs needs no extra dependencies beyond base PyTorchFire:

```python
import torch
from pytorchfire import load_event

event = load_event('output/CA3432611848120191010')
model = event.build_model(device='cuda' if torch.cuda.is_available() else 'cpu')
for _ in range(100):
    model.compute()

target = event.target()  # [H, W] bool observed final perimeter
```

Runnable scripts (`firedataforge_calibration.py` requires `tqdm`; `--plot` requires `matplotlib`):

- [examples/firedataforge_simulate.py](https://github.com/xiazeyu/PyTorchFire/blob/main/examples/firedataforge_simulate.py)
- [examples/firedataforge_calibration.py](https://github.com/xiazeyu/PyTorchFire/blob/main/examples/firedataforge_calibration.py)

```shell
python examples/firedataforge_simulate.py /path/to/output/CA3432611848120191010
python examples/firedataforge_calibration.py /path/to/output/CA3432611848120191010 --device cuda:0
```

## Documentation & Dataset

- **API Documentation:** [Read the Docs](https://pytorchfire.readthedocs.io/)
- **Dataset:** [Mendeley Data (doi:10.17632/nx2wsksp9k.2)](https://doi.org/10.17632/nx2wsksp9k.2)

## Citation

```bibtex
@article{xia2025pytorchfire,
 author = {Zeyu Xia and Sibo Cheng},
 copyright = {CC BY 4.0},
 doi = {10.1016/j.envsoft.2025.106401},
 issn = {1364-8152},
 journal = {Environmental Modelling & Software},
 keywords = {Wildfire simulation, Differentiable Cellular Automata, PyTorch-based software, Parallel computing techniques, GPU-acceleration},
 language = {English},
 month = {4},
 pages = {106401},
 title = {PyTorchFire: A GPU-accelerated wildfire simulator with Differentiable Cellular Automata},
 url = {https://www.sciencedirect.com/science/article/pii/S1364815225000854},
 volume = {188},
 year = {2025}
}
```

If you use the FireDataForge integration ([`pytorchfire.firedataforge`](https://github.com/xiazeyu/PyTorchFire/blob/main/pytorchfire/firedataforge.py)), please also cite FireDataForge ([doi:10.1109/IRI69576.2026.00103](https://doi.org/10.1109/IRI69576.2026.00103); Green OA: [arXiv:2606.21198](https://arxiv.org/abs/2606.21198)):

```bibtex
@inproceedings{xia2026firedataforge,
    address = {Seattle, WA, USA},
    archiveprefix = {arXiv},
    author = {Zeyu Xia and Lexie Chen and Ye Liu and Huilin Huang},
    booktitle = {2026 IEEE International Conference on Information Reuse and Integration for Data Science (IEEE IRI 2026)},
    doi = {10.1109/IRI69576.2026.00103},
    eprint = {2606.21198},
    keywords = {Wildfire research, Geospatial data fusion, Fire behavior simulation, Data reuse, Information retrieval},
    language = {English},
    month = jul,
    pages = {528--531},
    primaryclass = {cs.CE},
    publisher = {IEEE},
    title = {FireDataForge: A Unified Framework for Multi-Source Wildfire Data Retrieval and Integration},
    year = {2026}
}
```

## License

MIT License — see [LICENSE](https://github.com/xiazeyu/PyTorchFire/blob/main/LICENSE).

## Contact

- Zeyu Xia — [zeyu.xia@virginia.edu](mailto:zeyu.xia@virginia.edu)
- Sibo Cheng — [sibo.cheng@enpc.fr](mailto:sibo.cheng@enpc.fr)
