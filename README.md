# WaveletFusion

**Enhancing plant leaf disease classification with multi-scale feature extraction and explainable AI**

[![Paper](https://img.shields.io/badge/Paper-ESWA%202025-blue)](https://doi.org/10.1016/j.eswa.2025.127947)
![Python](https://img.shields.io/badge/Python-3.10-3776AB)
![Framework](https://img.shields.io/badge/Framework-PyTorch-EE4C2C)

Lakshmi Srinivas Panchananam, Praveen Kumar Chandaliya, Zahid Akhtar, Kishor Upla, Raghavendra Ramachandra
*Expert Systems With Applications*, 285 (2025) 127947

[Paper](https://doi.org/10.1016/j.eswa.2025.127947) | [Results](results/README.md) | [Weights](../../releases) | [Datasets](docs/DATASETS.md)

## Overview
WaveletFusion adds grayscale, Discrete Wavelet Transform (DWT) and Stationary Wavelet Transform (SWT) information to a ResNet-18 encoder-decoder for plant leaf disease classification, and explains predictions with Grad-CAM, LIME and t-SNE.

## Architecture
RGB image (3x256x256) -> ResNet-18 encoder -> wavelet and grayscale fusion -> five-block decoder -> ResNet-18 classifier.

| Input | Transform | Channels | Fused with |
|---|---|---|---|
| SWT | Haar, level 1: cA, cH, cV, cD | 4 | Encoder layer 4 |
| DWT | Haar, level 1: cA, cH | 2 | Encoder layer 3 |
| Grayscale | Luminance | 1 | Encoder layer 2 |

The ResNet-18 backbones are initialised with ImageNet weights.

## Results
| Dataset | Classes | Accuracy (%) | F1 (%) |
|---|---|---|---|
| [PlantVillage](results/PlantVillage/README.md) | 38 | 99.19 | 99.19 |
| [New Plant Diseases](results/NewPlantDiseases/README.md) | 38 | 99.15 | 99.15 |
| [Embrapa](results/Embrapa/README.md) | 93 | 90.85 | 90.79 |
| [Plant Disease Recognition](results/PlantDiseaseRecognition/README.md) | 3 | 98.79 | 98.80 |
| [Grape Disease](results/Grape/README.md) | 4 | 99.76 | 99.77 |
| [Augmented Grapevine](results/GrapeAugumented/README.md) | 4 | 99.93 | 99.93 |
| [Tomato Leaf Disease](results/Tomato/README.md) | 10 | 98.44 | 98.45 |

Values are as reported in the paper (76/24 split). See [all results](results/README.md) for three-fold and cross-dataset values.

## Installation
```bash
git clone <this-repository-url>
cd WaveletFusion
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Training
Arrange a dataset with one folder per class, then edit the block at the top of `waveletfusion.py`:

| Setting | Meaning |
|---|---|
| `DATASET_NAME` | Name used in output files |
| `NUM_CLASSES` | Number of class folders |
| `DATA_DIR` | Training data folder |
| `TEST_FOLDER` | Images to explain, named `<class>.jpg` |
| `OUTPUT_DIR` | Where checkpoints and results are written |

```bash
python waveletfusion.py
```

Training uses 256x256 inputs, no data augmentation, batch size 16, 30 epochs, cross-entropy loss and Adam (learning rate 0.001, weight decay 1e-5). The script performs three runs with a 76/24 split, each validating on a different 24% of the data.

**Tips**
- Use a new, empty `OUTPUT_DIR` for each run. Existing checkpoints are resumed, but the data split is drawn again.
- `RUN_MERGE` moves files, so use it only on a copy of your data.

## Pretrained weights
Download from the [Releases page](../../releases), with the matching class list.

```python
import torch
import waveletfusion as wf

wf.NUM_CLASSES = 38                      # classes of the chosen dataset
model = wf.UNetResNet18()
ckpt = torch.load("WaveletFusion_PlantVillage_38classes.pth", map_location="cpu")
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
```

## Repository structure
```
waveletfusion.py     model, training, evaluation and explainability
requirements.txt
docs/                dataset information
results/             tables and figures for each dataset
```

## Citation
```bibtex
@article{panchananam2025waveletfusion,
  title   = {WaveletFusion: enhancing plant leaf disease classification with multi-scale feature extraction and explainable AI},
  author  = {Panchananam, Lakshmi Srinivas and Chandaliya, Praveen Kumar and Akhtar, Zahid and Upla, Kishor and Ramachandra, Raghavendra},
  journal = {Expert Systems with Applications},
  volume  = {285},
  pages   = {127947},
  year    = {2025},
  doi     = {10.1016/j.eswa.2025.127947}
}
```

## Contact
Please open an issue in this repository.
