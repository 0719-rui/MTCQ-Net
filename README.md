# MTCQ-Net

**MTCQ-Net** is a lightweight transformer for photovoltaic defect detection. We tested inference on both a desktop PC and a Raspberry Pi 5 using images from Solar, PVEL-AD and PV-Multi-Defect. On the Solar test set, **MCTQ-l-R18** outperforms RT-DETR-L (HGNetv2-L) by **2.25 percentage points in mAP50**, **1.33 points in mAP50–95** and **7.41 points in recall** while using **26.1% fewer parameters** (24.26M vs. 32.81M).

Stopping at the first confident detection can leave a faint crack elsewhere on the panel undetected. MTCQ-Net estimates separate responses to defects and panel texture, then uses both to select one location for refinement in each 2 × 2 feature window. At decoder layer six, **dual-reference query correction (DRQC)** uses the difference between these responses to adjust each query and its top class score.

**Trajectory-conditioned Bayesian query fusion (TBQF)** tracks how each query evolves across decoder layers and uses that history to combine boxes and class probabilities. After layer three, **adaptive computation (AC)** checks the fused predictions against the local responses. This check and recent query updates determine whether each image needs three more layers. When selecting ranks for compression, we account for both detection errors and premature exits.

## Model variants

**MCTQ-n-HGNetv2-L** keeps the same HGNetv2-L backbone as RT-DETR-L and stays below 20M parameters on all three datasets. On PV-Multi-Defect, the parameter count drops from 32.82M to 19.66M, a **40.1% reduction**.

| Model | `SIZE` | `BACKBONE` | Solar (M) | PVEL-AD (M) | PV-Multi-Defect (M) |
|---|:---:|:---:|---:|---:|---:|
| RT-DETR-L (baseline) | — | HGNetv2-L | 32.81 | 32.83 | 32.82 |
| **MCTQ-l-R18** | `l` | `r18` | 24.26 | 25.05 | 25.09 |
| MCTQ-s-R18 | `s` | `r18` | 23.85 | 24.68 | 24.42 |
| MCTQ-n-R18 | `n` | `r18` | 22.88 | 23.36 | 23.13 |
| MCTQ-l-HGNetv2-L | `l` | `hg` | 24.49 | 24.49 | 24.49 |
| MCTQ-s-HGNetv2-L | `s` | `hg` | 22.06 | 21.96 | 22.00 |
| MCTQ-n-HGNetv2-L | `n` | `hg` | **19.70** | **19.71** | **19.66** |

Counts include all six decoder layers and are reported in millions before layer fusion. They vary with the number of classes and the ranks selected for each dataset. Early exit reduces computation per image without changing the parameter count.

## Quick start

All six variants share one model class, `MTCQNet`, and one [training script](train.py). Run the following commands in the repository root to install the dependencies and build the default model on CPU.

```bash
python -m pip install -r requirements.txt
python train.py --dry-run --size S --backbone R18
```

Without a local `data.yaml`, the dry run uses the five-class PV-Multi-Defect configuration. It requires no images or weights and prints the following summary.

```text
MCTQ-s-R18 | profile=pvmd | classes=5 | parameters=24,422,545
```

The CPU checks used Python 3.10, PyTorch 2.7.1, torchvision 0.22.1 and Ultralytics 8.4.104.

## Training

Set `DATA` in [train.py](train.py) to your dataset YAML. Choose a size and backbone, then run `python train.py`.

```python
SIZE = "s"        # n, s, l
BACKBONE = "r18"  # r18 (ResNet-18-VD) or hg (HGNetv2-L)
```

You can also select a variant from the command line. This example trains MCTQ-l-HGNetv2-L on one GPU.

```bash
python train.py --data data.yaml --size L --backbone hg --device 0 --batch 4
```

Use three-channel images with YOLO box labels and consecutive class IDs starting at zero. The dataset YAML should specify `path`, `train`, `val` and `names`. Run `python train.py --help` for all options.

### Python API and training settings

```python
from mtcq import train

if __name__ == "__main__":
    train(data="data.yaml", size="n", backbone="hg", device="cpu", workers=0)
```

Size and backbone names are case-insensitive. The script also accepts `HGNetv2-L` and `ResNet-18-VD`. Choose one device. Defaults include 640 px, batch 4, FP32, AdamW, up to 150 epochs and patience 15. Use a square input divisible by 32 with side length at least 128.

By default, training starts from random weights. The reported experiments started from trained parent detectors and used staged fine-tuning, with a separate transfer step for ResNet-18-VD.

### Dataset profiles and low-rank compression

For each dataset and size, [scales.json](mtcq/scales.json) lists the layers to compress and the rank for each layer. The HG variants compress selected backbone, neck and decoder matrices. The R18 variants replace the backbone and three input projections while retaining the selected neck and decoder ranks.

The original experiments selected ranks separately for each dataset. The training entry point matches **ordered class names** in the data YAML against [the three reference vocabularies](mtcq/model.py). It selects `pvel` for PVEL-AD (12 training classes), `solar` for Solar (4), or `pvmd` for PV-Multi-Defect (5). Unknown names use PVMD ranks. Use `--profile pvel`, `--profile solar` or `--profile pvmd` to override the ranks. Only the exact Solar vocabulary treats class 3 as panel area. All other vocabularies treat every class as a defect.

## Inference

Set `IMAGE` to a local image and `WEIGHTS` to the `best_state.pt` file from your training run. Run the example from the repository root.

```python
from pathlib import Path

from ultralytics.models.rtdetr import RTDETRPredictor
from mtcq import MTCQNet

IMAGE = r"path/to/panel.jpg"
WEIGHTS = r"runs/MCTQ-s-R18/weights/best_state.pt"

predictor = RTDETRPredictor(overrides={"imgsz": 640, "conf": 0.25, "save": False, "verbose": False})
predictor.setup_model(model=MTCQNet.from_weights(WEIGHTS), verbose=False)
result = predictor(source=IMAGE)[0]
result.update(boxes=result.boxes.data.clone())  # Clip boxes to the image bounds.

for detection in result.summary(decimals=3):
    print(detection["name"], detection["confidence"], detection["box"])
if len(result.boxes) == 0:
    print("No detections above the confidence threshold.")

output = result.save(filename=f"runs/predict/{Path(IMAGE).stem}_detected.jpg")
print("Saved", output)
```

The example prints the class, confidence and box coordinates in original image pixels for each detection above `0.25` confidence. It saves the annotated image to `runs/predict/`.

## Data and Model Availability

**The MTCQ-Net paper has not yet been published.** In future updates, we will share detailed experimental results and trained model weights for each dataset.

The datasets are available from the sources below and are not included in this repository.

- [Solar (clean-dirty solarPanel, version 7)](https://universe.roboflow.com/safa-jl78c/clean-dirty-solarpanel/dataset/7) — safa (2024), Roboflow Universe
- [PVEL-AD](https://github.com/binyisu/PVEL-AD) — Su, Zhou and Chen (2023)
- [PV-Multi-Defect](https://github.com/CCNUZFW/PV-Multi-Defect) — Li, Wang and Zhang (2023)

## License

The original contributions covered by the [MTCQ-Net Research License](LICENSE.md) are free to use for non-commercial research. Commercial use of those contributions requires the author's prior written authorization. The Ultralytics RT-DETR implementation is licensed under the [GNU AGPL v3](ULTRALYTICS-LICENSE.txt).
