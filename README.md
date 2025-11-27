````markdown
# Robot Detect – Training RetinaNet on Custom Data

This project trains a **Detectron2** model on a custom dataset with annotations stored in `labels.csv`.  
The model detects objects on images and outputs **bounding boxes** and **class labels**.

---

## Requirements

- Python 3.8+
- PyTorch
- Detectron2
- Extra Python packages:

```text
pandas
opencv-python
tensorboard
tensorboardX
```
````

## Directory Structure

Typical project layout:

```text
.
├── img/                # images: 1.png, 10.png, 100.png, ...
├── labels.csv          # annotations (bounding boxes + class names)
├── robot-detect.py     # main training script
└── output_my_objects/  # training outputs (models, logs) – generated automatically
```

- **`img/`** – directory with image files (`.png` / `.jpg`). Upload what you need.
- **`labels.csv`** – annotation file for all images. Example added, upload what you need.
- **`robot-detect.py`** – script that:

  - loads `labels.csv`,
  - registers the dataset in Detectron2,
  - configures the RetinaNet model,
  - runs training and saves results to `output_my_objects/`.

- **`output_my_objects/`** – created during training; contains:

  - trained model weights (`model_final.pth` and intermediate checkpoints),
  - TensorBoard logs,
  - training configuration (`config.yaml`).

---

## `labels.csv` Format

Example expected format (one bounding box per row):

```text
filename,x_min,y_min,x_max,y_max,class_name
1.png,34,50,120,200,robot
1.png,140,60,220,210,robot
10.png,15,40,80,190,background_object
...
```

---

## RetinaNet Configuration (Detectron2)

The model is based on a configuration from the **Detectron2 Model Zoo**:

```python
from detectron2 import model_zoo
from detectron2.config import get_cfg

cfg = get_cfg()
cfg.merge_from_file(
    model_zoo.get_config_file("COCO-Detection/retinanet_R_50_FPN_1x.yaml")
)
```

Key parameters typically customized in the script:

- `cfg.DATASETS.TRAIN` / `cfg.DATASETS.TEST` – registered dataset names,
- `cfg.DATALOADER.NUM_WORKERS` – number of data loading workers,
- `cfg.SOLVER.IMS_PER_BATCH` – batch size,
- `cfg.SOLVER.BASE_LR` – learning rate,
- `cfg.SOLVER.MAX_ITER` – number of training iterations,
- `cfg.MODEL.RETINANET.NUM_CLASSES` – number of classes (must match the number of unique `class_name` values in `labels.csv`),
- `cfg.OUTPUT_DIR` – output directory for training results (`output_my_objects`).

---

## Running Training

```bash
python robot-detect.py
```

The script should:

1. Load data from `img/` and `labels.csv`,
2. Register the dataset in Detectron2 (e.g. via `register_coco_instances` or a custom loader),
3. Configure the RetinaNet model with the chosen settings,
4. Start training and save outputs to `output_my_objects/`.

---

## Monitoring Training with TensorBoard

During training, logs are written to `output_my_objects/`.

To visualize training curves (loss, learning rate, etc.), run:

```bash
tensorboard --logdir ./output_my_objects
```

Then open the URL printed in the terminal (e.g. `http://localhost:6006/`) in your browser.

---

## Inference / Using the Trained Model

After training completes, the latest weights are stored in:

```text
output_my_objects/model_final.pth
```

Example code to load the model and run inference on a single image:

```python
import cv2
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2 import model_zoo

cfg = get_cfg()
cfg.merge_from_file(
    model_zoo.get_config_file("COCO-Detection/retinanet_R_50_FPN_1x.yaml")
)
cfg.MODEL.WEIGHTS = "output_my_objects/model_final.pth"
cfg.MODEL.RETINANET.NUM_CLASSES = <NUM_CLASSES>  # set to the number of classes
cfg.MODEL.SCORE_THRESH_TEST = 0.5

predictor = DefaultPredictor(cfg)

image = cv2.imread("img/1.png")
outputs = predictor(image)

print(outputs["instances"].pred_boxes)
print(outputs["instances"].pred_classes)
```

---
