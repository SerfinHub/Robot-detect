# robot-detect.py

import os
import random
from typing import List, Dict, Tuple

import pandas as pd

from detectron2.utils.logger import setup_logger
setup_logger()

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.structures import BoxMode

from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.engine import DefaultTrainer
from detectron2.evaluation import COCOEvaluator

from detectron2.engine import DefaultTrainer
from detectron2.utils.events import TensorboardXWriter


CSV_PATH = "/home/pietrek/Downloads/detectron-training-data/labels_my-project-name_2025-12-12-01-02-58.csv"
IMAGES_ROOT = "/home/pietrek/Downloads/detectron-training-data/lebeled"

DATASET_TRAIN = "my_objects_train"
DATASET_VAL = "my_objects_val"

OUTPUT_DIR = "/home/pietrek/Downloads/detectron-training-data/output"

VAL_SPLIT = 0.2          # 20% obrazów na walidację
FORCE_CPU = False


def load_csv_annotations(csv_path: str, images_root: str) -> Tuple[List[Dict], List[str]]:
    """
    Czyta CSV i zwraca:
      - listę rekordów Detectron2 (dataset_dicts)
      - listę nazw klas (thing_classes)
    """
    df = pd.read_csv(csv_path)

    # Usuwamy ewentualne rekordy bez nazwy pliku / klasy
    df = df.dropna(subset=["image_name", "label_name"])

    # Klasy + mapowanie nazwa -> ID
    class_names = sorted(df["label_name"].unique().tolist())
    class_to_id = {name: i for i, name in enumerate(class_names)}

    dataset_dicts: List[Dict] = []

    # Grupowanie po nazwie pliku
    for img_id, (image_name, group) in enumerate(df.groupby("image_name")):
        height = int(group["image_height"].iloc[0])
        width = int(group["image_width"].iloc[0])

        record: Dict = {
            "file_name": os.path.join(images_root, image_name),
            "image_id": img_id,
            "height": height,
            "width": width,
            "annotations": [],
        }

        for _, row in group.iterrows():
            x = float(row["bbox_x"])
            y = float(row["bbox_y"])
            w = float(row["bbox_width"])
            h = float(row["bbox_height"])
            label = row["label_name"]

            ann = {
                "bbox": [x, y, w, h],
                "bbox_mode": BoxMode.XYWH_ABS,
                "category_id": class_to_id[label],
                "iscrowd": 0,
            }
            record["annotations"].append(ann)

        dataset_dicts.append(record)

    return dataset_dicts, class_names


def register_datasets() -> None:
    dataset_dicts, class_names = load_csv_annotations(CSV_PATH, IMAGES_ROOT)

    # Losowy podział na train / val
    random.seed(42)
    random.shuffle(dataset_dicts)
    n_total = len(dataset_dicts)
    n_val = max(1, int(VAL_SPLIT * n_total))
    val_dicts = dataset_dicts[:n_val]
    train_dicts = dataset_dicts[n_val:]

    print(f"[DATA] total images: {n_total}, train: {len(train_dicts)}, val: {len(val_dicts)}")
    print(f"[DATA] classes ({len(class_names)}): {class_names}")

    def get_train():
        return train_dicts

    def get_val():
        return val_dicts

    DatasetCatalog.register(DATASET_TRAIN, get_train)
    DatasetCatalog.register(DATASET_VAL, get_val)

    MetadataCatalog.get(DATASET_TRAIN).set(thing_classes=class_names)
    MetadataCatalog.get(DATASET_VAL).set(thing_classes=class_names)


class TrainerWithVal(DefaultTrainer):
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        from detectron2.evaluation import COCOEvaluator

        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        os.makedirs(output_folder, exist_ok=True)
        return COCOEvaluator(dataset_name, cfg, False, output_folder)

    def build_writers(self):
        """
        Dodajemy TensorboardXWriter obok standardowych writerów.
        To jest METODA INSTANCJI, więc używamy self, a nie @classmethod.
        """
        writers = super().build_writers()
        writers.append(TensorboardXWriter(self.cfg.OUTPUT_DIR))
        return writers



def setup_cfg(num_classes: int):
    cfg = get_cfg()
    cfg.merge_from_file(
        model_zoo.get_config_file("COCO-Detection/retinanet_R_50_FPN_1x.yaml")
    )

    cfg.DATASETS.TRAIN = (DATASET_TRAIN,)
    cfg.DATASETS.TEST = (DATASET_VAL,)
    cfg.DATALOADER.NUM_WORKERS = 2

    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
        "COCO-Detection/retinanet_R_50_FPN_1x.yaml"
    )
    cfg.SOLVER.IMS_PER_BATCH = 4
    cfg.SOLVER.BASE_LR = 0.00025
    cfg.SOLVER.MAX_ITER = 1000
    cfg.SOLVER.STEPS = []
    cfg.SOLVER.CHECKPOINT_PERIOD = 20
    cfg.MODEL.RETINANET.NUM_CLASSES = num_classes
    cfg.MODEL.RETINANET.SCORE_THRESH_TEST = 0.5

    cfg.TEST.EVAL_PERIOD = 20

    if FORCE_CPU:
        cfg.MODEL.DEVICE = "cpu"

    cfg.OUTPUT_DIR = OUTPUT_DIR
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    return cfg


def main():
    register_datasets()

    metadata = MetadataCatalog.get(DATASET_TRAIN)
    class_names = metadata.thing_classes
    num_classes = len(class_names)

    cfg = setup_cfg(num_classes)

    trainer = TrainerWithVal(cfg)
    trainer.resume_or_load(resume=False)
    trainer.train()


if __name__ == "__main__":
    main()
