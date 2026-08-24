import os
#nohup python train.py > cd3.log 2>&1 &

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import matplotlib
matplotlib.use("Agg")

from ultralytics import YOLO

model = YOLO('/home/fyu7/My_project/YOLO/models/yolo26l.pt')

model.train(cfg='/home/fyu7/My_project/YOLO/MADM/ultralytics/train_config_cd3.yaml')