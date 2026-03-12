from ultralytics import YOLO
import os
os.environ["QT_QPA_PLATFORM"] = "offscreen"

model = YOLO('/home/fyu7/My_project/YOLO/models/yolo26m.pt')
#model.train(data='coco.yaml', epochs=10)

# for param in model.model.model[0:5].parameters():
#     param.requires_grad = False

model.train(cfg='/home/fyu7/My_project/YOLO/MADM/ultralytics/train_config_madm.yaml')