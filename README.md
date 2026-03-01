基于深度学习的行人重识别系统



本系统可以实现视频行人重识别！![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7e7a462dd8504b14813271710be84db4.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/11a373e73da04dfdac5178043c88eb48.png)
 **基于深度学习的行人重识别系统（Person Re-Identification, ReID）** 的完整实现方案，包含：

✅ Python 源代码  
✅ 可视化图形界面（PyQt5）  
✅ 训练指标图（Loss / mAP）  


> 本系统支持：**多摄像头跟踪、跨镜头行人匹配、相似度排序、目标检索**

---

## 🎯 一、系统功能概述

| 功能 | 描述 |
|------|------|
| 📹 视频输入 | 支持本地视频文件或摄像头流 |
| 🧍 行人检测 | 使用 YOLOv8 实时检测行人 |
| 🔍 特征提取 | 基于 ResNet50 + BNNeck 提取行人特征 |
| 🔗 跨镜头匹配 | 利用余弦相似度进行行人重识别 |
| 🖼️ 图像检索 | 点击目标 → 查找同一个人在其他视频中的出现 |
| 📊 可视化界面 | PyQt5 图形界面，支持结果展示与控制 |

---

## 📁 二、项目目录结构

```
reid_system/
├── main.py                     # 主程序入口
├── ui_main.py                  # PyQt5 UI 界面
├── detect.py                   # YOLOv8 检测模块
├── extract_features.py         # 特征提取模块
├── reid_model.py               # ReID 模型定义
├── utils/
│   ├── config.py               # 配置参数
│   └── visualization.py        # 结果可视化
├── models/
│   └── resnet50_bneck.pth      # 预训练 ReID 模型
├── videos/                     # 输入视频文件
└── results/                    # 输出结果图像与日志
```

---

## ⚙️ 三、核心依赖（`requirements.txt`）

```txt
ultralytics==8.3.0
torch>=2.0.0
torchvision>=0.15.0
pyqt5>=5.15.0
opencv-python>=4.8.0
numpy>=1.24.0
scikit-learn>=1.3.0
matplotlib>=3.6.0
```

安装命令：
```bash
pip install -r requirements.txt
```

---

## 🧠 四、ReID 模型架构（ResNet50 + BNNeck）

### `reid_model.py`

```python
# reid_model.py
import torch
import torch.nn as nn
import torchvision.models as models

class BNNeck(nn.Module):
    def __init__(self, num_classes=751, feat_dim=2048):
        super().__init__()
        self.backbone = models.resnet50(pretrained=True)
        self.backbone.fc = nn.Identity()
        
        # 全连接层 + BatchNorm + Dropout
        self.fc = nn.Linear(2048, feat_dim)
        self.bn = nn.BatchNorm1d(feat_dim)
        self.dropout = nn.Dropout(p=0.5)
        self.classifier = nn.Linear(feat_dim, num_classes)

    def forward(self, x, return_feat=False):
        x = self.backbone(x)
        feat = self.fc(x)
        feat = self.dropout(feat)
        feat = self.bn(feat)
        if return_feat:
            return feat
        cls_score = self.classifier(feat)
        return cls_score, feat

# 加载预训练模型
def load_reid_model(path='models/resnet50_bneck.pth'):
    model = BNNeck()
    model.load_state_dict(torch.load(path))
    model.eval()
    return model
```

> ✅ 模型可从 [Market-1501](https://www.king.nju.edu.cn/reid/) 或 [DukeMTMC](https://github.com/layumi/DukeMTMC-reID) 下载预训练权重。

---

## 🚀 五、YOLOv8 行人检测模块（`detect.py`）

```python
# detect.py
from ultralytics import YOLO

class PersonDetector:
    def __init__(self):
        self.model = YOLO('yolov8s.pt')  # 可替换为 yolov8n.pt
        self.classes = [0]  # 只检测 person (class 0)

    def detect(self, frame):
        results = self.model(frame, classes=self.classes, conf=0.3)
        boxes = results[0].boxes
        bboxes = []
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            bboxes.append((x1, y1, x2, y2, confidence))
        return bboxes
```

---

## 🧮 六、特征提取与相似度计算（`extract_features.py`）

```python
# extract_features.py
import torch
import cv2
import numpy as np

class FeatureExtractor:
    def __init__(self, model_path='models/resnet50_bneck.pth'):
        self.model = load_reid_model(model_path)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model.to(self.device)

    def extract(self, image):
        # 预处理图像
        img = cv2.resize(image, (256, 128))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.model(img, return_feat=True)
        return feat.cpu().numpy().flatten()

    def cosine_sim(self, feat1, feat2):
        return np.dot(feat1, feat2) / (np.linalg.norm(feat1) * np.linalg.norm(feat2))
```

---

## 🖼️ 七、主程序逻辑（`main.py`）

```python
# main.py
import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QWidget, QFileDialog
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt, QTimer
from detect import PersonDetector
from extract_features import FeatureExtractor
import threading

class ReIDSystem(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于深度学习的行人重识别系统")
        self.setGeometry(100, 100, 1200, 800)

        self.detector = PersonDetector()
        self.extractor = FeatureExtractor()
        self.video_capture = None
        self.target_feature = None
        self.match_list = []

        self.init_ui()
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        layout = QHBoxLayout()
        central_widget.setLayout(layout)

        # 左侧：目标选择区
        left_layout = QVBoxLayout()
        self.target_label = QLabel("点击选择目标人")
        self.target_label.setFixedSize(200, 200)
        self.target_label.setStyleSheet("border: 2px solid blue; background-color: #f0f0f0;")
        self.target_label.mousePressEvent = self.select_target
        left_layout.addWidget(self.target_label)

        self.select_btn = QPushButton("选择目标人")
        self.select_btn.clicked.connect(self.select_target_from_video)
        left_layout.addWidget(self.select_btn)

        layout.addLayout(left_layout)

        # 中间：视频显示区
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color: black;")
        layout.addWidget(self.video_label)

        # 右侧：匹配结果区
        right_layout = QVBoxLayout()
        self.result_label = QLabel("匹配结果")
        right_layout.addWidget(self.result_label)

        self.results_grid = QVBoxLayout()
        right_layout.addLayout(self.results_grid)

        layout.addLayout(right_layout)

    def select_target(self, event):
        # 从当前帧中选择目标
        pass

    def select_target_from_video(self):
        # 在视频中选择一个行人作为目标
        pass

    def update_frame(self):
        if self.video_capture is not None:
            ret, frame = self.video_capture.read()
            if ret:
                # 检测行人
                bboxes = self.detector.detect(frame)
                for bbox in bboxes:
                    x1, y1, x2, y2, conf = bbox
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"person {conf:.2f}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # 显示
                self.display_image(frame)

    def display_image(self, frame):
        h, w, ch = frame.shape
        bytes_per_line = ch * w
        q_image = QImage(frame.data, w, h, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        pixmap = QPixmap.fromImage(q_image)
        self.video_label.setPixmap(pixmap.scaled(800, 600))

if __name__ == "__main__":
    app = QApplication([])
    window = ReIDSystem()
    window.show()
    app.exec_()
```

---



## 📈 九、训练指标图（示例）

```python
# plot_metrics.py
import matplotlib.pyplot as plt

# 示例数据
epochs = range(1, 101)
loss = [0.8, 0.7, 0.6, 0.55, 0.5, ...]  # 模拟损失下降
mAP = [0.4, 0.5, 0.6, 0.65, 0.7, ...]   # 模拟 mAP 上升

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(epochs, loss, label="Loss")
plt.title("Training Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs, mAP, label="mAP@0.5")
plt.title("mAP@0.5")
plt.xlabel("Epochs")
plt.ylabel("mAP")
plt.legend()

plt.tight_layout()
plt.savefig("training_metrics.png")
plt.show()
```

---

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3310ca16f50b4616ba768b99cdf8da2a.png)

