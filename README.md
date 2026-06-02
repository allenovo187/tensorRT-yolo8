# TensorRT YOLOv8 部署
## 数据集

[NEU-DET](http://faculty.neu.edu.cn/songkechen/zh_CN/zhym/263269/list/index.htm) — 6 类钢材表面

## 运行流程

### 1. 准备数据集

将原始 NEU-DET 数据集放到 `data/NEU-DET/` 下，目录结构：

然后转换为 YOLO 格式：

```bash
pip install tqdm
python scripts/prepare_data.py
```

会在 `data/neu-det-yolo/` 生成训练/验证集划分和 `neu_det.yaml` 配置文件。

### 2. 训练

```bash
pip install ultralytics torch
python scripts/train_finetune.py
```
权重保存在 `runs/detect/` 下。

### 3. 导出 ONNX

修改 `scripts/export_deploy.py` 中的 `PT_PATH` 为最佳权重路径，然后：

```bash
python scripts/export_deploy.py
```

### 4. 构建 TensorRT Engine

```bash
mkdir build && cd build
cmake .. && make
./build
```

**依赖**：CUDA Toolkit、TensorRT（10+）、OpenCV。

### 5. 推理

```bash
# 默认读取 test.jpg，也可以指定路径
./infer [engine_path] [image_nums] [image_path]
# 输出：result_batchX.jpg（带检测框）
```

### 6. 性能测试（可选）

```bash
./benchmark [engine_path] [image_nums] [image_path] [warmup] [iters]
```
