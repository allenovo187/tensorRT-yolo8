#!/usr/bin/env python3
import os
import xml.etree.ElementTree as ET
import shutil
from pathlib import Path
import random
from tqdm import tqdm

CLASS_NAMES = [
    'crazing', 'inclusion', 'patches', 
    'pitted_surface', 'rolled-in_scale', 'scratches'
]
SRC_IMAGES  = Path("data/NEU-DET/IMAGES")
SRC_ANNOTS  = Path("data/NEU-DET/ANNOTATIONS")
DST_ROOT    = Path("data/neu-det-yolo")
TRAIN_RATIO = 0.85
SEED        = 42

def clamp(v):
    return max(0.0, min(1.0, v))

def convert_bbox(size, box):
    dw, dh = 1.0 / size[0], 1.0 / size[1]
    x = ((box[0] + box[1]) / 2.0) * dw
    y = ((box[2] + box[3]) / 2.0) * dh
    w = (box[1] - box[0]) * dw
    h = (box[3] - box[2]) * dh
    return clamp(x), clamp(y), clamp(w), clamp(h)

def parse_xml(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)
    if w == 0 or h == 0:
        return None, f"Invalid size in {xml_path}"
    
    objs = []
    for obj in root.iter('object'):
        cls_name = obj.find('name').text.strip().lower()
        if cls_name not in CLASS_NAMES:
            continue
        cls_id = CLASS_NAMES.index(cls_name)
        
        bbox = obj.find('bndbox')
        xmin = float(bbox.find('xmin').text)
        xmax = float(bbox.find('xmax').text)
        ymin = float(bbox.find('ymin').text)
        ymax = float(bbox.find('ymax').text)
        
        xmin, xmax = max(0, xmin), min(w, xmax)
        ymin, ymax = max(0, ymin), min(h, ymax)
        if xmax <= xmin or ymax <= ymin:
            continue
            
        bb = convert_bbox((w, h), (xmin, xmax, ymin, ymax))
        objs.append((cls_id, *bb))
    
    return objs, None

def main():
    random.seed(SEED)
    
    if DST_ROOT.exists():
        shutil.rmtree(DST_ROOT)
    for split in ['train', 'val']:
        (DST_ROOT / 'images' / split).mkdir(parents=True)
        (DST_ROOT / 'labels' / split).mkdir(parents=True)
    
    samples = []
    for img_path in sorted(SRC_IMAGES.glob("*.jpg")):
        xml_path = SRC_ANNOTS / (img_path.stem + ".xml")
        if not xml_path.exists():
            print(f"[WARN] Missing annotation for {img_path.name}, skip.")
            continue
        
        objs, err = parse_xml(xml_path)
        if err:
            print(f"[WARN] {err}, skip.")
            continue
        if len(objs) == 0:
            print(f"[WARN] No valid objects in {xml_path.name}, skip.")
            continue
        
        samples.append((img_path, xml_path, objs))
    
    print(f"[INFO] Total valid samples: {len(samples)}")
    
    random.shuffle(samples)
    split_idx = int(len(samples) * TRAIN_RATIO)
    train_set = samples[:split_idx]
    val_set   = samples[split_idx:]
    
    def write_split(data, split_name):
        for img_path, xml_path, objs in tqdm(data, desc=f"Writing {split_name}"):
            dst_img = DST_ROOT / 'images' / split_name / img_path.name
            shutil.copy(img_path, dst_img)
            dst_label = DST_ROOT / 'labels' / split_name / (img_path.stem + ".txt")
            with open(dst_label, 'w') as f:
                for obj in objs:
                    f.write(f"{obj[0]} {obj[1]:.6f} {obj[2]:.6f} {obj[3]:.6f} {obj[4]:.6f}\n")
    
    write_split(train_set, 'train')
    write_split(val_set, 'val')
    
    yaml_path = DST_ROOT / "neu_det.yaml"
    with open(yaml_path, 'w') as f:
        f.write(f"""path: {DST_ROOT.resolve()}  # dataset root dir
        train: images/train
        val: images/val
        nc: {len(CLASS_NAMES)}
        names: {CLASS_NAMES}
        """)
    
    print(f"[DONE] Dataset ready at {DST_ROOT}")
    print(f"       Train: {len(train_set)}, Val: {len(val_set)}")

if __name__ == "__main__":
    main()