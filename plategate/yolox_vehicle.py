import os
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any

import cv2
import numpy as np
import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(THIS_DIR)   # Parent directory
YOLOX_DIR = os.path.join(PROJECT_ROOT, "YOLOX")

import sys
if YOLOX_DIR not in sys.path:
    sys.path.insert(0, YOLOX_DIR)

from yolox.exp import get_exp
from yolox.utils import postprocess


# COCO vehicle class IDs
# Includes car, motorcycle, bus, truck,
# because SUVs / trucks may be classified differently
VEHICLE_CLASS_IDS = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# YOLOX model config mapping: weight name -> exp file name
YOLOX_MODEL_MAP = {
    "yolox_nano": "yolox_nano",
    "yolox_tiny": "yolox_tiny",
    "yolox_s": "yolox_s",
    "yolox_m": "yolox_m",
    "yolox_l": "yolox_l",
    "yolox_x": "yolox_x",
    "yolox_darknet": "yolox_darknet",
}


def infer_exp_from_ckpt(ckpt_path: str, yolox_dir: str) -> Optional[str]:
    """
    Automatically infer the corresponding YOLOX exp config file
    from the checkpoint filename.

    Example:
        yolox_m.pth -> exps/default/yolox_m.py
    """
    if not ckpt_path:
        return None
    
    ckpt_name = os.path.basename(ckpt_path)
    ckpt_stem = os.path.splitext(ckpt_name)[0]  # Remove ".pth"
    
    # Try exact match
    if ckpt_stem in YOLOX_MODEL_MAP:
        exp_name = YOLOX_MODEL_MAP[ckpt_stem]
        return os.path.join(yolox_dir, "exps", "default", f"{exp_name}.py")
    
    # Try fuzzy match (e.g. yolox_m_coco.pth)
    for key in YOLOX_MODEL_MAP:
        if ckpt_stem.startswith(key):
            exp_name = YOLOX_MODEL_MAP[key]
            return os.path.join(yolox_dir, "exps", "default", f"{exp_name}.py")
    
    return None


@dataclass
class VehicleDet:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    cls_id: int = 2        # Class ID
    cls_name: str = "car"  # Class name

    @property
    def w(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(0.0, self.y2 - self.y1)


def _preprocess_yolox(image_bgr: np.ndarray, input_size: Tuple[int, int]) -> Tuple[np.ndarray, float]:
    """
    Resize + pad (letterbox) like YOLOX, return (chw_rgb_float32, ratio)
    """
    h, w = image_bgr.shape[:2]
    inp_h, inp_w = input_size

    r = min(inp_h / h, inp_w / w)
    resized = cv2.resize(image_bgr, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)

    padded = np.full((inp_h, inp_w, 3), 114, dtype=np.uint8)
    padded[:resized.shape[0], :resized.shape[1]] = resized

    # BGR -> RGB, HWC -> CHW
    padded = padded[:, :, ::-1].astype(np.float32)
    padded = np.transpose(padded, (2, 0, 1))
    padded = np.ascontiguousarray(padded)

    return padded, r


@torch.no_grad()
def detect_cars_yolox(
    image_path: str,
    conf_thre: float = 0.25,
    nms_thre: float = 0.45,
    min_wh_ratio: Tuple[float, float] = (0.0, 0.0),   # (min_w_ratio, min_h_ratio)
    exp_file: Optional[str] = None,
    ckpt_path: Optional[str] = None,
    input_size: Tuple[int, int] = (640, 640),
    device: Optional[str] = None,
    save_path: Optional[str] = None,
    draw: bool = True,
) -> List[Dict[str, Any]]:
    """
    Detect vehicles (car, motorcycle, bus, truck).

    Returns a list (possibly multiple vehicles):
        [
          {
            "x1": ..., "y1": ..., "x2": ..., "y2": ...,
            "score": ..., "cls_id": ..., "cls_name": ...
          },
          ...
        ]

    Parameters:
    - image_path: image path (relative or absolute)
    - conf_thre, nms_thre: YOLOX postprocess thresholds
    - min_wh_ratio: (min_width_ratio, min_height_ratio) relative to original image size
                     e.g. (0.3, 0.4)
    - exp_file: YOLOX exp config file path
                (defaults to YOLOX/exps/default/yolox_s.py)
    - ckpt_path: model checkpoint path
                 (defaults to YOLOX/weights/yolox_s.pth)
    - input_size: inference input size
    - device: "cuda" or "cpu" (auto if None)
    - save_path: output image path with drawn boxes
                 (auto-generate *_yolox_car.jpg if None)
    - draw: whether to draw bounding boxes and save the image
    """

    # 1) Resolve paths (works when running from any directory)
    img_path_abs = image_path if os.path.isabs(image_path) else os.path.join(PROJECT_ROOT, image_path)
    if not os.path.exists(img_path_abs):
        raise FileNotFoundError(f"Image not found: {img_path_abs}")

    # Handle checkpoint path
    if ckpt_path is None:
        ckpt_path = os.path.join(YOLOX_DIR, "weights", "yolox_s.pth")
    elif not os.path.isabs(ckpt_path):
        ckpt_path = os.path.join(PROJECT_ROOT, ckpt_path)

    # Handle exp_file: infer automatically if not provided
    if exp_file is None:
        inferred_exp = infer_exp_from_ckpt(ckpt_path, YOLOX_DIR)
        if inferred_exp and os.path.exists(inferred_exp):
            exp_file = inferred_exp
            print(f"[YOLOX] Auto-inferred exp_file: {os.path.basename(exp_file)}")
        else:
            exp_file = os.path.join(YOLOX_DIR, "exps", "default", "yolox_s.py")
    elif not os.path.isabs(exp_file):
        exp_file = os.path.join(PROJECT_ROOT, exp_file)

    if not os.path.exists(exp_file):
        raise FileNotFoundError(f"exp_file not found: {exp_file}")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"ckpt_path not found: {ckpt_path}")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # 2) Read image
    img_bgr = cv2.imread(img_path_abs)
    if img_bgr is None:
        raise RuntimeError(f"Failed to read image: {img_path_abs}")
    H, W = img_bgr.shape[:2]

    # 3) Build model and load weights
    exp = get_exp(exp_file, None)
    model = exp.get_model()
    model.eval()

    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
    model.to(device)

    # 4) Preprocess + inference
    img_in, ratio = _preprocess_yolox(img_bgr, input_size=input_size)
    img_tensor = torch.from_numpy(img_in).unsqueeze(0).to(device)

    outputs = model(img_tensor)

    # 5) Postprocess
    outputs = postprocess(
        outputs,
        num_classes=exp.num_classes,
        conf_thre=conf_thre,
        nms_thre=nms_thre,
        class_agnostic=True,
    )

    det = outputs[0]
    if det is None:
        # No detections
        if draw:
            pass
        return []

    det = det.detach().cpu().numpy()

    # Support two common output formats
    if det.shape[1] == 7:
        x1, y1, x2, y2 = det[:, 0], det[:, 1], det[:, 2], det[:, 3]
        obj_conf, cls_conf, cls_id = det[:, 4], det[:, 5], det[:, 6].astype(int)
        score = obj_conf * cls_conf
    else:
        x1, y1, x2, y2 = det[:, 0], det[:, 1], det[:, 2], det[:, 3]
        score = det[:, 4]
        cls_id = det[:, 5].astype(int)

    # 6) Keep only vehicle classes
    vehicle_mask = np.isin(cls_id, list(VEHICLE_CLASS_IDS.keys()))
    x1 = x1[vehicle_mask]
    y1 = y1[vehicle_mask]
    x2 = x2[vehicle_mask]
    y2 = y2[vehicle_mask]
    score = score[vehicle_mask]
    cls_id = cls_id[vehicle_mask]

    if len(score) == 0:
        return []

    # 7) Scale boxes back to original image coordinates
    x1 = x1 / ratio
    y1 = y1 / ratio
    x2 = x2 / ratio
    y2 = y2 / ratio

    # 8) Filter by width/height ratio thresholds
    min_w_ratio, min_h_ratio = min_wh_ratio
    min_w_px = float(min_w_ratio) * W
    min_h_px = float(min_h_ratio) * H

    cars: List[VehicleDet] = []
    for i in range(len(score)):
        cid = int(cls_id[i])
        det_i = VehicleDet(
            x1=float(x1[i]),
            y1=float(y1[i]),
            x2=float(x2[i]),
            y2=float(y2[i]),
            score=float(score[i]),
            cls_id=cid,
            cls_name=VEHICLE_CLASS_IDS.get(cid, "unknown"),
        )
        if det_i.w >= min_w_px and det_i.h >= min_h_px:
            cars.append(det_i)

    # 9) Draw bounding boxes and save image
    if draw:
        out_img = img_bgr.copy()

        for idx, c in enumerate(cars):
            p1 = (int(round(c.x1)), int(round(c.y1)))
            p2 = (int(round(c.x2)), int(round(c.y2)))
            cv2.rectangle(out_img, p1, p2, (0, 255, 0), 2)
            cv2.putText(
                out_img,
                f"{c.cls_name} {c.score:.2f}",
                (p1[0], max(0, p1[1] - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        if save_path is None:
            base, ext = os.path.splitext(img_path_abs)
            save_path = f"{base}_yolox_car{ext if ext else '.jpg'}"
        else:
            save_path = save_path if os.path.isabs(save_path) else os.path.join(PROJECT_ROOT, save_path)

        cv2.imwrite(save_path, out_img)

    # 10) Return results as list of dicts
    results: List[Dict[str, Any]] = []
    for c in cars:
        results.append(
            {
                "x1": c.x1,
                "y1": c.y1,
                "x2": c.x2,
                "y2": c.y2,
                "score": c.score,
                "cls_id": c.cls_id,
                "cls_name": c.cls_name,
            }
        )
    return results


def main():
    # Example: run under ~/projects/test_deepseek_ocr/
    # python run_yolox_car.py
    img = "images/IMG_01.jpg"

    cars = detect_cars_yolox(
        image_path=img,
        conf_thre=0.25,
        nms_thre=0.45,
        min_wh_ratio=(0.3, 0.4),   # Example: width >= 30%, height >= 40% of original image
        save_path="images/IMG_01_yolox_car.jpg",
        draw=True,
    )

    print("[RESULT] Vehicles:")
    for i, c in enumerate(cars):
        print(
            f"  #{i} [{c['cls_name']}]: x1={c['x1']:.1f}, y1={c['y1']:.1f}, "
            f"x2={c['x2']:.1f}, y2={c['y2']:.1f}, score={c['score']:.3f}"
        )
    print(f"[DONE] total={len(cars)}")


if __name__ == "__main__":
    main()
