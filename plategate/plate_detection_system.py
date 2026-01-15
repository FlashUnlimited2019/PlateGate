"""
车牌检测系统
============
1. 使用 YOLOX 检测图片中的汽车（如有多辆，选面积最大的）
2. 截取汽车区域图片
3. 使用 DeepSeek OCR 识别车牌号

临时文件保存在 ./tempfiles/YYYY-MM-DD/ 目录下
截取图片命名格式：YYYY-MM-DD-HH-MM-SS-XXXXXX.png
"""

import os
import random
import string
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import cv2

# 导入两个模块的函数
from plategate.yolox_vehicle import detect_cars_yolox
from plategate.ocr_deepseek import (
    load_deepseek_ocr,
    extract_plate_with_gate,
    iter_images,
)

# 临时文件根目录
TEMP_DIR = "./tempfiles"


def ensure_temp_dir() -> str:
    """
    确保临时文件目录存在，按日期创建子文件夹
    返回当天的临时目录路径
    """
    today = datetime.now().strftime("%Y-%m-%d")
    day_dir = os.path.join(TEMP_DIR, today)
    os.makedirs(day_dir, exist_ok=True)
    return day_dir


def generate_temp_filename(ext: str = ".png") -> str:
    """
    生成临时文件名：YYYY-MM-DD-HH-MM-SS-XXXXXX.ext
    """
    now = datetime.now()
    timestamp = now.strftime("%Y-%m-%d-%H-%M-%S")
    random_suffix = ''.join(random.choices(string.ascii_uppercase, k=6))
    return f"{timestamp}-{random_suffix}{ext}"


def get_car_area(car: Dict[str, Any]) -> float:
    """计算汽车检测框的面积"""
    w = car["x2"] - car["x1"]
    h = car["y2"] - car["y1"]
    return max(0.0, w) * max(0.0, h)


def select_largest_car(cars: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    从检测结果中选择面积最大的汽车
    """
    if not cars:
        return None
    return max(cars, key=get_car_area)


def crop_car_region(
    image_path: str,
    car: Dict[str, Any],
    save_dir: str,
    padding: float = 0.05,
) -> str:
    """
    截取汽车区域图片并保存
    
    Args:
        image_path: 原图路径
        car: 汽车检测结果 {"x1", "y1", "x2", "y2", "score"}
        save_dir: 保存目录
        padding: 边界扩展比例（相对于框的宽高）
    
    Returns:
        截取图片的保存路径
    """
    img = cv2.imread(image_path)
    if img is None:
        raise RuntimeError(f"无法读取图片: {image_path}")
    
    H, W = img.shape[:2]
    
    x1, y1, x2, y2 = car["x1"], car["y1"], car["x2"], car["y2"]
    
    # 添加 padding（扩展边界）
    box_w = x2 - x1
    box_h = y2 - y1
    pad_w = box_w * padding
    pad_h = box_h * padding
    
    x1 = max(0, int(x1 - pad_w))
    y1 = max(0, int(y1 - pad_h))
    x2 = min(W, int(x2 + pad_w))
    y2 = min(H, int(y2 + pad_h))
    
    # 截取
    cropped = img[y1:y2, x1:x2]
    
    # 生成文件名并保存
    filename = generate_temp_filename(".png")
    save_path = os.path.join(save_dir, filename)
    cv2.imwrite(save_path, cropped)
    
    return save_path


def detect_plate(
    image_path: str,
    tokenizer,
    model,
    base_size: int = 1280,
    image_size: int = 1280,
    crop_mode: bool = False,
    conf_thre: float = 0.25,
    nms_thre: float = 0.45,
    min_wh_ratio: Tuple[float, float] = (0.1, 0.1),
    min_aspect: float = 0.1,
    padding: float = 0.05,
    exp_file: Optional[str] = None,
    ckpt_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    完整的车牌检测流程：
    1. YOLOX 检测汽车
    2. 选择面积最大的汽车
    3. 截取汽车区域
    4. OCR 识别车牌
    
    Args:
        image_path: 输入图片路径
        tokenizer: DeepSeek OCR tokenizer
        model: DeepSeek OCR model
        conf_thre: YOLOX 置信度阈值
        nms_thre: YOLOX NMS 阈值
        min_wh_ratio: 最小宽高比（相对原图）
        min_aspect: 车牌 aspect gate 阈值
        padding: 截取时的边界扩展比例
        exp_file: YOLOX exp 文件路径
        ckpt_path: YOLOX 权重路径
    
    Returns:
        {
            "success": bool,
            "plate": str,           # 车牌号
            "car_detected": bool,   # 是否检测到汽车
            "car_count": int,       # 检测到的汽车数量
            "car_bbox": dict|None,  # 选中的汽车框
            "cropped_path": str,    # 截取图片路径
            "ocr_result": dict,     # OCR 原始结果
            "message": str,         # 状态信息
        }
    """
    result = {
        "success": False,
        "plate": "",
        "plate_status": "unknown",  # detected / no_plate / recognition_failed / no_vehicle
        "car_detected": False,
        "car_count": 0,
        "car_bbox": None,
        "cropped_path": "",
        "ocr_result": {},
        "message": "",
    }
    
    # Step 1: 检测汽车
    try:
        cars = detect_cars_yolox(
            image_path=image_path,
            conf_thre=conf_thre,
            nms_thre=nms_thre,
            min_wh_ratio=min_wh_ratio,
            exp_file=exp_file,
            ckpt_path=ckpt_path,
            draw=False,  # 不需要画框保存
        )
    except Exception as e:
        result["message"] = f"YOLOX 检测失败: {e}"
        return result
    
    result["car_count"] = len(cars)
    
    if not cars:
        result["message"] = "未检测到汽车"
        result["plate_status"] = "no_vehicle"
        return result
    
    result["car_detected"] = True
    
    # Step 2: 选择面积最大的汽车
    selected_car = select_largest_car(cars)
    result["car_bbox"] = selected_car
    
    # Step 3: 截取汽车区域
    temp_dir = ensure_temp_dir()
    try:
        cropped_path = crop_car_region(
            image_path=image_path,
            car=selected_car,
            save_dir=temp_dir,
            padding=padding,
        )
        result["cropped_path"] = cropped_path
    except Exception as e:
        result["message"] = f"截取汽车区域失败: {e}"
        return result
    
    # Step 4: OCR 识别车牌
    try:
        ocr_result = extract_plate_with_gate(
            tokenizer=tokenizer,
            model=model,
            image_path=cropped_path,
            min_aspect=min_aspect,
            base_size=base_size,
            image_size=image_size,
            crop_mode=crop_mode,
        )
        result["ocr_result"] = ocr_result
    except Exception as e:
        result["message"] = f"OCR 识别失败: {e}"
        return result
    
    # 整理结果
    if ocr_result.get("ok"):
        result["success"] = True
        result["plate"] = ocr_result.get("plate", "")
        result["message"] = "识别成功"
        result["plate_status"] = "detected"
    elif ocr_result.get("no_plate", False):
        # OCR 明确判断为无牌车（未检测到省份字符）
        result["plate_status"] = "no_plate"
        result["message"] = "无牌车（未检测到车牌省份字符）"
    else:
        reason = ocr_result.get("reason", "unknown")
        
        if reason.startswith("aspect_too_small"):
            result["plate_status"] = "recognition_failed"
            result["message"] = "车牌变形严重，无法识别"
        else:
            result["plate_status"] = "recognition_failed"
            result["message"] = f"车牌识别失败: {reason}"
    
    return result


def batch_detect_plates(
    image_folder: str,
    tokenizer,
    model,
    **kwargs,
) -> List[Dict[str, Any]]:
    """
    批量处理文件夹中的图片
    
    Args:
        image_folder: 图片文件夹路径
        tokenizer: DeepSeek OCR tokenizer
        model: DeepSeek OCR model
        **kwargs: 传递给 detect_plate 的其他参数
    
    Returns:
        每张图片的检测结果列表
    """
    image_files = iter_images(image_folder)
    results = []
    
    for img_path in image_files:
        print(f"\n{'='*80}")
        print(f"处理图片: {img_path}")
        
        result = detect_plate(
            image_path=img_path,
            tokenizer=tokenizer,
            model=model,
            **kwargs,
        )
        result["image_path"] = img_path
        results.append(result)
        
        # 打印结果
        print(f"  车辆检测: {'是' if result['car_detected'] else '否'} (共{result['car_count']}辆)")
        if result["car_bbox"]:
            car = result["car_bbox"]
            cls_name = car.get('cls_name', 'car')
            print(f"  选中车辆: [{cls_name}] x1={car['x1']:.1f}, y1={car['y1']:.1f}, "
                  f"x2={car['x2']:.1f}, y2={car['y2']:.1f}, score={car['score']:.3f}")
        if result["cropped_path"]:
            print(f"  截取图片: {result['cropped_path']}")
        
        # 简化状态显示
        status = result['plate_status']
        if status == "detected":
            print(f"  识别结果: 成功")
            print(f"  车牌号码: {result['plate']}")
        elif status == "no_plate":
            print(f"  识别结果: 无牌车")
        elif status == "recognition_failed":
            print(f"  识别结果: 识别失败")
            print(f"  失败原因: {result['message']}")
        else:
            print(f"  识别结果: {status}")
            print(f"  状态信息: {result['message']}")
        
        # OCR 详情（调试用）
        ocr = result.get("ocr_result", {})
        if ocr:
            no_plate_str = "是" if ocr.get('no_plate') else "否"
            print(f"  [调试] aspect={ocr.get('aspect')}, no_plate={no_plate_str}, reason={ocr.get('reason')}")
    
    return results
