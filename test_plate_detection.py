"""
车牌检测系统测试脚本
==================
用于测试 images/ 目录下的图片，并与 Ground Truth 对比

配置说明：
- MODEL_DIR: DeepSeek-OCR 模型路径
- IMAGES_DIR: 测试图片目录
- 其他参数可在 main() 函数中调整
"""

import os
import json
from pathlib import Path
from typing import Dict, Any, List
import sys

from plategate.ocr_deepseek import load_deepseek_ocr, iter_images
from plategate.plate_detection_system import batch_detect_plates

# ============== 配置区域（根据实际情况修改）==============

# DeepSeek-OCR 模型路径
MODEL_DIR = "/data/chen/models/deepseek-ai/DeepSeek-OCR"

# 测试图片目录
IMAGES_DIR = "images"

# YOLOX 配置（如需使用其他模型，取消注释并修改）
# YOLOX_EXP_FILE = "YOLOX/exps/default/yolox_m.py"
# YOLOX_CKPT_PATH = "YOLOX/weights/yolox_m.pth"

# =========================================================


def normalize_plate(plate: str) -> str:
    """
    标准化车牌号用于比较：
    - 去除空格
    - 去除中间点（·）
    - 转大写
    """
    if not plate:
        return ""
    return plate.replace(" ", "").replace("·", "").replace(".", "").upper()


def load_ground_truth(json_path: str) -> Dict[str, str]:
    """
    加载 ground truth JSON 文件
    返回 {filename: plate} 的字典
    """
    if not os.path.exists(json_path):
        return {}
    
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    # 转换为 {image: plate} 字典
    gt = {}
    for item in data:
        gt[item["image"]] = item["plate"]
    
    return gt


def print_summary(results: List[Dict[str, Any]], ground_truth: Dict[str, str] = None):
    """打印批量处理的汇总结果"""
    total = len(results)
    car_detected = sum(1 for r in results if r["car_detected"])
    plate_success = sum(1 for r in results if r["success"])
    no_plate_count = sum(1 for r in results if r.get("plate_status") == "no_plate")
    no_vehicle_count = sum(1 for r in results if r.get("plate_status") == "no_vehicle")
    recognition_failed = sum(1 for r in results if r.get("plate_status") == "recognition_failed")
    
    print(f"\n{'='*80}")
    print("汇总结果")
    print(f"{'='*80}")
    print(f"总图片数: {total}")
    print(f"检测到车辆: {car_detected} ({car_detected/total*100:.1f}%)")
    print(f"成功识别车牌: {plate_success} ({plate_success/total*100:.1f}%)")
    print(f"疑似无牌车: {no_plate_count}")
    print(f"识别失败: {recognition_failed}")
    print(f"未检测到车辆: {no_vehicle_count}")
    
    print(f"\n识别成功的车牌:")
    for r in results:
        if r["success"]:
            print(f"  {Path(r['image_path']).name}: {r['plate']}")
    
    if no_plate_count > 0:
        print(f"\n疑似无牌车:")
        for r in results:
            if r.get("plate_status") == "no_plate":
                print(f"  {Path(r['image_path']).name}")
    
    print(f"\n识别失败的图片:")
    for r in results:
        if r.get("plate_status") == "recognition_failed":
            print(f"  {Path(r['image_path']).name}: {r['message']}")
    
    # 与 ground truth 对比
    if ground_truth:
        print(f"\n{'='*80}")
        print("与 Ground Truth 对比")
        print(f"{'='*80}")
        
        correct = 0
        wrong = []
        no_gt = []
        
        for r in results:
            filename = Path(r["image_path"]).name
            detected = r.get("plate", "")
            plate_status = r.get("plate_status", "")
            
            if filename not in ground_truth:
                no_gt.append(filename)
                continue
            
            gt_plate = ground_truth[filename]
            
            # 如果 ground truth 标记为无牌（空字符串或特殊标记）
            if not gt_plate or gt_plate in ("无牌", "无", "-", "N/A"):
                if plate_status == "no_plate":
                    correct += 1  # 正确识别为无牌车
                elif not detected:
                    correct += 1  # 没检测到也算对
                else:
                    wrong.append({
                        "image": filename,
                        "gt": "(无牌车)",
                        "detected": detected,
                    })
                continue
            
            # 如果检测为无牌车，但实际有牌
            if plate_status == "no_plate":
                wrong.append({
                    "image": filename,
                    "gt": gt_plate,
                    "detected": "(判定为无牌车)",
                })
                continue
            
            # 标准化后比较
            if normalize_plate(detected) == normalize_plate(gt_plate):
                correct += 1
            else:
                wrong.append({
                    "image": filename,
                    "gt": gt_plate,
                    "detected": detected if detected else "(未识别)",
                })
        
        total_with_gt = total - len(no_gt)
        if total_with_gt > 0:
            accuracy = correct / total_with_gt * 100
            print(f"准确率: {correct}/{total_with_gt} ({accuracy:.1f}%)")
        
        if wrong:
            print(f"\n识别错误 ({len(wrong)}个):")
            print(f"  {'文件名':<15} {'正确车牌':<15} {'识别结果':<15}")
            print(f"  {'-'*15} {'-'*15} {'-'*15}")
            for w in wrong:
                print(f"  {w['image']:<15} {w['gt']:<15} {w['detected']:<15}")
        else:
            print(f"\n全部识别正确!")
        
        if no_gt:
            print(f"\n无 Ground Truth 的图片: {', '.join(no_gt)}")


def main():
    """主函数：加载模型并测试 images/ 目录下的图片"""
    
    INFO_JSON = os.path.join(IMAGES_DIR, "info.json")
    
    print("="*80)
    print("车牌检测系统测试")
    print("="*80)
    print(f"模型路径: {MODEL_DIR}")
    print(f"图片目录: {IMAGES_DIR}")
    
    # 检查图片目录
    if not os.path.exists(IMAGES_DIR):
        print(f"错误: 图片目录不存在: {IMAGES_DIR}")
        return
    
    image_files = iter_images(IMAGES_DIR)
    if not image_files:
        print(f"错误: 图片目录为空: {IMAGES_DIR}")
        return
    
    print(f"找到 {len(image_files)} 张图片待处理")
    
    # 加载 ground truth
    ground_truth = load_ground_truth(INFO_JSON)
    if ground_truth:
        print(f"加载 Ground Truth: {len(ground_truth)} 条记录")
    else:
        print("未找到 info.json 或文件为空，跳过准确率统计")
    
    # 加载 DeepSeek OCR 模型
    print("\n加载 DeepSeek OCR 模型...")
    tokenizer, model = load_deepseek_ocr(MODEL_DIR, use_flash_attn=True)
    print("模型加载完成")
    
    # 批量处理
    # 可在此处调整参数
    results = batch_detect_plates(
        image_folder=IMAGES_DIR,
        tokenizer=tokenizer,
        model=model,
        # DeepSeek-OCR 参数
        base_size=1280,
        image_size=1280,
        crop_mode=False,
        # YOLOX 参数
        conf_thre=0.25,           # 置信度阈值
        nms_thre=0.45,            # NMS 阈值
        min_wh_ratio=(0.25, 0.25),  # 最小宽高比（相对原图）
        # exp_file=YOLOX_EXP_FILE,  # 取消注释使用其他模型
        # ckpt_path=YOLOX_CKPT_PATH,
        # 其他参数
        min_aspect=1.2,           # 车牌 aspect ratio 阈值
        padding=0.05,             # 截取时扩展 5%
    )
    
    # 打印汇总（带 ground truth 对比）
    print_summary(results, ground_truth)
    
    print(f"\n{'='*80}")
    print("测试完成")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()