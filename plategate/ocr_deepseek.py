"""
增强版车牌识别模块 (ocr_deepseek_enhanced.py)
支持中国各类车牌识别，包括：
- 常规民用车牌（蓝牌/黄牌）
- 新能源车牌（绿牌，8位）
- 警用车牌（白底黑字红"警"）
- 教练车牌（黄底，后缀"学"）
- 挂车牌（黄底，后缀"挂"）
- 使馆车牌（黑底，后缀"使"）
- 领事馆车牌（黑底，后缀"领"）
- 港澳入境车牌（黑底，粤Z开头）
- 武警车牌（WJ开头）
- 军车车牌（2012式，字母+字母+数字）
- 驻港澳军车（ZG/ZA开头）
- 应急车牌
- 民航车牌
- 试验车牌（后缀"试"）
- 超限车牌（后缀"超"）
- 低速车牌（后缀"低"）
"""

import io
import re
import os
import contextlib
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass
from enum import Enum

import torch
from transformers import AutoTokenizer, AutoModel
from plategate.preprocess_plate_image import preprocess_plate_image_pro


# ============================================================================
# 车牌类型枚举
# ============================================================================
class PlateType(Enum):
    """车牌类型枚举"""
    NORMAL_BLUE = "普通蓝牌"
    NORMAL_YELLOW = "普通黄牌"
    NEW_ENERGY_SMALL = "小型新能源"
    NEW_ENERGY_LARGE = "大型新能源"
    POLICE = "警用车牌"
    ARMED_POLICE = "武警车牌"
    MILITARY = "军用车牌"
    MILITARY_HK = "驻港军车"
    MILITARY_MO = "驻澳军车"
    EMBASSY = "使馆车牌"
    CONSULATE = "领事馆车牌"
    HK_MO = "港澳入境车牌"
    COACH = "教练车牌"
    TRAILER = "挂车牌"
    EMERGENCY = "应急车牌"
    CIVIL_AVIATION = "民航车牌"
    TEST = "试验车牌"
    OVERSIZE = "超限车牌"
    LOW_SPEED = "低速车牌"
    TEMPORARY = "临时号牌"
    UNKNOWN = "未知类型"


# ============================================================================
# 常量定义
# ============================================================================

# 31个省份简称
PROVINCE_CHARS = "京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼"
PROVINCE_SET = set(PROVINCE_CHARS)

# 特殊后缀字符
SPECIAL_SUFFIX = "挂学警港澳使领试超低"

# 军车字头（2012式）
MILITARY_HEADS = "VKHSNBDXCAJLMQTWY"
MILITARY_DEPT = "ABCDEFGHJKLMNPQRSTUVWXYZ"

# OCR grounding 提示词
GROUNDING_PROMPT = "<image>\n<|grounding|>Extract the text in the image."

# 图片扩展名
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# 解析 <|ref|>TEXT<|/ref|> 和 <|det|>[[x1,y1,x2,y2]]<|/det|>
REF_DET_RE = re.compile(
    r"<\|ref\|>(?P<text>.*?)<\|/ref\|>\s*"
    r"<\|det\|>\s*\[\[\s*(?P<x1>\d+)\s*,\s*(?P<y1>\d+)\s*,\s*(?P<x2>\d+)\s*,\s*(?P<y2>\d+)\s*\]\]\s*"
    r"(?:<\|/det\|>|</\|det\|>)",
    re.DOTALL
)

# 综合车牌正则
PLATE_RE_COMPREHENSIVE = re.compile(
    r"("
    r"\d{6}使|"
    r"WJ\d{2}[-·]?\w{0,1}\d{4,5}|"
    rf"WJ[{PROVINCE_CHARS}][-·]?\w{{0,1}}\d{{4,5}}|"
    rf"[{MILITARY_HEADS}][{MILITARY_DEPT}][-·]?\d{{5}}|"
    r"Z[GA][-·]?\d{2,5}|"
    r"粤Z[-·]?[A-Z0-9]{4}[港澳]|"
    rf"应急[{PROVINCE_CHARS}][A-Z][A-Z0-9]{{5}}|"
    r"民航[A-Z]?\d{3,5}[A-Z]{0,2}|"
    rf"[{PROVINCE_CHARS}][A-Z]·?[DF][A-HJ-NP-Z0-9]\d{{4}}|"
    rf"[{PROVINCE_CHARS}][A-Z]·?\d{{5}}[DF]|"
    rf"[{PROVINCE_CHARS}]·?[A-Z]·?[A-Z0-9]{{4,5}}[{SPECIAL_SUFFIX}]|"
    rf"[{PROVINCE_CHARS}][A-Z]·?\d{{4,5}}领|"
    rf"[{PROVINCE_CHARS}]\d{{4,6}}领|"
    rf"[{PROVINCE_CHARS}][A-Z]·?[A-HJ-NP-Z0-9]{{5,6}}"
    r")"
)


# ============================================================================
# 数据类
# ============================================================================

@dataclass
class PlateResult:
    """车牌识别结果"""
    plate: str
    plate_type: PlateType
    confidence: float
    pattern_name: str
    raw_text: str
    bbox: Optional[Tuple[int, int, int, int]] = None
    aspect: Optional[float] = None


# ============================================================================
# 辅助函数
# ============================================================================

def has_province_char(text: str) -> bool:
    """检测文本中是否包含省份字符"""
    return bool(text and PROVINCE_SET & set(text))


def has_plate_feature(text: str) -> bool:
    """检测文本中是否包含车牌特征"""
    if not text:
        return False
    if has_province_char(text):
        return True
    for prefix in ["WJ", "ZG", "ZA", "民航", "应急"]:
        if prefix in text:
            return True
    if re.search(rf"[{MILITARY_HEADS}][{MILITARY_DEPT}]\d{{5}}", text):
        return True
    if re.search(r"\d{6}使", text):
        return True
    return False


def normalize_plate_text(text: str) -> str:
    """标准化车牌文本"""
    if not text:
        return ""
    return text.replace(" ", "").replace("·", "").replace("-", "").replace(".", "")


def bbox_aspect(bbox: Tuple[int, int, int, int]) -> float:
    """计算边界框的宽高比"""
    x1, y1, x2, y2 = bbox
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    return w / h


# ============================================================================
# 车牌匹配
# ============================================================================

def match_plate(text: str) -> Optional[PlateResult]:
    """匹配车牌文本，返回匹配结果"""
    if not text:
        return None
    
    normalized = normalize_plate_text(text)
    if not normalized:
        return None
    
    starts_with_province = normalized[0] in PROVINCE_SET
    
    # 使馆车牌
    m = re.match(r'(\d{6})使', normalized)
    if m:
        return PlateResult(m.group(0), PlateType.EMBASSY, 0.95, "使馆车牌", text)
    
    # 武警车牌
    if normalized.startswith('WJ'):
        m = re.match(rf'WJ(\d{{2}}|[{PROVINCE_CHARS}])([A-Z0-9消边通森金警电]?)(\d{{4,5}})', normalized)
        if m:
            return PlateResult(m.group(0), PlateType.ARMED_POLICE, 0.90, "武警车牌", text)
    
    # 民航车牌
    if normalized.startswith('民航'):
        m = re.match(r'民航([A-Z]?)(\d{3,5})([A-Z]{0,2})', normalized)
        if m:
            return PlateResult(m.group(0), PlateType.CIVIL_AVIATION, 0.85, "民航车牌", text)
    
    # 应急车牌
    if normalized.startswith('应急'):
        m = re.match(rf'应急([{PROVINCE_CHARS}])([A-Z])([A-Z0-9]{{5}})', normalized)
        if m:
            return PlateResult(m.group(0), PlateType.EMERGENCY, 0.85, "应急车牌", text)
    
    # 驻港军车
    if normalized.startswith('ZG'):
        m = re.match(r'ZG(\d{4,5})', normalized)
        if m:
            return PlateResult(m.group(0), PlateType.MILITARY_HK, 0.90, "驻港军车", text)
    
    # 驻澳军车
    if normalized.startswith('ZA'):
        m = re.match(r'ZA(\d{2})(\d{2})', normalized)
        if m:
            return PlateResult(m.group(0), PlateType.MILITARY_MO, 0.90, "驻澳军车", text)
    
    # 2012式军车
    if not starts_with_province and len(normalized) >= 7:
        if normalized[0] in MILITARY_HEADS:
            m = re.match(rf'([{MILITARY_HEADS}])([{MILITARY_DEPT}])(\d{{5}})', normalized)
            if m:
                return PlateResult(m.group(0), PlateType.MILITARY, 0.88, "军用车牌", text)
    
    # 民用车牌（以省份开头）
    if starts_with_province:
        # 领事馆车牌（格式1）
        m = re.match(rf'([{PROVINCE_CHARS}])([A-Z])(\d{{4,5}})领', normalized)
        if m:
            return PlateResult(m.group(0), PlateType.CONSULATE, 0.92, "领事馆车牌", text)
        
        # 领事馆车牌（格式2）
        m = re.match(rf'([{PROVINCE_CHARS}])(\d{{4,6}})领', normalized)
        if m:
            return PlateResult(m.group(0), PlateType.CONSULATE, 0.92, "领事馆车牌", text)
        
        # 港澳入境车牌
        if normalized.startswith('粤Z'):
            m = re.match(r'粤Z([A-Z0-9]{4})(港|澳)', normalized)
            if m:
                return PlateResult(m.group(0), PlateType.HK_MO, 0.90, "港澳入境车牌", text)
        
        # 警用车牌
        m = re.match(rf'([{PROVINCE_CHARS}])([A-Z])([A-Z0-9]{{4,5}})警', normalized)
        if m:
            return PlateResult(m.group(0), PlateType.POLICE, 0.88, "警用车牌", text)
        
        # 教练车牌
        m = re.match(rf'([{PROVINCE_CHARS}])([A-Z])([A-Z0-9]{{4,5}})学', normalized)
        if m:
            return PlateResult(m.group(0), PlateType.COACH, 0.85, "教练车牌", text)
        
        # 挂车牌
        m = re.match(rf'([{PROVINCE_CHARS}])([A-Z])([A-Z0-9]{{4,5}})挂', normalized)
        if m:
            return PlateResult(m.group(0), PlateType.TRAILER, 0.85, "挂车牌", text)
        
        # 试验车牌
        m = re.match(rf'([{PROVINCE_CHARS}])([A-Z])([A-Z0-9]{{4,5}})试', normalized)
        if m:
            return PlateResult(m.group(0), PlateType.TEST, 0.85, "试验车牌", text)
        
        # 超限车牌
        m = re.match(rf'([{PROVINCE_CHARS}])([A-Z])([A-Z0-9]{{4,5}})超', normalized)
        if m:
            return PlateResult(m.group(0), PlateType.OVERSIZE, 0.85, "超限车牌", text)
        
        # 低速车牌
        m = re.match(rf'([{PROVINCE_CHARS}])([A-Z])([A-Z0-9]{{4,5}})低', normalized)
        if m:
            return PlateResult(m.group(0), PlateType.LOW_SPEED, 0.85, "低速车牌", text)
        
        # 小型新能源车牌
        m = re.match(rf'([{PROVINCE_CHARS}])([A-Z])([DF])([A-HJ-NP-Z0-9])(\d{{4}})', normalized)
        if m:
            return PlateResult(m.group(0), PlateType.NEW_ENERGY_SMALL, 0.88, "小型新能源车牌", text)
        
        # 大型新能源车牌
        m = re.match(rf'([{PROVINCE_CHARS}])([A-Z])(\d{{5}})([DF])', normalized)
        if m:
            return PlateResult(m.group(0), PlateType.NEW_ENERGY_LARGE, 0.88, "大型新能源车牌", text)
        
        # 常规车牌（5-6位序号）
        m = re.match(rf'([{PROVINCE_CHARS}])([A-Z])([A-HJ-NP-Z0-9]{{5,6}})', normalized)
        if m:
            return PlateResult(m.group(0), PlateType.NORMAL_BLUE, 0.80, "常规车牌", text)
        
        # 模糊匹配（6位，可能漏识别后缀）
        m = re.match(rf'([{PROVINCE_CHARS}])([A-Z])([A-Z0-9]{{4}})', normalized)
        if m and len(normalized) == 6:
            return PlateResult(m.group(0), PlateType.UNKNOWN, 0.60, "模糊匹配(可能漏识别后缀)", text)
    
    # 综合正则匹配
    match = PLATE_RE_COMPREHENSIVE.search(normalized)
    if match:
        return PlateResult(match.group(1), PlateType.UNKNOWN, 0.5, "综合匹配", text)
    
    return None


def match_all_plates(text: str) -> List[PlateResult]:
    """匹配文本中的所有车牌"""
    results = []
    if not text:
        return results
    
    normalized = normalize_plate_text(text)
    for match in PLATE_RE_COMPREHENSIVE.finditer(normalized):
        result = match_plate(match.group(1))
        if result:
            results.append(result)
    
    # 去重并按置信度排序
    seen = set()
    unique = []
    for r in results:
        if r.plate not in seen:
            seen.add(r.plate)
            unique.append(r)
    unique.sort(key=lambda x: x.confidence, reverse=True)
    return unique


# ============================================================================
# DeepSeek OCR 相关函数
# ============================================================================

def load_deepseek_ocr(
    model_dir: str,
    device: Optional[str] = None,
    dtype: Optional[torch.dtype] = None,
    use_flash_attn: bool = True,
):
    """加载 DeepSeek OCR 模型"""
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype is None:
        dtype = torch.bfloat16 if device == "cuda" else torch.float32

    kwargs = dict(trust_remote_code=True, use_safetensors=True)
    if use_flash_attn and device == "cuda":
        kwargs["attn_implementation"] = "flash_attention_2"

    model = AutoModel.from_pretrained(model_dir, **kwargs)
    model = model.eval().to(device=device, dtype=dtype)

    print(f"device: {device}, dtype: {dtype}, attn_impl: {getattr(model.config, '_attn_implementation', None)}")
    return tokenizer, model


def run_ocr_grounding(
    tokenizer,
    model,
    image_path: str,
    prompt: str = GROUNDING_PROMPT,
    base_size: int = 1280,
    image_size: int = 1280,
    crop_mode: bool = False,
    preprocess_output_dir: Optional[str] = None,
) -> Tuple[str, Any]:
    """运行 OCR grounding，返回 (printed_text, res)"""
    temp_file = None
    
    try:
        # 图像预处理
        if preprocess_output_dir:
            output_path = os.path.join(preprocess_output_dir, f"prep_{Path(image_path).name}")
        else:
            output_path = None
        
        actual_image_path = preprocess_plate_image_pro(
            image_path=image_path,
            output_path=output_path,
        )
        
        if output_path is None and actual_image_path != image_path:
            temp_file = actual_image_path
    except Exception:
        actual_image_path = image_path
    
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            res = model.infer(
                tokenizer,
                prompt=prompt,
                image_file=actual_image_path,
                output_path=".",
                base_size=base_size,
                image_size=image_size,
                crop_mode=crop_mode,
                save_results=False,
                test_compress=False,
            )
    finally:
        if temp_file and os.path.exists(temp_file):
            try:
                os.remove(temp_file)
            except:
                pass
    
    return buf.getvalue(), res


def parse_ref_det_pairs(output_text: str) -> List[Dict[str, Any]]:
    """从输出里解析出 [{'text':..., 'bbox':(x1,y1,x2,y2)}...]"""
    items = []
    for m in REF_DET_RE.finditer(output_text):
        text = m.group("text").strip()
        if not text:
            continue
        x1, y1, x2, y2 = map(int, [m.group("x1"), m.group("y1"), m.group("x2"), m.group("y2")])
        items.append({"text": text, "bbox": (x1, y1, x2, y2)})
    return items


def choose_plate_candidate(items: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """从 ref/det 项里挑一个最像车牌的候选"""
    plate_items = []
    
    for it in items:
        text = normalize_plate_text(it["text"])
        result = match_plate(text)
        if result:
            it2 = dict(it)
            it2["plate"] = result.plate
            it2["plate_type"] = result.plate_type
            it2["confidence"] = result.confidence
            it2["pattern_name"] = result.pattern_name
            plate_items.append(it2)
    
    if plate_items:
        plate_items.sort(key=lambda x: (x["confidence"], bbox_aspect(x["bbox"])), reverse=True)
        return plate_items[0]
    
    if items:
        items2 = sorted(items, key=lambda x: len(x["text"]), reverse=True)
        it = dict(items2[0])
        it["plate"] = ""
        it["plate_type"] = PlateType.UNKNOWN
        it["confidence"] = 0.0
        it["pattern_name"] = ""
        return it
    
    return None


# ============================================================================
# 核心提取函数
# ============================================================================

def extract_plate_with_gate(
    tokenizer,
    model,
    image_path: str,
    min_aspect: float = 2.2,
    prompt: str = GROUNDING_PROMPT,
    base_size: int = 1280,
    image_size: int = 1280,
    crop_mode: bool = False,
    preprocess_output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    核心函数：OCR -> 解析 bbox -> 选择车牌候选 -> aspect gate -> 无牌车检测
    
    返回 dict:
      ok, plate, plate_type, pattern_name, aspect, bbox, reason, no_plate, raw
    """
    printed, res = run_ocr_grounding(
        tokenizer, model, image_path,
        prompt=prompt, base_size=base_size, image_size=image_size,
        crop_mode=crop_mode, preprocess_output_dir=preprocess_output_dir
    )

    merged = printed + "\n" + ("" if res is None else str(res))
    merged_clean = normalize_plate_text(merged)
    # print(f">>> merged_clean: {merged_clean}")
    items = parse_ref_det_pairs(merged)
    cand = choose_plate_candidate(items)
    has_feature = has_plate_feature(merged_clean)

    # 情况1：无车牌特征 → 无牌车
    if not has_feature:
        return {
            "ok": False,
            "plate": "",
            "plate_type": PlateType.UNKNOWN.value,
            "pattern_name": "",
            "aspect": bbox_aspect(cand["bbox"]) if cand and "bbox" in cand else None,
            "bbox": cand.get("bbox") if cand else None,
            "reason": "no_plate_detected",
            "no_plate": True,
            "raw": merged,
        }

    # 情况2：有特征但无候选或bbox → 纯文本匹配
    if cand is None or "bbox" not in cand:
        result = match_plate(merged_clean)
        if result:
            return {
                "ok": True,
                "plate": result.plate,
                "plate_type": result.plate_type.value,
                "pattern_name": result.pattern_name,
                "aspect": None,
                "bbox": None,
                "reason": "no_bbox_fallback_text_only",
                "no_plate": False,
                "raw": merged,
            }
        return {
            "ok": False,
            "plate": "",
            "plate_type": PlateType.UNKNOWN.value,
            "pattern_name": "",
            "aspect": None,
            "bbox": None,
            "reason": "no_bbox_and_no_plate_text",
            "no_plate": False,
            "raw": merged,
        }

    # 情况3：有候选和bbox
    bbox = cand["bbox"]
    aspect = bbox_aspect(bbox)
    plate = cand.get("plate", "") or ""
    plate_type = cand.get("plate_type", PlateType.UNKNOWN)
    pattern_name = cand.get("pattern_name", "")

    if not plate:
        result = match_plate(merged_clean)
        if result:
            plate = result.plate
            plate_type = result.plate_type
            pattern_name = result.pattern_name

    # aspect太小 → 变形严重
    if aspect < min_aspect:
        return {
            "ok": False,
            "plate": "",
            "plate_type": plate_type.value if isinstance(plate_type, PlateType) else str(plate_type),
            "pattern_name": pattern_name,
            "aspect": aspect,
            "bbox": bbox,
            "reason": f"aspect_too_small<{min_aspect}",
            "no_plate": False,
            "raw": merged,
        }

    return {
        "ok": bool(plate),
        "plate": plate,
        "plate_type": plate_type.value if isinstance(plate_type, PlateType) else str(plate_type),
        "pattern_name": pattern_name,
        "aspect": aspect,
        "bbox": bbox,
        "reason": "ok" if plate else "bbox_ok_but_no_plate_text",
        "no_plate": False,
        "raw": merged,
    }


def iter_images(folder: str) -> List[str]:
    """遍历文件夹中的图片文件"""
    p = Path(folder)
    files = [str(x) for x in p.iterdir() if x.is_file() and x.suffix.lower() in IMAGE_EXTS]
    files.sort()
    return files


# ============================================================================
# 测试
# ============================================================================

def test_plate_patterns():
    """测试各类车牌模式的匹配"""
    test_cases = [
        ("京A12345", PlateType.NORMAL_BLUE),
        ("粤B1234X", PlateType.NORMAL_BLUE),
        ("沪BA38637", PlateType.NORMAL_BLUE),
        ("粤BGK9689", PlateType.NORMAL_BLUE),
        ("京AD12345", PlateType.NEW_ENERGY_SMALL),
        ("京A12345D", PlateType.NEW_ENERGY_LARGE),
        ("鄂QD033警", PlateType.POLICE),
        ("陕K0153警", PlateType.POLICE),
        ("京A1234学", PlateType.COACH),
        ("京A1234挂", PlateType.TRAILER),
        ("225001使", PlateType.EMBASSY),
        ("沪A0316领", PlateType.CONSULATE),
        ("沪22602领", PlateType.CONSULATE),
        ("粤Z1234港", PlateType.HK_MO),
        ("WJ3112345", PlateType.ARMED_POLICE),
        ("VA12345", PlateType.MILITARY),
        ("ZG12345", PlateType.MILITARY_HK),
        ("民航12345", PlateType.CIVIL_AVIATION),
    ]
    
    print("=" * 60)
    print("车牌模式匹配测试")
    print("=" * 60)
    
    passed = failed = 0
    for plate_text, expected_type in test_cases:
        result = match_plate(plate_text)
        if result and result.plate_type == expected_type:
            status = "✓"
            passed += 1
        else:
            status = "✗"
            failed += 1
        actual = result.plate_type.value if result else "未匹配"
        print(f"{status} {plate_text:15} | 期望: {expected_type.value:12} | 实际: {actual}")
    
    print("=" * 60)
    print(f"结果: {passed} 通过, {failed} 失败")
    return passed, failed


if __name__ == "__main__":
    test_plate_patterns()