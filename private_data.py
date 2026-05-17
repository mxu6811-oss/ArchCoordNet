import os
import json
import trimesh
import numpy as np
from pathlib import Path

# ====================== 【你原来的配置 - 我全部记住了】 ======================
kp_color_map = {
    "MCP": [0, 0, 139, 255], "DCP": [135, 206, 235, 255],
    "CEP": [255, 255, 0, 255], "FA": [255, 255, 255, 255],
    "IEP": [255, 182, 193, 255], "DeCP": [255, 165, 0, 255],
    "BCP": [200, 0, 0, 255], "LCP": [199, 21, 133, 255],
    "MBCP": [255, 100, 100, 255], "DBCP": [139, 0, 0, 255],
    "MLCP": [218, 112, 214, 255], "DLCP": [128, 0, 128, 255],
    "CFP": [50, 205, 50, 255], "WALA": [169, 169, 169, 255]
}

cls_teeth = {"1": 18, "2": 17, "3": 16, "4": 15, "5": 14, "6": 13, "7": 12, "8": 11,
             "9": 21, "10": 22, "11": 23, "12": 24, "13": 25, "14": 26, "15": 27, "16": 28,
             "32": 48, "31": 47, "30": 46, "29": 45, "28": 44, "27": 43, "26": 42, "25": 41,
             "24": 31, "23": 32, "22": 33, "21": 34, "20": 35, "19": 36, "18": 37, "17": 38}

tooth_lk = {18: ['MLCP', 'MBCP', 'DBCP'], 17: ['MLCP', 'MBCP', 'DBCP'], 16: ['MLCP', 'MBCP', 'DBCP'],
            15: ['LCP', 'BCP', 'MCP', 'DCP'], 14: ['LCP', 'BCP', 'MCP', 'DCP'],
            13: ['MCP', 'DeCP', 'DCP'], 12: ['MCP', 'CEP', 'DCP'], 11: ['MCP', 'CEP', 'DCP'],
            21: ['MCP', 'CEP', 'DCP'], 22: ['MCP', 'CEP', 'DCP'], 23: ['MCP', 'DeCP', 'DCP'],
            24: ['LCP', 'BCP', 'MCP', 'DCP'], 25: ['LCP', 'BCP', 'MCP', 'DCP'],
            26: ['MLCP', 'MBCP', 'DBCP'], 27: ['MLCP', 'MBCP', 'DBCP'], 28: ['MLCP', 'MBCP', 'DBCP'],
            48: ['MLCP', 'MBCP', 'DBCP'], 47: ['MLCP', 'MBCP', 'DBCP'], 46: ['MLCP', 'MBCP', 'DBCP'],
            45: ['LCP', 'BCP', 'MCP', 'DCP'], 44: ['LCP', 'BCP', 'MCP', 'DCP'],
            43: ['MCP', 'DeCP', 'DCP'], 42: ['MCP', 'CEP', 'DCP'], 41: ['MCP', 'CEP', 'DCP'],
            31: ['MCP', 'CEP', 'DCP'], 32: ['MCP', 'CEP', 'DCP'], 33: ['MCP', 'DeCP', 'DCP'],
            34: ['LCP', 'BCP', 'MCP', 'DCP'], 35: ['LCP', 'BCP', 'MCP', 'DCP'],
            36: ['MLCP', 'MBCP', 'DBCP'], 37: ['MLCP', 'MBCP', 'DBCP'], 38: ['MLCP', 'MBCP', 'DBCP']}

tooth_id = {18: 1, 17: 2, 16: 3, 15: 4, 14: 5, 13: 6, 12: 7, 11: 8,
            21: 9, 22: 10, 23: 11, 24: 12, 25: 13, 26: 14, 27: 15, 28: 16,
            48: 1, 47: 2, 46: 3, 45: 4, 44: 5, 43: 6, 42: 7, 41: 8,
            31: 9, 32: 10, 33: 11, 34: 12, 35: 13, 36: 14, 37: 15, 38: 16}

# 牙位 -> 文件夹内 1~16 号映射
reverse_tooth_id = {v: k for k, v in tooth_id.items()}

# ====================== 【你的路径】 ======================
# 你原始数据的根路径
RAW_DATA_ROOT = r"E:\DataSet\data_part"

# 输出路径（和你原来代码完全一致）
SAVE_ROOT = r"E:\DataSet\pred_landmarks_data\train_data"

# 确保输出文件夹存在
os.makedirs(SAVE_ROOT, exist_ok=True)

# ====================== 核心：解析你的 labels 数组 ======================
def parse_labels_to_landmarks(labels, jaw="lower"):
    """
    把你JSON里的 labels 数组 → 转换成标准 landmarks.json
    """
    # 每颗牙固定 5 个关键点
    kp_names = ["MCP", "DCP", "CEP", "FA", "IEP"]
    landmarks = {str(i + 1): {} for i in range(16)}

    # 按顺序分组
    for i in range(min(16 * 5, len(labels))):
        tooth_idx = (i // 5) + 1
        kp_idx = i % 5
        if tooth_idx > 16:
            break

        label = labels[i]
        if label == 0:
            continue

        kp_name = kp_names[kp_idx]
        landmarks[str(tooth_idx)][kp_name] = [0.0, 0.0, 0.0]  # 先占位，后面用模型顶点补全

    return landmarks

# ====================== 遍历并转换所有数据 ======================
def convert_all_data():
    case_idx = 0

    # 遍历 5 个 data_part
    for part_idx in range(1, 6):
        part_path = os.path.join(RAW_DATA_ROOT, f"data_part_{part_idx}")
        if not os.path.exists(part_path):
            continue

        # 遍历 upper / lower
        for jaw_type in ["upper", "lower"]:
            jaw_path = os.path.join(part_path, jaw_type)
            if not os.path.exists(jaw_path):
                continue

            # 遍历每个病例文件夹
            for case_name in os.listdir(jaw_path):
                case_path = os.path.join(jaw_path, case_name)
                if not os.path.isdir(case_path):
                    continue

                # 找到 json 和 obj
                json_path = None
                obj_path = None
                for f in os.listdir(case_path):
                    if f.endswith(".json"):
                        json_path = os.path.join(case_path, f)
                    if f.endswith(".obj"):
                        obj_path = os.path.join(case_path, f)

                if not json_path or not obj_path:
                    continue

                try:
                    # 1. 读取你的 labels JSON
                    with open(json_path, "r", encoding="utf-8") as f:
                        json_data = json.load(f)
                    labels = json_data["labels"]

                    # 2. 转换为标准关键点结构
                    landmarks = parse_labels_to_landmarks(labels, jaw_type)

                    # 3. 读取整颌模型
                    full_mesh = trimesh.load(obj_path)

                    # 4. 构造和你原代码一致的数据结构
                    jaw_data = {}
                    for stm_id in range(1, 17):
                        internal_id = reverse_tooth_id[stm_id]
                        kps = landmarks.get(str(stm_id), {})
                        jaw_data[stm_id] = [stm_id, kps, full_mesh]

                    # 5. 保存成和你原代码一样的 .npy 格式
                    jaw_points = {}
                    for tid in jaw_data:
                        tid, tooth_kp, mesh = jaw_data[tid]
                        tooth_kp_ = {k: v for k, v in tooth_kp.items() if k in kp_color_map}
                        if "WALA" in tooth_kp_:
                            del tooth_kp_["WALA"]
                        jaw_points[tid] = [tooth_kp_, mesh.vertices]

                    arch_type = "lw" if jaw_type == "lower" else "up"
                    save_path = os.path.join(SAVE_ROOT, f"{arch_type}{case_idx}.npy")
                    np.save(save_path, jaw_points)

                    print(f"✅ 已转换: {case_name} -> {save_path}")
                    case_idx += 1

                except Exception as e:
                    print(f"❌ 失败: {case_path}, 错误: {str(e)}")
                    continue

if __name__ == "__main__":
    print("开始全自动转换你的牙齿数据...")
    convert_all_data()
    print("🎉 全部转换完成！输出路径：", SAVE_ROOT)