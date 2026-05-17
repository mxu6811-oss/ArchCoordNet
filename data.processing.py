import os
import json
import random
import trimesh
import numpy as np
from data_load.util import walkFileType, walkFile, data_ori_align, sindata_rot_trans


kp_color_map = {
    "Mesial": [0, 0, 139, 255], "Distal": [135, 206, 235, 255],
    "Cusp": [255, 255, 0, 255], "InnerPoint": [255, 255, 255, 255],
    "OuterPoint": [255, 182, 193, 255], "FacialPoint": [255, 165, 0, 255]
}

tooth_key = { 1: ['Mesial', 'Distal', 'Cusp', 'InnerPoint', 'OuterPoint', 'FacialPoint'],
              2: ['Mesial', 'Distal', 'Cusp', 'InnerPoint', 'OuterPoint', 'FacialPoint'],
              3: ['Mesial', 'Distal', 'Cusp', 'InnerPoint', 'OuterPoint', 'FacialPoint'],
              4: ['Mesial', 'Distal', 'Cusp', 'InnerPoint', 'OuterPoint', 'FacialPoint'],
              5: ['Mesial', 'Distal', 'Cusp', 'InnerPoint', 'OuterPoint', 'FacialPoint'],
              6: ['Mesial', 'Distal', 'InnerPoint', 'OuterPoint', 'FacialPoint'],
              7: ['Mesial', 'Distal', 'InnerPoint', 'OuterPoint', 'FacialPoint'],
              8: ['Mesial', 'Distal', 'InnerPoint', 'OuterPoint', 'FacialPoint'],
              9: ['Mesial', 'Distal', 'InnerPoint', 'OuterPoint', 'FacialPoint'],
             10: ['Mesial', 'Distal', 'InnerPoint', 'OuterPoint', 'FacialPoint'],
             11: ['Mesial', 'Distal', 'InnerPoint', 'OuterPoint', 'FacialPoint'],
             12: ['Mesial', 'Distal', 'Cusp', 'InnerPoint', 'OuterPoint', 'FacialPoint'],
             13: ['Mesial', 'Distal', 'Cusp', 'InnerPoint', 'OuterPoint', 'FacialPoint'],
             14: ['Mesial', 'Distal', 'Cusp', 'InnerPoint', 'OuterPoint', 'FacialPoint'],
             15: ['Mesial', 'Distal', 'Cusp', 'InnerPoint', 'OuterPoint', 'FacialPoint'],
             16: ['Mesial', 'Distal', 'Cusp', 'InnerPoint', 'OuterPoint', 'FacialPoint']
     }




def get_tooth_color(tooth_id):
    # 使用牙齿编号作为随机种子，保证每次运行颜色一致
    random.seed(int(tooth_id))
    return [random.randint(50, 255) for _ in range(3)] + [255]


def get_files(file_dir, file_list, type_str):

    for file_ in os.listdir(file_dir):
        path = os.path.join(file_dir, file_)
        if os.path.isdir(path):
            get_files(path, file_list, type_str)
        else:
            if file_.rfind(type_str) !=-1:
                file_list.append(path)



def data_process():
    file_path = "I:/DataSet/pred_landmarks_data/train_data"
    file_list = []
    get_files(file_path, file_list, "npy")

    data_points= np.zeros((16, len(file_list)), np.int32)
    for di in range(len(file_list)):



        file_data = np.load(file_list[di], allow_pickle=True).item()

        teeth_nums = []
        teeth_points = []
        for key in file_data:
            teeth_nums.append(int(key))
            landmarks = file_data[key][0]
            teeth_points.append(np.array(file_data[key][1]))
            data_points[int(key)-1, di] = len(landmarks)
        teeth_nums = np.array(teeth_nums)
        order_index = np.argsort(teeth_nums)
        teeth_nums = teeth_nums[order_index]
    print(data_points)

    for i in  range(data_points.shape[0]):
        print(set(data_points[i].tolist()))


def read_data(file_list):

    tooth_key = {}
    tooth_data ={}

    for ti in range(len(file_list)):
        tid = os.path.basename(file_list[ti]).replace(".obj", "")
        landmark_path = file_list[ti].replace("obj", "json")
        if os.path.exists(landmark_path):

            mesh = trimesh.load_mesh(file_list[ti])
            with open(landmark_path, 'r', encoding='utf-8') as f:
                feat_data = json.load(f)
                key_point = {}
                for i in range(len(feat_data)):
                    key_point[i] = [feat_data[i]["class"], np.array(feat_data[i]["coord"])]

            tid = 9-int(tid) if int(tid) <=8 else int(tid)
            tooth_data[int(tid)] = [int(tid), key_point, mesh]
            tooth_key[int(tid)] = key_point.keys()


    print(tooth_key)
    return [tooth_data]





def toothMICCAI2022Data():
    data_points = np.load("tooth_data.npy")
    #
    print(np.max(data_points, axis=1))


    data_path = "E:/DataSet/TLDETR_data"

    dir_list = []
    walkFile(data_path, dir_list)

    data_points = np.zeros((16, len(dir_list)), np.int32)
    save_root = "E:/DataSet/TLDETR_data_train/train/"
    for di in range(90, len(dir_list), 1):
        print(di, " ", dir_list[di])
        folder_name = os.path.basename(dir_list[di])

        file_list = []
        get_files(dir_list[di], file_list, "obj")
        tooth_data = read_data(file_list)

        lower_data = tooth_data[0]

        rot_matrix = data_ori_align(lower_data)
        tooth_data, tooth_data_points, matrix = sindata_rot_trans(lower_data, rot_matrix)


        np.save(save_root + folder_name + "_cv.npy", tooth_data_points)
        # for ki, tid in enumerate(tooth_data):
        #     tid, key_point, mesh = tooth_data[tid]
        #     data_points[tid-1, di] = len(key_point)
    # np.save("tooth_data.npy", data_points)

    #print("")
        # tooth_data = [tooth_data]
        # for type_, t_data in enumerate(tooth_data):
        #     visual_elements = []
        #     for i, tid in enumerate(t_data):
        #         tid, tooth_kp, mesh = t_data[tid]
        #
        #         visual_elements.append(mesh)
        #         current_tooth_color = get_tooth_color(tid)
        #         # 遍历该牙齿的所有关键点
        #         # if "WALA" in tooth_kp:
        #         #     del tooth_kp["WALA"]
        #
        #         for kp_i, kp_pos in tooth_kp.items():
        #             kp_name = kp_pos[0]
        #             kp_pos = kp_pos[1]
        #             # 提取缩写，防止 kp_name 是 "MCP_1" 这种格式
        #             short_name = kp_name.split("_")[0]
        #
        #             # 获取预定义颜色，如果没找到则默认使用白色
        #             point_color = kp_color_map.get(short_name, [255, 255, 255, 255])
        #
        #             sphere = trimesh.creation.uv_sphere(radius=0.5)
        #             sphere.visual.face_colors = point_color
        #
        #             # 平移并添加到 visual_elements
        #             translation = np.eye(4)
        #             translation[:3, 3] = kp_pos
        #             sphere.apply_transform(translation)
        #             visual_elements.append(sphere)
        #
        #             # 3. 打印调试信息（因为 trimesh 默认 viewer 很难直接在 3D 空间显示文字标签）
        #             #print(f"Tooth {tid} - Landmark: {kp_name} at {kp_pos}")
        #
        #         # 创建场景并显示
        #     scene = trimesh.Scene(visual_elements)
        #     scene.camera.perspective = False
        #
        #     # 2. 设置正面视角
        #     # 根据你的截图，牙齿的正面通常对应 (np.pi/2, 0, 0) 或者 (0, 0, 0)
        #     # 我们使用 set_camera 自动计算距离，确保模型填满窗口
        #     scene.set_camera(angles=(np.pi / 2, 0, 0), distance=100, center=scene.centroid-10)
        #
        #     scene.show()  # 这会打开一个交互式窗口


def rand_select_train_data():
    import random
    import shutil
    file_path = "E:/DataSet/mesh_tooth_landmark_data/TLDETR_data_train/train/"
    file_list = []
    get_files(file_path, file_list, ".npy")
    random.shuffle(file_list)

    save_root = "E:/DataSet/mesh_tooth_landmark_data/TLDETR_data_train/test/"
    for i in range(40):

        file_data = file_list[i]
        end_name = os.path.split(file_data)[-1]
        dst_path = save_root + end_name


        shutil.move(file_data, dst_path)




if __name__ == "__main__":

    #data_process()
    #toothMICCAI2022Data()
    #rand_select_train_data()
    print("")