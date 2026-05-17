
import os
import copy
import torch
import numpy as np
from data_load.util import rotate_maxtrix
from config import config as cfg


def get_files(file_dir, file_list, type_str):

    for file_ in os.listdir(file_dir):
        path = os.path.join(file_dir, file_)
        if os.path.isdir(path):
            get_files(path, file_list, type_str)
        else:
            if file_.rfind(type_str) !=-1:
                file_list.append(path)

def st_random_axis_rotate(data_points, landmarks):

    v1 = np.sign(np.random.normal(0, 1, size=(1))[0])
    rotaxis = np.random.random(3) * 2 - 1 + 0.01
    rotaxis = rotaxis / np.linalg.norm(rotaxis)

    angle_ = v1 * cfg.Angles[np.random.randint(0, len(cfg.Angles), 1)[0]]  # [-10°--10°]
    rt = rotate_maxtrix(rotaxis, angle_)
    rt = rt[0:3, 0:3]
    cp = np.mean(data_points, axis=0, keepdims=True)
    data_points = data_points - cp
    landmarks = landmarks - cp

    data_points = (rt.dot(data_points.T)).T + cp
    landmarks = (rt.dot(landmarks.T)).T + cp


    return data_points, landmarks


def random_remove_tooth(file_data):
    key = np.array(list(file_data.keys()))
    nums = key.shape[0]
    if nums<= cfg.max_remove_nums*2:

        return file_data

    rotate_nums = np.random.randint(0, cfg.max_remove_nums, 1)[0]
    rotate_index = [i for i in range(nums)]
    np.random.shuffle(rotate_index)
    select_index = rotate_index[rotate_nums:]
    select_key = key[select_index]

    file_data_ = { tid:  file_data[tid] for i, tid in enumerate(file_data) if tid in select_key}

    return file_data_

# def read_data(file_path):
#
#
#     file_data = np.load(file_path, allow_pickle=True).item()
#
#     teeth_landmarks = []
#     tooth_mask = np.zeros((cfg.tooth_nums, max(cfg.tooth_landmark_nums)), np.int32)
#     #tooth_mask = np.zeros((cfg.tooth_nums), np.int32)
#     data_points = np.zeros((cfg.tooth_nums, cfg.sam_points, 3), np.int32)
#
#     # random remove tooth
#     file_data = random_remove_tooth(file_data)
#
#     teeth_nums = []
#     for key in file_data:
#
#         landmarks_ = file_data[key][0]
#
#         mesh_points = np.array(file_data[key][1])
#         se_index = np.random.randint(0, mesh_points.shape[0], cfg.sam_points)
#         select_points = mesh_points[se_index]
#
#         if len(landmarks_)>cfg.maxlandnums:
#             continue
#
#         lcls, lcoord = [], []
#         for i in range(len(landmarks_)):
#             cls, coord = landmarks_[i]
#             lcls.append(cls)
#             lcoord.append(coord)
#
#         sorted_dict = np.array([lcoord[lcls.index(k)] for k in cfg.fxiedPorder if k in lcls])
#
#
#         if 0 == np.random.randint(0, 3, 1):
#             select_points, sorted_dict = st_random_axis_rotate(select_points, np.array(sorted_dict))
#
#         data_points[int(key) - 1] = select_points
#
#         sorted_key_idx = [cfg.fxiedPorder.index(k) for k in cfg.fxiedPorder if k in lcls]
#         tooth_mask[int(key) - 1, sorted_key_idx] = 1
#
#         #tooth_mask[int(key) - 1] = len(sorted_dict)
#
#         teeth_landmarks.append(sorted_dict)
#         teeth_nums.append(key)
#
#     teeth_nums = np.array(teeth_nums)
#     order_index = np.argsort(teeth_nums)
#     teeth_landmarks = np.concatenate([teeth_landmarks[ki] for ki in order_index], axis=0)
#
#     return data_points, teeth_landmarks, tooth_mask

def read_data(file_path):


    file_data = np.load(file_path, allow_pickle=True).item()

    teeth_landmarks = np.zeros((cfg.tooth_nums, max(cfg.tooth_landmark_nums)*2, 3), np.float32)
    tooth_mask = np.zeros((cfg.tooth_nums, max(cfg.tooth_landmark_nums)*2), np.int32)
    data_points = np.zeros((cfg.tooth_nums, cfg.sam_points, 3), np.float64)

    # random remove tooth
    file_data = random_remove_tooth(file_data)

    for key in file_data:

        landmarks_ = file_data[key][0]
        mesh_points = np.array(file_data[key][1])
        se_index = np.random.randint(0, mesh_points.shape[0], cfg.sam_points)
        select_points = mesh_points[se_index]

        if len(landmarks_)>cfg.maxlandnums:
            continue

        lcls, lcoord = [], []
        for i in range(len(landmarks_)):
            cls, coord = landmarks_[i]
            lcls.append(cls)
            lcoord.append(coord)

        sorted_dict = np.array([lcoord[lcls.index(k)] for k in cfg.fxiedPorder if k in lcls]).reshape(-1, 3)
        match_dict = np.array([lcoord[mi] for mi in range(len(lcls)) if lcls[mi] in cfg.matchPorder]).reshape(-1, 3)

        merge_dict = np.concatenate([sorted_dict, match_dict], axis=0)
        if 0 == np.random.randint(0, 3, 1):
            select_points, merge_dict = st_random_axis_rotate(select_points, merge_dict)

        sorted_dict = merge_dict[:sorted_dict.shape[0], :]
        match_dict = merge_dict[sorted_dict.shape[0]:, :]

        sorted_key_idx = [cfg.fxiedPorder.index(k) for k in cfg.fxiedPorder if k in lcls]
        match_key_idx = [i+5 for i in range(match_dict.shape[0])]

        tooth_mask[int(key) - 1, sorted_key_idx] = 1
        tooth_mask[int(key) - 1, match_key_idx] = 1
        teeth_landmarks[int(key) - 1, sorted_key_idx, :] = sorted_dict
        teeth_landmarks[int(key) - 1, match_key_idx, :] = match_dict
        data_points[int(key) - 1] = select_points

    return data_points, teeth_landmarks, tooth_mask


def random_axis_rotate(data_points, landmarks):

    v1 = np.sign(np.random.normal(0, 1, size=(1))[0])
    rotaxis = np.random.random(3) * 2 - 1 + 0.01
    rotaxis = rotaxis / np.linalg.norm(rotaxis)

    angle_ = v1 * cfg.Angles[np.random.randint(0, len(cfg.Angles), 1)[0]]  # [-10°--10°]
    rt = rotate_maxtrix(rotaxis, angle_)
    rt = rt[0:3, 0:3]

    TN, PN, CN = data_points.shape
    data_points = data_points.reshape(TN*PN, CN)
    data_points = (rt.dot(data_points.T)).T

    TNl, PNl, CNl = landmarks.shape
    landmarks = landmarks.reshape(TNl*PNl, CNl)
    landmarks = (rt.dot(landmarks.T)).T

    data_points = data_points.reshape(TN, PN, CN)
    landmarks = landmarks.reshape(TNl, PNl, CNl)

    return data_points, landmarks




class TrainData():
    def __init__(self, file_root):
        self.data_dir = file_root

        self.train_list = None
        self.prepare(self.data_dir)

    def prepare(self, file_path):

        file_list = []
        get_files(file_path, file_list, "npy")

        self.train_list = file_list

    def __len__(self):
        return len(self.train_list)

    def __getitem__(self, item):

        file_path = self.train_list[item]

        data_points, teeth_landmarks, tooth_point_mask = read_data(file_path)
        av = np.sum(tooth_point_mask)


        tooth_mask = np.sum(tooth_point_mask, axis=1)


        #Decentering data
        cpoint = np.mean(data_points[tooth_mask >=1].reshape(-1, 3), axis=0, keepdims=True)
        data_points[tooth_mask >=1] = data_points[tooth_mask >=1] - cpoint.reshape(1, 1, 3)
        teeth_landmarks[tooth_mask >=1]  = teeth_landmarks[tooth_mask >=1]  - cpoint


        #random axis rotate
        data_points, teeth_landmarks = random_axis_rotate(data_points, teeth_landmarks)



        data_points = torch.tensor(data_points)
        tooth_point_mask = torch.tensor(tooth_point_mask)
        teeth_landmarks = torch.tensor(teeth_landmarks)

        return data_points, tooth_point_mask, teeth_landmarks