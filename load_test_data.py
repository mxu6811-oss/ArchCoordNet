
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


def read_data(file_path):


    file_data = np.load(file_path, allow_pickle=True).item()

    teeth_landmarks = np.zeros((cfg.tooth_nums, max(cfg.tooth_landmark_nums)*2, 3), np.float32)
    tooth_mask = np.zeros((cfg.tooth_nums, max(cfg.tooth_landmark_nums)*2), np.int32)
    data_points = np.zeros((cfg.tooth_nums, cfg.sam_points, 3), np.float64)

    # random remove tooth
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


        sorted_key_idx = [cfg.fxiedPorder.index(k) for k in cfg.fxiedPorder if k in lcls]
        match_key_idx = [i+5 for i in range(match_dict.shape[0])]

        tooth_mask[int(key) - 1, sorted_key_idx] = 1
        tooth_mask[int(key) - 1, match_key_idx] = 1
        teeth_landmarks[int(key) - 1, sorted_key_idx, :] = sorted_dict
        teeth_landmarks[int(key) - 1, match_key_idx, :] = match_dict
        data_points[int(key) - 1] = select_points

    return data_points, teeth_landmarks, tooth_mask






class TestData():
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

        data_points = torch.tensor(data_points)
        tooth_point_mask = torch.tensor(tooth_point_mask)
        teeth_landmarks = torch.tensor(teeth_landmarks)

        return data_points, tooth_point_mask, teeth_landmarks