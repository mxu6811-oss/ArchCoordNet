#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import print_function
import sys
import os
import shutil  # 新增：跨平台文件复制，解决cp命令问题
# 获取当前工作目录的绝对路径
current_dir = os.path.abspath(os.getcwd())
# 插入到sys.path最头部（优先搜索），避免路径冲突
# 允许重复加载 OpenMP 库（Intel 官方提供的临时解决方案）
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
import time
import argparse
import torch
from torch.cuda.amp import autocast, GradScaler
import numpy as np
import torch.optim as optim
from scipy.spatial import KDTree
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from data_load.load_train_data import TrainData
from data_load.load_test_data import TestData
from torch.utils.data import DataLoader
from model_new2.tooth_landmark_net import ToothLandmark, dice_loss
# from model1.loss import GeometricReconstructionLoss, cen_points_relation_loss, symmetric_loss, spatial_Relation_Loss
import config.config as cfg
from util import IOStream
from model_new2.loss import matchLandmarkLoss, fixedLandmarkLoss
from util import cal_acc

def model_initial(model, model_name):
    # 加载预训练模型
    pretrained_dict = torch.load(model_name)["model_new2"]
    model_dict = model.state_dict()
    # 1. filter out unnecessary keys
    # pretrained_dictf = {k.replace('module.', ""): v for k, v in pretrained_dict.items() if k.replace('module.', "") in model_dict}
    pretrained_dictf = {k: v for k, v in pretrained_dict.items() if k in model_dict}
    # 2. overwrite entries in the existing state dict
    model_dict.update(pretrained_dictf)
    # 3. load the new state dict
    model.load_state_dict(model_dict)

    print("over")

def add_gaussion_noise(Rteeth_points):
    # add  noise
    scalek = np.random.randint(0, 150, 1)[0] / 1000.0
    gaussson_noise = torch.normal(0, 1, Rteeth_points.shape)
    gaussson_noise = gaussson_noise /torch.max(gaussson_noise)
    train_data = Rteeth_points + gaussson_noise.cuda().float()*scalek

    # Rteeth_points_numpy = Rteeth_points.cpu().numpy()[0]
    # gaussson_noise_numpy = train_data.cpu().numpy()[0]
    #
    # file_ = open("./outputs/tttt"  + ".txt", "w")
    # for tid in range(Rteeth_points_numpy.shape[0]):
    #     points = Rteeth_points_numpy[tid]
    #     for i in range(points.shape[0]):
    #         file_.write(str(points[i][0]) + " " + str(points[i][1]) + " " + str(points[i][2]) + "\n")
    #
    # file_.close()
    #
    # file_ = open("./outputs/ggggg.txt", "w")
    # for tid in range(Rteeth_points_numpy.shape[0]):
    #     points = gaussson_noise_numpy[tid]
    #     for i in range(points.shape[0]):
    #         file_.write(str(points[i][0]) + " " + str(points[i][1]) + " " + str(points[i][2]) + "\n")
    #
    # file_.close()


    return train_data

def calculate_segmentation_metrics(y_true, y_pred, num_classes):
    """
    计算分割指标: Accuracy, mIoU, DSC
    :param y_true: 真实标签 (N,)
    :param y_pred: 预测标签 (N,)
    [cite_start]:param num_classes: 类别总数 (论文中提到为 17 类，包含 16 颗牙齿和牙龈 )
    """
    # 1. 计算 Accuracy (Acc)
    # [cite_start]逻辑：预测正确的点数 / 总点数
    acc = np.mean(y_true == y_pred)

    # 初始化用于存储每类 IoU 和 DSC 的列表
    ious = []
    dices = []

    for i in range(num_classes):
        # 获取第 i 类的布尔掩码
        true_mask = (y_true == i)
        pred_mask = (y_pred == i)

        intersection = np.logical_and(true_mask, pred_mask).sum()
        union = np.logical_or(true_mask, pred_mask).sum()
        target_sum = true_mask.sum()
        pred_sum = pred_mask.sum()

        # 2. 计算 IoU (Intersection over Union)
        # [cite_start]逻辑：交集 / 并集
        if union == 0:
            iou = 1.0  # 如果该类在真值和预测中都不存在，视为满分
        else:
            iou = intersection / union
        ious.append(iou)

        # 3. 计算 DSC (Dice Similarity Coefficient)
        # [cite_start]逻辑：2 * 交集 / (预测数 + 真值数)
        if (target_sum + pred_sum) == 0:
            dice = 1.0
        else:
            dice = (2. * intersection) / (target_sum + pred_sum)
        dices.append(dice)

    # 计算均值 (mIoU)
    miou = np.mean(ious)
    # 计算均值 (mDSC)
    mdsc = np.mean(dices)

    return acc, miou, mdsc


def _init_():
    if not os.path.exists('outputs'):
        os.makedirs('outputs')
    if not os.path.exists('./outputs/' + args.exp_name):
        os.makedirs('./outputs/' + args.exp_name)
    if not os.path.exists('./outputs/' + args.exp_name + '/' + 'models'):
        os.makedirs('./outputs/' + args.exp_name + '/' + 'models')
    os.system('cp main_cls.py outputs' + '/' + args.exp_name + '/' + 'main_cls.py.backup')
    os.system('cp model1.py outputs' + '/' + args.exp_name + '/' + 'model1.py.backup')
    os.system('cp util.py outputs' + '/' + args.exp_name + '/' + 'util.py.backup')
    os.system('cp data.py outputs' + '/' + args.exp_name + '/' + 'data.py.backup')
def get_hotmap(data_points, teeth_landmarks, tooth_point_mask):

    mask = np.sum(tooth_point_mask, axis=-1)
    index = np.where(mask>=1)[0]

    heat_map = np.zeros((cfg.tooth_nums, cfg.sam_points, 1), np.float32)
    for id in index:
        points = data_points[id]
        landmarks = teeth_landmarks[id]
        mask = tooth_point_mask[id] > 0

        indices, distances = find_nearest_k_points(points, landmarks[mask], k=10)

        sort_idx = np.argsort(distances)
        indices_sorted = indices[sort_idx]
        distances_sorted = distances[sort_idx]

        # 2. 找到每个索引第一次出现的位置（即最小距离所在位置）
        _, unique_first_indices = np.unique(indices_sorted, return_index=True)

        # 3. 提取不重复索引及其对应的最小距离
        final_indices = indices_sorted[unique_first_indices]
        final_distances = distances_sorted[unique_first_indices]
        sigma = 0.7
        gaussian_weights = np.exp(-(final_distances ** 2) / (2 * sigma ** 2))
        gaussian_weights = np.sort(gaussian_weights)
        # 4. 填充 heat_map
        heat_map[id, final_indices, 0] = gaussian_weights

    return heat_map

def find_nearest_k_points(points, landmarks, k=5):
    """
    在 points 中寻找离 landmarks 中每个点最近的 K 个点
    """
    # 1. 构建 KDTree (对海量点云进行空间索引)
    tree = KDTree(points)

    # 2. 查询最近邻
    # distances: 每个 landmark 到其 K 个近邻的欧式距离
    # indices: 这 K 个近邻在原始 points 数组中的索引
    distances, indices = tree.query(landmarks, k=k)

    distances = distances.ravel()
    indices = indices.ravel()
    heat_map = np.zeros((points.shape[0], 1))
    # 3. 提取具体的点坐标
    # neighbors_pts 的形状为 (len(landmarks), K, 3)


    return indices, distances

def train(args, io):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    file_path = "E:/DataSet/TLDETR_data_train/train"
    train_loader = DataLoader(TrainData(file_path), num_workers=0,
                              batch_size=args.batch_size, shuffle=True, drop_last=True)

    file_path = "E:/DataSet/TLDETR_data_train/test"
    test_loader = DataLoader(TestData(file_path), num_workers=0,
                             batch_size=args.test_batch_size, shuffle=False, drop_last=False)
    device = torch.device("cuda" if args.cuda else "cpu")


    # Try to load models
    model = ToothLandmark()
    model_path = "./outputs/final_model.pth"
    #model_initial(model1, model_path)
    #
    #
    # input_data1 = torch.rand((1, 16, 512, 3)).cuda().float()
    # input_data2 = torch.ones((1, 16)).cuda().bool()
    # scripted_module = torch.jit.trace(model1.cuda().eval(), (input_data1, input_data2))
    # torch.jit.save(scripted_module, './save_model/tooth_landmarks.pt')
    # model1 = torch.jit.load('./save_model/tooth_landmarks.pt').cuda().eval().float()

    # model1 = nn.DataParallel(model1)
    print("Let's use", torch.cuda.device_count(), "GPUs!")

    if args.use_sgd:

        print("Use SGD")
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    else:
        print("Use Adam")
        opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    if args.scheduler == 'cos':
        scheduler = CosineAnnealingLR(optimizer, args.epochs, eta_min=1e-6, last_epoch = -1)
    elif args.scheduler == 'step':
        scheduler = StepLR(optimizer, step_size=20, gamma=0.7)
    model.cuda()

    scaler = GradScaler()
    inter_nums = len(train_loader)


    max_ap_ar = 0
    match_loss = matchLandmarkLoss()
    fixed_loss = fixedLandmarkLoss()
    for epoch in range(args.epochs):
        ####################
        # Train
        ####################
        total_loss = 0
        f_coord_loss = 0
        f_cls_loss = 0
        m_coord_loss = 0
        m_cls_loss = 0
        dice_loss_val = 0

        model.train()
        scheduler.step()
        tic = time.time()
        nums =0

        for batch_data, label_mask, label_landmarks in train_loader:

            nums = nums +1
            batch_data = batch_data.cuda().float()
            label_mask = label_mask.cuda().long()
            label_landmarks = label_landmarks.squeeze().cuda().float()
            mask = torch.sum(label_mask, dim=-1)
            mask_squeezed = mask.squeeze(0)
            fl_mask = label_mask.squeeze()[..., :5].bool()
            match_mask = label_mask.squeeze()[..., 5:].bool()
            fl_landmarks = label_landmarks[:, :5, :]
            ml_landmarks = label_landmarks[:, 5:, :]
            # 生成heat_map：调用你现成的get_hotmap函数，转tensor+cuda
            # 先转numpy（get_hotmap基于numpy），再转回torch
            batch_data_np = batch_data.squeeze(0).detach().cpu().numpy()  # [16, 512, 3] → [tooth_nums, sam_points, 3]
            label_landmarks_np = label_landmarks.detach().cpu().numpy()  # [16, N, 3]
            label_mask_np = label_mask.squeeze(0).detach().cpu().numpy()  # [16, N]
            heat_map_np = get_hotmap(batch_data_np, label_landmarks_np, label_mask_np)
            heat_map = torch.from_numpy(heat_map_np).cuda().float().float().squeeze(-1)  # 转tensor并移到GPU
            optimizer.zero_grad()
            with autocast():

                prelandmarks, matchLandmarks,heat_out = model(batch_data, mask)
            diceloss_ = dice_loss(heat_out[mask_squeezed>=1],heat_map[mask_squeezed>=1])
            f_coord_loss_, f_cls_loss_ = model.fixed_loss(prelandmarks, fl_landmarks, fl_mask)
            floss=f_coord_loss_+f_cls_loss_

            if torch.sum(match_mask) > 0:
                m_coord_loss_,  m_cls_loss_ = model.match_loss(matchLandmarks, ml_landmarks, match_mask)
                mloss=m_coord_loss_+m_cls_loss_
                loss = floss + mloss + diceloss_
            else:
                loss = floss + diceloss_

            # prelandmarks_numpy = prelandmarks.squeeze().detach().cpu().numpy()
            # label_landmarks_numpy = label_landmarks.squeeze().detach().cpu().numpy()

            scaler.scale(loss).backward()
            # Unscales gradients and calls
            scaler.step(optimizer)
            # Updates the scale for next iteration
            scaler.update()

            total_loss += loss.item()
            f_coord_loss += f_coord_loss_.item()
            f_cls_loss += f_cls_loss_.item()
            m_coord_loss += m_coord_loss_.item()
            m_cls_loss += m_cls_loss_.item()

            if nums % cfg.LOSSNUMS == 0:
                toc = time.time()
                total_loss = total_loss / cfg.LOSSNUMS
                f_coord_loss = f_coord_loss / cfg.LOSSNUMS
                f_cls_loss = f_cls_loss / cfg.LOSSNUMS
                m_coord_loss = m_coord_loss / cfg.LOSSNUMS
                m_cls_loss = m_cls_loss / cfg.LOSSNUMS
                print("lr = ", optimizer.param_groups[0]['lr'], "\n")
                print(
                    'epoch %d /%d,epoch %d /%d, total_loss: %.6f, f_coord_loss: %.6f, f_cls_loss: %.6f, m_coord_loss: %.6f, m_cls_loss: %.6f, const time: %.6f' % (
                        epoch, args.epochs, nums, inter_nums, total_loss, f_coord_loss, f_cls_loss, m_coord_loss, m_cls_loss, toc - tic))
                print("\n")
                total_loss= 0
                f_coord_loss = 0
                f_cls_loss = 0
                m_coord_loss = 0
                m_cls_loss = 0
                tic = time.time()

        eval_interval = 20  # 可改为 10、20 等
        if epoch + 1 >= 50 and (epoch + 1) % eval_interval == 0:
            model.eval()

            fm_cdv, f_cdv, m_cdv, all_metrics = cal_acc(model, test_loader)
            ap_v = np.mean(np.array(list(all_metrics["AP"].values())))
            ar_v = np.mean(np.array(list(all_metrics["AR"].values())))
            ap_ar_v = (ap_v + ar_v) /2.0
            if ap_ar_v > max_ap_ar:
                max_ap_ar = ap_ar_v
                torch.save({'model1': model.state_dict(), 'epoch': epoch}, 'outputs/' + 'best.pth')
            print("max_ap_ar = ", max_ap_ar)
            print("currenct_f_cdv = ", f_cdv)
            print("currenct_m_cdv = ", m_cdv)
            print(all_metrics["AP"])
            print(all_metrics["AR"])

    # 保存最终模型
    torch.save({'model1': model.state_dict(), 'epoch': epoch}, 'outputs/final_model' + "" + '.pth')

    # 最终评估
    print("\n" + "=" * 60)
    print("Final Evaluation on Test Set")
    print("=" * 60)

    model.eval()
    fm_cdv, f_cdv, m_cdv, all_metrics = cal_acc(model, test_loader)
    ap_v = np.mean(np.array(list(all_metrics["AP"].values())))
    ar_v = np.mean(np.array(list(all_metrics["AR"].values())))
    ap_ar_v = (ap_v + ar_v) / 2.0

    print("Final Model Results:")
    print("max_ap_ar = ", ap_ar_v)
    print("currenct_f_cdv = ", f_cdv)
    print("currenct_m_cdv = ", m_cdv)
    print(all_metrics["AP"])
    print(all_metrics["AR"])

    # 如果 best.pth 存在，也评估最佳模型
    best_model_path = 'outputs/best.pth'
    if os.path.exists(best_model_path):
        print("\n" + "-" * 40)
        print("Best Model Evaluation:")
        print("-" * 40)

        # 加载最佳模型
        checkpoint = torch.load(best_model_path)
        model.load_state_dict(checkpoint['model1'])
        model.eval()

        fm_cdv, f_cdv, m_cdv, all_metrics = cal_acc(model, test_loader)
        ap_v = np.mean(np.array(list(all_metrics["AP"].values())))
        ar_v = np.mean(np.array(list(all_metrics["AR"].values())))
        ap_ar_v = (ap_v + ar_v) / 2.0

        print("max_ap_ar = ", ap_ar_v)
        print("currenct_f_cdv = ", f_cdv)
        print("currenct_m_cdv = ", m_cdv)
        print(all_metrics["AP"])
        print(all_metrics["AR"])

    print("=" * 60)





if __name__ == "__main__":


    # Training settings
    parser = argparse.ArgumentParser(description='Point Cloud Recognition')
    parser.add_argument('--exp_name', type=str, default='cls_1024', metavar='N',
                        help='Name of the experiment')
    parser.add_argument('--model1', type=str, default='dgcnn', metavar='N',
                        choices=['pointnet', 'dgcnn'],
                        help='Model to use, [pointnet, dgcnn]')
    parser.add_argument('--dataset', type=str, default='modelnet40', metavar='N',
                        choices=['modelnet40'])
    parser.add_argument('--batch_size', type=int, default=1, metavar='batch_size',
                        help='Size of batch)')
    parser.add_argument('--test_batch_size', type=int, default=1, metavar='batch_size',
                        help='Size of batch)')
    parser.add_argument('--epochs', type=int, default=151, metavar='N',
                        help='number of episode to train ')
    parser.add_argument('--use_sgd', type=bool, default=True,
                        help='Use SGD')
    parser.add_argument('--lr', type=float, default=1.5*1e-4, metavar='LR',
                        help='learning rate (default: 0.001, 0.1 if using sgd)')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                        help='SGD momentum (default: 0.9)')
    parser.add_argument('--scheduler', type=str, default='cos', metavar='N',
                        choices=['cos', 'step'],
                        help='Scheduler to use, [cos, step]')
    parser.add_argument('--no_cuda', type=bool, default=False,
                        help='enables CUDA training')
    parser.add_argument('--seed', type=int, default=1, metavar='S',
                        help='random seed (default: 1)')
    parser.add_argument('--eval', type=bool, default=False,
                        help='evaluate the model1')
    parser.add_argument('--num_points', type=int, default=2048,
                        help='num of points to use')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='initial dropout rate')
    parser.add_argument('--emb_dims', type=int, default=2048, metavar='N',
                        help='Dimension of embeddings')
    parser.add_argument('--k', type=int, default=40, metavar='N',
                        help='Num of nearest neighbors to use')
    parser.add_argument('--model_path', type=str, default='', metavar='N',
                        help='Pretrained model1 path')
    args = parser.parse_args()

    _init_()

    io = IOStream('outputs/' + args.exp_name + '/run.log')
    io.cprint(str(args))

    args.cuda = not args.no_cuda and torch.cuda.is_available()
    # torch.manual_seed(args.seed)
    if args.cuda:
        io.cprint(
            'Using GPU : ' + str(torch.cuda.current_device()) + ' from ' + str(torch.cuda.device_count()) + ' devices')
        torch.cuda.manual_seed(args.seed)
    else:
        io.cprint('Using CPU')

    if not args.eval:
        train(args, io)
