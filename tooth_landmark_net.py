
from functools import partial
import torch

import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import PatchEmbed, Block
from model_new2.pos_embed import PositionalEncoding
from model_new2.jitblock import JiTBlock
from model_new2.transformer import Transformer
from model_new2.loss import matchLandmarkLoss, fixedLandmarkLoss
##############################################################
from config import config

def dice_loss(score, target):
    """
    Dice Loss for heatmap prediction
    """
    target = target.float()
    smooth = 1e-5
    intersect = torch.sum(score * target)
    y_sum = torch.sum(target * target)
    z_sum = torch.sum(score * score)
    loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
    loss = 1 - loss
    return loss

class fixedLandmarkPredictor(nn.Module):
    def __init__(self, input_channels, share_channels, num_teeth=16, key_nums=5):
        """
        Args:
            input_channels (int): 输入特征的通道数 C
            num_teeth (int): 牙齿数量，默认为 16
            out_dims_list (list): 长度为 16 的列表，包含每颗牙齿对应的关键点坐标输出维度 (如 x,y 坐标总数)
        """
        super(fixedLandmarkPredictor, self).__init__()

        self.num_teeth = num_teeth
        # 确保通道数能被 17 整除，或者根据你的需求手动指定分块大小
        self.chunk_size = (input_channels -share_channels) // num_teeth

        # 定义 16 个独立的回归头
        # 每个回归头包含两个全连接层
        self.heads = nn.ModuleList()


        # 每个分支的输入 = 专属特征(chunk_size) + 共享特征(chunk_size)
        in_features = input_channels#self.chunk_size + share_channels
        out_features = key_nums

        self.heads = nn.Sequential(
            nn.Linear(in_features, in_features // 2),
            nn.LeakyReLU(),
            nn.Linear(in_features // 2, out_features*(3+1))
        )


    def forward(self, x):
        """
        x shape: (batch_size, C)
        """
        # 预测关键点
        out = self.heads(x)

        return out  # 返回包含 16 个 Tensor 的列表

class matchLandmarkPredictor(nn.Module):
    def __init__(self, input_channels, share_channels, num_teeth=16, key_nums=5):
        """
        Args:
            input_channels (int): 输入特征的通道数 C
            num_teeth (int): 牙齿数量，默认为 16
            out_dims_list (list): 长度为 16 的列表，包含每颗牙齿对应的关键点坐标输出维度 (如 x,y 坐标总数)
        """
        super(matchLandmarkPredictor, self).__init__()

        self.num_teeth = num_teeth
        # 确保通道数能被 17 整除，或者根据你的需求手动指定分块大小
        self.chunk_size = (input_channels -share_channels) // num_teeth

        # 定义 16 个独立的回归头
        # 每个回归头包含两个全连接层
        self.heads = nn.ModuleList()


        # 每个分支的输入 = 专属特征(chunk_size) + 共享特征(chunk_size)
        in_features = input_channels#self.chunk_size + share_channels
        out_features = key_nums

        self.heads = nn.Sequential(
            nn.Linear(in_features, in_features//2),
            nn.LeakyReLU(),
            nn.Linear(in_features//2, out_features*(3+3 +1))
        )


    def forward(self, x):
        """
        x shape: (batch_size, C)
        """
        # 预测关键点
        out = self.heads(x)

        return out  # 返回包含 16 个 Tensor 的列表


class HeatmapPredictor(nn.Module):
    """热图预测头"""

    def __init__(self, input_channels, num_points=512):
        super(HeatmapPredictor, self).__init__()
        self.num_points = num_points
        # 将每颗牙齿的特征映射到点云每个点的热图值
        self.heatmap_head = nn.Sequential(
            nn.Linear(input_channels, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_points)
        )

    def forward(self, x):
        """
        x: (16, embed_dim) 每颗牙齿的特征
        return: (16, num_points) 每颗牙齿点云的热图
        """
        heat = self.heatmap_head(x)
        return heat

class ToothLandmark(nn.Module):
    """ Masked Autoencoder with VisionTransformer backbone
    """

    def __init__(self, embed_dim=256, depth=4, num_heads=4,
        mlp_ratio=2, norm_layer=partial(nn.LayerNorm, eps=1e-6)):
        super(ToothLandmark, self).__init__()

        # --------------------------------------------------------------------------
        # MAE encoder specifics
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.linear1 = nn.Linear(3, embed_dim)
        self.linear2 = nn.Linear(3, embed_dim)
        norm_layer=partial(nn.LayerNorm, eps=1e-6)

        self.Tsencoders = nn.ModuleList([
            Block(dim=embed_dim, num_heads=embed_dim // 64, mlp_ratio=mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for i in range(depth)])
        self.Tcencoders = nn.ModuleList([
            Transformer(dim=embed_dim, num_heads=embed_dim // 64, mlp_ratio=mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for i in range(depth)])

        self.datap = nn.Parameter(torch.zeros(1, config.tooth_nums, 1, embed_dim)).cuda().float()
        self.w1 = nn.Parameter(torch.zeros(1, config.sam_points, 1)).cuda().float()

        self.encoder_embed = nn.Parameter(torch.zeros(1, config.tooth_nums, embed_dim), requires_grad=False)

        self.trans_ = nn.ModuleList([
            JiTBlock(hidden_size=embed_dim, num_heads=embed_dim // 64, mlp_ratio=mlp_ratio, attn_drop=0.0, proj_drop=0.0)
            for i in range(depth)])
        input_channels = embed_dim-64 + 64*config.tooth_nums
        self.linearMap = nn.Linear(embed_dim*2, embed_dim*4)
        self.linearMap1 = nn.Linear(embed_dim*4, embed_dim*4)
        self.norm = nn.LayerNorm(embed_dim*4)

        self.linearh= nn.Linear(1, embed_dim)
        self.heat_out = nn.Sequential(nn.Linear(embed_dim, embed_dim),
                                      nn.LeakyReLU(0.2),
                                      nn.Linear(embed_dim, 1))

        self.fixedlandmarks1 = fixedLandmarkPredictor(input_channels=embed_dim*4, share_channels=embed_dim - 64,
                                                        num_teeth=16, key_nums=config.fxid_tnums)

        self.matchLandmarks = matchLandmarkPredictor(input_channels=embed_dim*4, share_channels=embed_dim-64,
                                                        num_teeth=16, key_nums=config.match_tnums)

        # 添加热图预测头
        self.heatmap_head = HeatmapPredictor(input_channels=embed_dim*4, num_points=config.sam_points)

        self. match_loss = matchLandmarkLoss()
        self.fixed_loss = fixedLandmarkLoss()
        # self.initialize_weights()

        self._init_weights(self.matchLandmarks)
        self._init_weights(self.fixedlandmarks1)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def initialize_weights(self):
        # initialization

        # initialize (and freeze) pos_embed by sin-cos embedding
        pos_embed1 = PositionalEncoding(self.encoder_embed.shape[1], self.encoder_embed.shape[2], self.device)
        self.encoder_embed.data.copy_(pos_embed1.float().unsqueeze(0))

    def forward(self, p_points,  trans_mask):

        trans_mask = trans_mask > 0
        TB, TN, N, C = p_points.shape

        cpoints = torch.mean(p_points, dim=-2)
        p_points = p_points - cpoints.unsqueeze(dim=-2)
        points = self.linear1(p_points)
        cpoints = self.linear2(cpoints)


        # points = points[trans_mask]
        # cpoints = cpoints[trans_mask].unsqueeze(dim=0)
        TB, TN, N, C = points.shape
        points = points.reshape(TB* TN, N, C)


        teeths = []
        for blk in self.Tsencoders:
            points = blk(points)
            teeths.append(points)

        for blk in self.Tcencoders:
            cpoints = blk(cpoints, trans_mask)

        x = teeths[-1]#torch.stack(teeths).sum(dim=0)#

        #condtion = cpoints.permute(1, 0, 2) + self.encoder_embed[trans_mask].unsqueeze(dim=1)
        condtion = (cpoints + self.encoder_embed.expand(TB, -1, -1)).reshape(TB* TN, C).unsqueeze(dim=1)

        xxin =[]
        for blk in self.trans_:
            x = blk(x, condtion)
            xxin.append(x)
        #xxin = torch.max(torch.cat(xxin, dim=-1), dim=1, keepdim=True)[0]

        heat_out = self.heat_out(xxin[-1])

        linearh = self.linearh(heat_out)
        xxin = torch.cat([linearh, torch.cat(xxin[-1:], dim=-1)], dim=-1)
        x = self.linearMap(xxin)

        x = torch.max(x, dim=1, keepdim=True)[0]


        x = self.linearMap1(x)


        # restored_x = torch.zeros((TN, x.size(1), x.size(2)), device = x.device, dtype = x.dtype)
        # indices = torch.nonzero(trans_mask.squeeze() > 0).squeeze()
        # # 3. 将计算好的特征 x 填回到对应位置
        # restored_x[indices] = x

        restored_x = x.squeeze(1)#(TB*TN,embed_dim*4)

        fixedlandmarks = self.fixedlandmarks1(restored_x)
        matchLandmarks = self.matchLandmarks(restored_x)
        heat_out = self.heatmap_head(restored_x)  # (TB*TN, num_points)

        fixedlandmarks = fixedlandmarks.reshape(TB*TN, -1)
        matchLandmarks = matchLandmarks.reshape(TB* TN, -1)
        heat_out_map = heat_out.reshape(TB * TN, config.sam_points)

        return fixedlandmarks, matchLandmarks, heat_out_map












