import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules.block import DFL
from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.head import Detect

class DynamicConv(nn.Module):
    """动态卷积层：根据输入生成卷积核权重"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, groups=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.groups = groups

        # 权重生成网络：全局池化 -> 展平 -> 两层线性 -> Sigmoid
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, in_channels // 4),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // 4,
                      out_channels * in_channels // groups * kernel_size * kernel_size),
            nn.Sigmoid()
        )
        # 基础卷积核（可学习）
        self.conv_weight = nn.Parameter(
            torch.Tensor(out_channels, in_channels // groups, kernel_size, kernel_size)
        )
        nn.init.kaiming_uniform_(self.conv_weight, a=math.sqrt(5))

    def forward(self, x):
        B, C, H, W = x.shape
        # 生成动态权重系数
        weight_coeff = self.fc(x).view(
            B, self.out_channels, self.in_channels // self.groups,
            self.kernel_size, self.kernel_size
        )
        # 动态权重 = 基础权重 × 系数
        dynamic_weight = self.conv_weight.unsqueeze(0) * weight_coeff
        dynamic_weight = dynamic_weight.view(
            B * self.out_channels, self.in_channels // self.groups,
            self.kernel_size, self.kernel_size
        )
        # 将输入按 batch 维度拼接，使用分组卷积实现每个样本独立卷积
        x = x.view(1, B * self.in_channels, H, W)
        out = F.conv2d(
            x, dynamic_weight,
            stride=self.stride, padding=self.kernel_size // 2,
            groups=B * self.groups
        )
        out = out.view(B, self.out_channels, out.shape[2], out.shape[3])
        return out


class DynamicDetect(Detect):
    """动态检测头，继承自 YOLO 标准 Detect"""
    def __init__(self, nc=80, ch=(), reg_max=16, end2end=False):
        # 1. 调用父类初始化（只传 nc 和 ch，因为父类只接受这两个参数）
        super().__init__(nc, ch)

        # 2. 覆盖父类的默认属性
        self.reg_max = reg_max
        self.end2end = end2end
        self.no = nc + self.reg_max * 4

        # 3. 计算中间通道数（与父类逻辑一致）
        c2 = max((16, ch[0] // 4, self.reg_max * 4))
        c3 = max(ch[0], min(self.nc, 100))

        # 4. 创建共享的动态卷积层（所有尺度共享）
        self.dyn_conv1 = DynamicConv(c2, c2)   # 用于回归分支
        self.dyn_conv2 = DynamicConv(c3, c3)   # 用于分类分支

        # 5. 重新构建 cv2 和 cv3，使用动态卷积替代第二个普通卷积
        self.cv2 = nn.ModuleList()
        self.cv3 = nn.ModuleList()
        for x in ch:
            self.cv2.append(nn.Sequential(
                Conv(x, c2, 3),            # 第一层普通卷积
                self.dyn_conv1,            # 动态卷积（共享）
                nn.Conv2d(c2, 4 * self.reg_max, 1)   # 输出边界框系数
            ))
            self.cv3.append(nn.Sequential(
                Conv(x, c3, 3),
                self.dyn_conv2,
                nn.Conv2d(c3, self.nc, 1)            # 输出类别分数
            ))

        # 6. 若启用 end2end，复制一份用于一对一分支
        if self.end2end:
            self.one2one_cv2 = copy.deepcopy(self.cv2)
            self.one2one_cv3 = copy.deepcopy(self.cv3)

        # 7. 重新创建 DFL 层（因为父类基于 reg_max=16 创建的，现在需要更新）
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()