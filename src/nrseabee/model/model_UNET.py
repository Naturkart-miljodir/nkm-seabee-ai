# %% LIB
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
# import torchvision.models

from . import backbone_resnet
# import importlib, sys
# importlib.reload(sys.modules["backbone_resnet"])
# ref: model cache: ~/.cache/torch/hub/checkpoints/
# ref: https://github.com/usuyama/pytorch-unet/blob/master/pytorch_unet_resnet18_colab.ipynb
# ref: the above, plot clip 1 -> 255
# ref: https://github.com/milesial/Pytorch-UNet/blob/master/unet/unet_model.py
# ref: https://github.com/qubvel/segmentation_models.pytorch/blob/a542c55575980aa19076bc53595c86df2b4103e3/segmentation_models_pytorch/losses/_functional.py#L228

# self.resnet = torchvision.models.resnet18(pretrained=pretrained_local)
# if pretrained:
    # resnet.load_state_dict(torch.load(RES18_PATH))
# self.base_layers = list(self.resnet.children())

# %% LOW_LV
class ConvBlock3x3(nn.Sequential):
    def __init__(self, inplanes, planes, dilation=1):
        super().__init__(
            nn.Conv2d(inplanes, planes, 3, padding=dilation,  dilation=dilation, bias=False),
            nn.BatchNorm2d(planes),
            nn.ReLU(inplace=True)
        )

class ConvBlock1x1(nn.Sequential):
    def __init__(self, inplanes, planes):
        super().__init__(
            nn.Conv2d(inplanes, planes, 1, bias=False),
            nn.BatchNorm2d(planes),
            nn.ReLU(inplace=True)
        )

# class ConvBlock(nn.Sequential):
    # def __init__(self, inplanes, planes, kernel, padding):
        # super().__init__(
            # nn.Conv2d(inplanes, planes, kernel, padding=padding),
            # nn.ReLU(inplace=True)
        # )

# %% MID_LV
class UpBlock(nn.Module):
    def __init__(self, high_lv_planes, low_lv_planes, planes, dilation=1):
        super().__init__()

        self.conv1x1 = ConvBlock1x1(high_lv_planes, planes)
        self.conv3x3 = ConvBlock3x3(low_lv_planes+planes, planes, dilation=dilation)

    def forward(self, x, x_low_lv):
        x = self.conv1x1(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = torch.cat([x, x_low_lv], dim=1)
        x = self.conv3x3(x)
        return x

# %% RESNETUNET
# TODO: INPUT not 2^n
class ResUNET(nn.Module):
    def __init__(self, in_channels: int=3, n_classes: int=10, n_features: int=64, inplanes_data=3, pretrained_local: bool=True, backbone: str="resnet50") -> None:
        super().__init__()

        # resnet = backbone_resnet.resnet34(pretrained=pretrained_local)
        if backbone == "resnet50":
            if in_channels == 3:
                resnet = backbone_resnet.resnet50(inplanes_data=3, pretrained=pretrained_local)#replace_stride..., DO NOT change num_classes if pretrained
            else:
                resnet = backbone_resnet.resnet50(inplanes_data=in_channels, pretrained=False)
            # resnet = backbone_resnet.resnet50(pretrained=pretrained_local, replace_stride_with_dilation=[False, True, True])#replace_stride...
            planes = (64, 256, 512, 1024, 2048)
            # self.up4 = UpBlock(planes[4], planes[3], planes[2])#1/16, 2048 -> 512
            # self.up4 = UpBlock(planes[4], planes[3], planes[2], dilation=6)#1/16, 2048 -> 512
            self.up3 = UpBlock(planes[3], planes[2], planes[1])# 1024->256
            self.up2 = UpBlock(planes[2], planes[1], planes[1])#1/4, 512->256
            self.up1 = UpBlock(planes[1], planes[0], planes[0])#1/2, 256->64
            # self.up0 = UpBlock(planes[0], n_features, n_features)#1, 64+64->64
            # self.intial3x3 = nn.ModuleList([ConvBlock3x3(3, n_features), ConvBlock3x3(n_features, n_features)])

        elif backbone == "resnet34":
            resnet = backbone_resnet.resnet34(pretrained=pretrained_local)#replace_stride...
            planes = (64, 64, 128, 256, 512)
            # self.up4 = UpBlock(planes[4], planes[3], planes[3])# 512->256
            self.up3 = UpBlock(planes[3], planes[2], planes[2])# 256->128
            self.up2 = UpBlock(planes[2], planes[1], planes[1])# 128->64
            self.up1 = UpBlock(planes[1], planes[0], planes[0])# 64->64

        self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)# 1/2, 64-64 (res35-res50)
        self.layer1 = nn.Sequential(resnet.maxpool, resnet.layer1)# 1/4, 64-256
        self.layer2 = resnet.layer2# 1/8, 128-512
        self.layer3 = resnet.layer3# 1/16, 256-1024
        # self.down4 = resnet.layer4# 1/32, 512-2048

        # self.dropout = nn.Dropout(0.5)
        self.final = nn.Conv2d(n_features, n_classes, 1)

        for child in self.children():
            if isinstance(child, UpBlock):
                for m in child.modules():
                    if isinstance(m, nn.Conv2d):
                        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                        if m.bias is not None:
                            nn.init.constant_(m.weight, 1)
                            nn.init.constant_(m.bias, 0)

        nn.init.kaiming_normal_(self.final.weight, mode="fan_out", nonlinearity="relu")
        if self.final.bias is not None:
            nn.init.constant_(self.final.bias, 0)

        if in_channels > 3 and pretrained_local:
            resnet_pretrained = backbone_resnet.resnet50(pretrained=True)#replace_stride..., DO NOT change num_classes if pretrained
            wP = copy.deepcopy(resnet_pretrained.conv1.state_dict())["weight"]
            for w in self.layer0[0].parameters():
                for i in range(0, in_channels - wP.shape[1]):
                    wP = torch.cat((wP, wP[:,2,:,:].unsqueeze(1)), 1)
                w.data.copy_(wP)

            self.layer0[1].load_state_dict(resnet_pretrained.bn1.state_dict())
            self.layer1[1].load_state_dict(resnet_pretrained.layer1.state_dict())
            self.layer2.load_state_dict(resnet_pretrained.layer2.state_dict())
            self.layer3.load_state_dict(resnet_pretrained.layer3.state_dict())


    def forward(self, x):
        in_size = x.size()

        # x_original = self.intial3x3(x)
        x0 = self.layer0(x)# 1/2, 64
        x1 = self.layer1(x0)# 1/4, 256
        x2 = self.layer2(x1)# 1/8, 512
        x3 = self.layer3(x2)# 1/16, 1024
        # x4 = self.down4(x3)# 1/32, 2048

        # x = self.up4(x4, x3)
        # x = self.dropout(x)
        x = self.up3(x3, x2)
        x = self.up2(x, x1)
        x = self.up1(x, x0)# 1/2
        # x = self.up0(x, x_original)

        # x = self.upsample(x)
        # x = torch.cat([x, x_original], dim=1)
        # x = self.conv_original_size2(x)# n*2

        x = self.final(x)

        return F.interpolate(x, size=in_size[2:], mode='bilinear', align_corners=False)

# %% END
# model = ResUNET(4)
# list(model.children())
if __name__ == "__main__":
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    input = torch.rand(4,4,256,256).cuda()
    model = ResUNET(in_channels=4, n_classes=9, pretrained_local=True, backbone="resnet50")
    model.cuda()
    model.eval()
    # print(model)
    output = model(input)
    print("ResUNET", output.size())

