# %% LIB
import copy
from collections import OrderedDict
from typing import List

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
# from torchvision import models

from nrseabee.model import backbone_resnet
# RES50_PATH = "/home/yil/Data/models/resnet50-19c8e357.pth"
# trained_weights = {}  # 'ddcm_r50': '/home/weights/ddcm_v1/epoch_130.pth',

# %% FUNC
# def load_model(name, classes, pretrained: bool = False, skipp_layer=None):
    # if name == 'ddcm_r50':
        # net = DDCM_R50(n_classes=classes)
    # elif name == 'ddcm_r50_seabee':
        # net = DDCM_R50_Seabee(n_classes=classes)
    # elif name == 'ddcm_r50_seabee_fusion2':
        # net = DDCM_R50_Seabee_fusion2(n_classes=classes)
    # else:
        # print('not found the net')
        # return -1
    # # # print FLOPs information
    # # batch = torch.FloatTensor(1, 3, 256, 256)
    # # model = add_flops_counting_methods(net)
    # #
    # # model.eval().start_flops_count()
    # # out = model(batch)
    # #
    # # print(model)
    # # # print('Output shape: {}'.format(list(out.shape)))
    # # print('Flops:  {}'.format(flops_to_string(model.compute_average_flops_cost())))
    # # print('Params: ' + get_model_parameters_number(model))
    # #
    # # return
    # if pretrained:
        # print('-----pretrained weights-----')
        # model_dict = net.state_dict()
        # mapped_weights = OrderedDict()
        # trained_dict = torch.load(trained_weights[name])

        # for k_abc in trained_dict.keys():
            # print(k_abc)
            # if k_abc in model_dict.keys():
                # if skipp_layer is None:
                    # mapped_weights[k_abc] = trained_dict[k_abc]
                # else:
                    # if skipp_layer not in k_abc:
                        # mapped_weights[k_abc] = trained_dict[k_abc]

        # print(len(mapped_weights), len(model_dict))

        # try:
            # net.load_state_dict(mapped_weights, strict=False)
        # except:
            # print("missing some keys in state_dict ... !")
            # pass

    # return net


# %% MODULE: DDCM
def dil_block(in_f: int, out_f: int, *args, **kwargs) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_f, out_f, *args, **kwargs),
        nn.PReLU(),
        nn.BatchNorm2d(out_f)
    )


class Ddcm(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, rates: List[int], kernel: int = 3, groups: int = 1, stride: int = 1, bias: bool = True, dilated_stride: bool = False) -> None:
        super().__init__()

        self.dil_features = nn.ModuleList([dil_block(
            in_channels + out_channels*idx,
            out_channels,
            kernel_size=kernel,
            dilation=rate,
            groups=groups,
            padding=rate * (kernel-1)//2,
            stride=rate+1 if dilated_stride else stride, bias=bias) for idx, rate in enumerate(rates)])

        self.conv1x1_out = dil_block(in_channels + out_channels*len(rates), out_channels, kernel_size=1, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        for dil_feature in self.dil_features:
            x = torch.cat([dil_feature(x), x], 1)

        x = self.conv1x1_out(x)

        return x

# %% BUILDER
class DDCM_R50_Seabee(nn.Module):
    def __init__(self, in_channels: int, n_classes: int, pretrained_local: bool=True, backbone: str="resnet50") -> None:
        super().__init__()

        if backbone == "resnet50":
            if in_channels == 3:
                resnet = backbone_resnet.resnet50(inplanes_data=3, pretrained=pretrained_local)#replace_stride..., DO NOT change num_classes if pretrained
            # resnet = backbone_resnet.resnet50(pretrained=pretrained_local)
            else:
                resnet = backbone_resnet.resnet50(inplanes_data=in_channels, pretrained=False)#replace_stride..., DO NOT change num_classes if pretrained

        self.encoder = nn.Sequential(
            Ddcm(in_channels, 6, [1, 2, 3, 5, 7, 9], kernel=3, bias=False),
            nn.MaxPool2d(kernel_size=2),
        )

        self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1# 1/4, 256
        self.layer2 = resnet.layer2#512
        self.layer3 = resnet.layer3#1024

        self.decoder1 = Ddcm(1024, 48, [1, 2, 3, 4], kernel=3, bias=False)  # seabee
        self.decoder2 = Ddcm(48, 24, [1], kernel=3, bias=False)  # seabee

        self.final = nn.Conv2d(24+6, n_classes, kernel_size=3, bias=True, padding=1)

        for child in self.children():
            if isinstance(child, Ddcm):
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
            self.layer1.load_state_dict(resnet_pretrained.layer1.state_dict())
            self.layer2.load_state_dict(resnet_pretrained.layer2.state_dict())
            self.layer3.load_state_dict(resnet_pretrained.layer3.state_dict())


    def forward(self, x):
        in_size = x.size()
        x1 = self.encoder(x)#6

        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.decoder1(x)#48
        x = F.interpolate(x, scale_factor=4, mode='bilinear', align_corners=False)
        x = self.decoder2(x)#24
        x = F.interpolate(x, size=x1.size()[ 2:], mode='bilinear', align_corners=False)

        x = torch.cat([x, x1], 1)
        x = self.final(x)#30

        return F.interpolate(x, size=in_size[2:], mode='bilinear', align_corners=False)


# %% END
# model = ResUNET(4)
# list(model.children())
if __name__ == "__main__":
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    input = torch.rand(4,4,256,256).cuda()
    model = DDCM_R50_Seabee(in_channels=4, n_classes=9, pretrained_local=True, backbone="resnet50")
    model.cuda()
    model.eval()
    # print(model)
    output = model(input)
    print("DDCM:", output.size())

# %% VARIATIONS
# model = Ddcm(3, 6, [1,2,3])
# model2 = ddcm_block(3, 6, [1,2,3])
# print(model)
# print(model2)
# x=torch.rand(2, 3, 244, 244)
# output=model(x)
# output[0,0,:5,:5]
# output2=model2(x)
# output.size()
# output2.size()

# class DDCM_R50(nn.Module):
    # def __init__(self, in_channels: int = 3, out_channels: int, pretrained=True):
        # super().__init__()
        # self.encoder = nn.Sequential(
            # Ddcm(in_channels, 3, rates=[
                 # 1, 2, 3, 5, 7, 9], kernel=3, bias=False),
            # nn.MaxPool2d(kernel_size=2),
        # )

        # resnet = models.resnet50()
        # if pretrained:
            # resnet.load_state_dict(torch.load(RES50_PATH))
        # self.layer0 = nn.Sequential(
            # resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        # self.layer1, self.layer2, self.layer3 = resnet.layer1, resnet.layer2, resnet.layer3

        # self.decoder1 = Ddcm(
            # 1024, 36, rates=[1, 2, 3, 4], kernel=3, bias=False)
        # self.decoder2 = Ddcm(36, 18, [1], kernel=3, bias=False)

        # # out_channels=n_classes
        # self.final = nn.Conv2d(
            # 18+3, out_channels, kernel_size=3, bias=True, padding=1)

        # initialize_weights(self.encoder, self.decoder1,
                           # self.decoder2, self.final)

    # def forward(self, x):
        # in_size = x.size()

        # x1 = self.encoder(x)

        # x = self.layer0(x)
        # x = self.layer1(x)
        # x = self.layer2(x)
        # x = self.layer3(x)
        # x = self.decoder1(x)
        # x = F.interpolate(x, scale_factor=4, mode='bilinear',
                          # align_corners=False)
        # x = self.decoder2(x)
        # x = F.interpolate(x, size=x1.size()[
                          # 2:], mode='bilinear', align_corners=False)

        # x = torch.cat([x, x1], 1)
        # x = self.final(x)

        # return F.interpolate(x, size=in_size[2:], mode='bilinear', align_corners=False)


# class DDCM_R50_Seabee_fusion(nn.Module):
    # def __init__(self, in_channels=3, n_classes=6, pretrained=True):
        # super(DDCM_R50_Seabee_fusion, self).__init__()
        # self.encoder = nn.Sequential(
            # Ddcm(in_channels, 6, [1, 2, 3, 5, 7, 9], kernel=3, bias=False),
            # nn.MaxPool2d(kernel_size=2),
        # )

        # self.encoder2 = nn.Sequential(
            # Ddcm(in_channels, 6, [1, 2, 3, 5, 7, 9], kernel=3, bias=False),
            # nn.MaxPool2d(kernel_size=2),
        # )

        # resnet = models.resnet50()
        # if pretrained:
            # resnet.load_state_dict(torch.load(RES50_PATH))
        # self.layer0 = nn.Sequential(
            # resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        # self.layer1, self.layer2, self.layer3 = resnet.layer1, resnet.layer2, resnet.layer3

        # self.decoder1 = Ddcm(1024, 48, [1, 2, 3, 4], kernel=3, bias=False)
        # self.up4 = nn.Upsample(
            # scale_factor=4, mode='bilinear', align_corners=False)
        # self.decoder2 = Ddcm(48, 24, [1], kernel=3, bias=False)
        # self.up2 = nn.Upsample(
            # scale_factor=2, mode='bilinear', align_corners=False)
        # self.final = nn.Sequential(
            # nn.Conv2d(24+6+6, n_classes, kernel_size=3, bias=True, padding=1))

        # initialize_weights(self.encoder, self.encoder2,
                           # self.decoder1, self.decoder2, self.final)

    # def forward(self, x):
        # x_size = x.size()
        # x1 = self.encoder(x[:, :3, :, :])
        # x2 = self.encoder2(x[:, -3:, :, :])

        # x = self.layer3(self.layer2(self.layer1(self.layer0(x[:, :3, :, :]))))

        # x = self.decoder1(x)
        # x = F.interpolate(x, scale_factor=4, mode='bilinear',
                          # align_corners=False)
        # # x = self.up4(x)
        # x = self.decoder2(x)
        # # x = self.up2(x)
        # x = F.interpolate(x, size=x1.size()[
                          # 2:], mode='bilinear', align_corners=False)

        # x = torch.cat([x, x1, x2], 1)
        # x = self.final(x)

        # return F.interpolate(x, size=x_size[2:], mode='bilinear', align_corners=False)


# class DDCM_R50_Seabee_fusion8a(nn.Module):
    # def __init__(self, in_channels=3, n_classes=6, pretrained=True):
        # super(DDCM_R50_Seabee_fusion8a, self).__init__()
        # self.encoder = nn.Sequential(
            # Ddcm(in_channels, 6, [1, 2, 3, 5, 7, 9], kernel=3, bias=False),
            # nn.MaxPool2d(kernel_size=2),
        # )
        # self.encoder2 = nn.Sequential(
            # Ddcm(1, 3, [1, 2, 3], kernel=3, bias=False),
            # nn.MaxPool2d(kernel_size=2),
            # Ddcm(3, 6, [1, 2, 3], kernel=3, bias=False),
            # # nn.Sigmoid()
            # # nn.MaxPool2d(kernel_size=2),
            # # nn.MaxPool2d(kernel_size=2),
        # )

        # resnet = models.resnet50()
        # if pretrained:
            # resnet.load_state_dict(torch.load(RES50_PATH))
        # self.layer0 = nn.Sequential(
            # resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        # self.layer1, self.layer2, self.layer3 = resnet.layer1, resnet.layer2, resnet.layer3

        # self.decoder1 = Ddcm(1024, 48, [1, 2, 3, 4], kernel=3, bias=False)
        # # self.up4 = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False)
        # self.decoder2 = Ddcm(48, 24, [1], kernel=3, bias=False)
        # # self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

        # self.final = nn.Sequential(
            # nn.Conv2d(24+6+6, n_classes,
                      # kernel_size=3, bias=True, padding=1)
        # )

        # initialize_weights(self.encoder, self.encoder2,
                           # self.decoder1, self.decoder2, self.final)

    # def forward(self, x):
        # x_size = x.size()
        # x1 = self.encoder(x[:, :3, :, :])
        # # x2 = F.interpolate(x[:, -3:, :, :], size=x1.size()[2:],
        # #                    mode='bilinear', align_corners=False)
        # # x2 = self.encoder2(x)
        # x2 = self.encoder2(x[:, -1:, :, :])

        # x = self.layer3(self.layer2(self.layer1(self.layer0(x[:, :3, :, :]))))

        # x = self.decoder1(x)
        # x = F.interpolate(x, scale_factor=4, mode='bilinear',
                          # align_corners=False)
        # # x = self.up4(x)
        # x = self.decoder2(x)
        # # x = x + F.interpolate(x2, size=x.size()[2:], mode='bilinear', align_corners=False)
        # # x = self.up2(x)
        # x = F.interpolate(x, size=x1.size()[
                          # 2:], mode='bilinear', align_corners=False)

        # x = torch.cat([x, x1, x2], 1)
        # x = self.final(x)

        # return F.interpolate(x, size=x_size[2:], mode='bilinear', align_corners=False)

# %% END
