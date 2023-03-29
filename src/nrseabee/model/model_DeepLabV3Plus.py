# %% LIB
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import backbone_resnet

# %% MISC
# def choose_backbone(backbone, output_stride):
    # if backbone == 'resnet':
        # return resnet.ResNet50(output_stride)# TODO ResNet50
    # elif backbone == 'xception':
        # return xception.AlignedXception(output_stride)
    # elif backbone == 'mobilenet':
        # return mobilenet.MobileNetV2(output_stride)
    # else:
        # raise NotImplementedError

# %% LOW-LV
class _ASPPConv3x3(nn.Sequential):
    def __init__(self, high_lv_channels, planes, dilation):
        super().__init__(
            nn.Conv2d(high_lv_channels, planes, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(planes),
            nn.ReLU(inplace=True)
        )

class _ASPPPooling(nn.Sequential):
    #TODO merge into ASPP
    def __init__(self, high_lv_channels, planes):
        super().__init__(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(high_lv_channels, planes, 1, bias=False),
            nn.BatchNorm2d(planes),
            nn.ReLU(inplace=True))

    def forward(self, x):
        size = x.size()[-2:]
        x = super().forward(x)
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)

# %% MID-LV
class ASPP(nn.Module):
    def __init__(self, backbone, output_stride=16, planes=256):
        super().__init__()
        if backbone == 'mobilenet':
            high_lv_channels = 320
        else:#resnet
            high_lv_channels = 1024# 2048 if layer4
        if output_stride == 16:
            atrous_rates = [1, 6, 12, 18]
        elif output_stride == 8:
            atrous_rates = [1, 12, 24, 36]
        else:
            raise NotImplementedError

        modules = []
        modules.append(nn.Sequential(
            nn.Conv2d(high_lv_channels, planes, 1, bias=False),
            nn.BatchNorm2d(planes),
            nn.ReLU(inplace=True)))

        for rate in tuple(atrous_rates):
            modules.append(_ASPPConv3x3(high_lv_channels, planes, rate))
        modules.append(_ASPPPooling(high_lv_channels, planes))

        self.convs = nn.ModuleList(modules)

        self.project = nn.Sequential(
            nn.Conv2d(len(self.convs) * planes, planes, 1, bias=False),
            nn.BatchNorm2d(planes),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5))

    def forward(self, x):
        res = []
        for conv in self.convs:
            res.append(conv(x))
        res = torch.cat(res, dim=1)
        return self.project(res)

class Decoder(nn.Module):
    def __init__(self, backbone, planes=48):
        super().__init__()
        if backbone == 'resnet50':
            low_lv_channels= 256#layer1
        elif backbone == 'xception':
            low_lv_channels = 128
        elif backbone == 'mobilenet':
            low_lv_channels = 24
        else:
            raise NotImplementedError

        self.project = nn.Sequential(
            nn.Conv2d(low_lv_channels, planes, 1, bias=False),
            nn.BatchNorm2d(planes),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, low_level_f):
        low_level_f = self.project(low_level_f)

        x = F.interpolate(x, size=low_level_f.size()[2:], mode='bilinear', align_corners=False)
        x = torch.cat((x, low_level_f), dim=1)
        return x

# %% TOP-LV
class DeepLabV3Plus(nn.Module):
    def __init__(self, in_channels: int=3, n_classes: int=10, output_stride: int=16, planes_aspp: int=256, planes_decoder: int=48, planes_final: int=256, pretrained_local: bool=True, backbone: str="resnet50") -> None:
        super().__init__()

        if backbone == "resnet50":
            if in_channels == 3:
                resnet = backbone_resnet.resnet50(inplanes_data=3, pretrained=pretrained_local)#replace_stride..., DO NOT change num_classes if pretrained
            # resnet = backbone_resnet.resnet50(pretrained=pretrained_local)
            else:
                resnet = backbone_resnet.resnet50(inplanes_data=in_channels, pretrained=False)#replace_stride..., DO NOT change num_classes if pretrained
        else:
            raise NotImplementedError("only resnet50 supported")
        # resnet = models.resnet50()
        # if pretrained:
            # resnet.load_state_dict(torch.load(RES50_PATH))

        self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1# 1/4, 256
        self.layer2 = resnet.layer2#512
        self.layer3 = resnet.layer3#1024
        # self.layer4 = resnet.layer4#1/2^5, 2048

        self.aspp = ASPP(backbone, output_stride, planes=planes_aspp)

        self.decoder = Decoder(backbone, planes=planes_decoder)

        self.final = nn.Sequential(
            nn.Conv2d(planes_aspp+planes_decoder, planes_final, 3, padding=1, bias=False),
            nn.BatchNorm2d(planes_final),
            nn.ReLU(inplace=True),
            nn.Conv2d(planes_final, n_classes, 1)
        )
        # self.final = nn.Sequential(nn.Conv2d(low_lv_channels+48, 256, kernel_size=3, stride=1, padding=1, bias=False),
                                       # BatchNorm(256),
                                       # nn.ReLU(),
                                       # nn.Dropout(0.5),
                                       # nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
                                       # BatchNorm(256),
                                       # nn.ReLU(),
                                       # nn.Dropout(0.1),
                                       # nn.Conv2d(256, num_classes, kernel_size=1, stride=1))

        for child in self.children():#children non-recursive
            if isinstance(child, (ASPP, Decoder)):
                for m in child.modules():
                    if isinstance(m, nn.Conv2d):
                        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                        if m.bias is not None:
                            nn.init.constant_(m.bias, 0)
                    elif isinstance(m, nn.BatchNorm2d):
                        nn.init.constant_(m.weight, 1)
                        nn.init.constant_(m.bias, 0)

        for m in self.final.children():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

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
        x = self.layer0(x)
        low_level_f = self.layer1(x)
        x = self.layer2(low_level_f)
        x = self.layer3(x)
        # x = self.layer4(x)

        x = self.aspp(x)#256
        x = self.decoder(x, low_level_f)#256+48
        x = self.final(x)# 1/4, 256

        return F.interpolate(x, size=in_size[2:], mode='bilinear', align_corners=False)


# %% END
# model = ResUNET(4)
# list(model.children())
if __name__ == "__main__":
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    input = torch.rand(4,4,256,256).cuda()
    model = DeepLabV3Plus(in_channels=4, n_classes=9, pretrained_local=True, backbone="resnet50")
    model.cuda()
    model.eval()
    # print(model)
    output = model(input)
    print("DeepLabV3Plus", output.size())

# # %% TODO DEPTH SEPARABLE CONV
# class AtrousSeparableConvolution(nn.Module):
    # """ Atrous Separable Convolution
    # """
    # def __init__(self, in_channels, planes, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        # super(AtrousSeparableConvolution, self).__init__()
        # self.body = nn.Sequential(
            # # Separable Conv
            # nn.Conv2d( in_channels, in_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias, groups=in_channels ),
            # # PointWise Conv
            # nn.Conv2d( in_channels, planes, kernel_size=1, stride=1, padding=0, bias=bias),
        # )

        # self._init_weight()

    # def forward(self, x):
        # return self.body(x)

# # %% END
# if __name__ == "__main__":
    # model = DeepLab(backbone='mobilenet', output_stride=16)
    # model.eval()
    # input = torch.rand(1, 3, 513, 513)
    # output = model(input)
    # print(output.size())

