from torchvision.models.detection import FasterRCNN

def load_model_torchvision(backbone: str, n_classes: int):
    if backbone == "mobilenetv2":
        raise ValueError("backbone MobileNetV2 to be implemented")
        # import torch
        # from torchvision.ops import MultiScaleRoIAlign# ops/poolers.py
        # from torchvision.models.detection.rpn import AnchorGenerator
        # from torchvision.models.mobilenetv2 import MobileNetV2
        # # ref: https://github.com/pytorch/vision/blob/9d9cfab21e8fd7e930b1ef2aae02fe87e08e1f71/torchvision/models/mobilenetv2.py

        # model_backbone = MobileNetV2()
        # model_backbone.load_state_dict(torch.load("/home/yil/Data/models/mobilenet_v2-7ebf99e0.pth"))
        # model_backbone = model_backbone.features
        # model_backbone.out_channels = 1280

        # anchor_generator = AnchorGenerator(sizes=((32,64,128),), aspect_ratios=((0.5,1.0,2.0),))
        # # anchor_generator = AnchorGenerator(sizes=((32,64,128,256,512),), aspect_ratios=((0.5,1.0,2.0),))
        # roi_pooler = MultiScaleRoIAlign(featmap_names=['0'], output_size=7, sampling_ratio=2)

        # model = FasterRCNN(model_backbone, num_classes=n_classes, rpn_anchor_generator=anchor_generator, box_roi_pool=roi_pooler)

    # %% ResNet50
    elif backbone == "resnet50":
        # ref: torchvision/models/detection/backbone_utils.py
        # ref: torchvision/models/detection/faster_rcnn.py
        from model import backbone_resnet
        from torchvision.models.detection import backbone_utils
        from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork, LastLevelMaxPool
        from torchvision.ops import misc as misc_nn_ops

        model_resnet = backbone_resnet.resnet50(inplanes_data=3, pretrained=True, norm_layer=misc_nn_ops.FrozenBatchNorm2d)

        n_trainable_layers = 3
        layers_to_train = ['layer4', 'layer3', 'layer2', 'layer1', 'conv1'][:n_trainable_layers]
        for name, parameter in model_resnet.named_parameters():
            if all([not name.startswith(layer) for layer in layers_to_train]):
                parameter.requires_grad_(False)

        returned_layers = [1, 2, 3, 4]
        return_layers = {f'layer{k}': str(v) for v, k in enumerate(returned_layers)}

        in_channels_stage2 = model_resnet.inplanes // 8
        in_channels_list = [in_channels_stage2 * 2 ** (i - 1) for i in returned_layers]
        backbone = backbone_utils.BackboneWithFPN(model_resnet, return_layers, in_channels_list, out_channels=256, extra_blocks = LastLevelMaxPool())

        model = FasterRCNN(backbone, num_classes=n_classes)
    else:
        raise ValueError(f"The torchvision version of FasterRCNN with {backbone} backbone is not supported! Choose 'mobilenetv2' or 'resnet50'.")
    return model
