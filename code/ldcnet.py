import torch
from torch import nn
from torch.nn import functional as F
from typing import List, Tuple, Dict
from portable import Mamba, FastSAM


GLOBAL_SCALE_CHANNELS = {"s4": 48, "s8": 96, "s16": 128, "s32": 192}
MOBILE_CONFIG = {"expand_ratio": 1, "d_state": 10, "d_conv": 3, "activation": nn.GELU}

FASTSAM_RAW_CHANNELS = {"s4": 64, "s8": 128, "s16": 256, "s32": 512}


class ResShortcut(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        if in_ch != out_ch or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        return self.shortcut(x)


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, 3, stride, padding, groups=in_ch, bias=False)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = MOBILE_CONFIG["activation"]()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class ResDoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, mid_ch: int = None, stride: int = 1):
        super().__init__()
        if mid_ch is None:
            mid_ch = out_ch // 2
        self.main_branch = nn.Sequential(
            DepthwiseSeparableConv(in_ch, mid_ch, stride=stride),
            DepthwiseSeparableConv(mid_ch, out_ch),
        )
        self.res_shortcut = ResShortcut(in_ch, out_ch, stride)
        self.act = MOBILE_CONFIG["activation"]()

    def forward(self, x):
        main_out = self.main_branch(x)
        res_out = self.res_shortcut(x)
        return self.act(main_out + res_out)


class Mamba2d(nn.Module):
    def __init__(self, d_model, d_state=4, d_conv=3, expand=1):
        super().__init__()
        self.mamba = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.res_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        B, C, H, W = x.shape
        x_flat = x.flatten(2).transpose(1, 2)
        x_mamba = self.mamba(x_flat)
        x_out = x_mamba.transpose(1, 2).reshape(B, C, H, W)
        return x + self.res_scale * x_out


def conv1x1(in_planes: int, out_planes: int, stride: int = 1, bias: bool = False) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=bias)


def conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Sequential:
    return DepthwiseSeparableConv(in_planes, out_planes, stride=stride)


class ResUNetMambaEncoderBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, d_state: int = 4):
        super().__init__()
        self.downsample = ResDoubleConv(in_ch, in_ch, stride=2)
        self.res_double_conv = ResDoubleConv(in_ch, out_ch)

    def forward(self, x):
        x_down = self.downsample(x)
        x_conv = self.res_double_conv(x_down)
        return x_down, x_conv


class ResUNetDecoderBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            conv1x1(in_ch, in_ch // 2, bias=False),
            nn.BatchNorm2d(in_ch // 2),
            MOBILE_CONFIG["activation"](),
        )
        self.skip_adapter = ResShortcut(skip_ch, in_ch // 2)
        self.s_adapter = ResShortcut(skip_ch, in_ch // 2)
        self.res_double_conv = ResDoubleConv(in_ch, out_ch)
        self.mapping = nn.Sequential(
            conv1x1(in_ch // 2, in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            MOBILE_CONFIG["activation"](),
        )

    def forward(self, x: torch.Tensor, skip_x: torch.Tensor, s_x: torch.Tensor) -> torch.Tensor:
        x_up = self.upsample(x)
        skip_x = self.skip_adapter(skip_x)
        s_x = self.s_adapter(s_x)
        if x_up.shape[-2:] != skip_x.shape[-2:]:
            skip_x = F.interpolate(
                skip_x, size=x_up.shape[-2:], mode="bilinear", align_corners=False
            )

        x_concat = torch.cat([x_up + s_x, skip_x], dim=1)
        x_res_add = self.mapping(x_up + s_x + skip_x)
        x_fusion = x_concat + x_res_add

        x_out = self.res_double_conv(x_fusion)
        return x_out


class FastSAMEncoder(nn.Module):
    def __init__(
        self,
        model_path: str = "FastSAM-s.pt",
        device: str = "cuda",
        conf: float = 0.4,
        iou: float = 0.9,
        imgsz: int = 1344,
        retina_masks: bool = False,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.retina_masks = retina_masks

        self.model = FastSAM(model_path, device)

        self._freeze_fastsam()

        self.channel_adapter = nn.ModuleDict(
            {
                scale: conv1x1(FASTSAM_RAW_CHANNELS[scale], GLOBAL_SCALE_CHANNELS[scale]).to(
                    self.device
                )
                for scale in GLOBAL_SCALE_CHANNELS.keys()
            }
        )

    def _freeze_fastsam(self):
        for param in self.model.model.parameters():
            param.requires_grad = False
            param.grad = None

    def run_encoder(self, image):
        feats = self.model(
            image,
            device=self.device,
            retina_masks=self.retina_masks,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
        )
        return feats

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = x.to(self.device)
        feats = self.run_encoder(x)
        fastsam_feat_dict = {
            "s4": feats[3].clone(),
            "s8": feats[0].clone(),
            "s16": feats[1].clone(),
            "s32": feats[2].clone(),
        }
        aligned_feats = {}

        for scale, feat in fastsam_feat_dict.items():
            feat = self.channel_adapter[scale](feat)
            aligned_feats[scale] = feat

        return aligned_feats


class ResUNetConvMambaBackbone(nn.Module):
    def __init__(self, in_ch: int = 3):
        super().__init__()
        self.s4_ch = GLOBAL_SCALE_CHANNELS["s4"]
        self.s8_ch = GLOBAL_SCALE_CHANNELS["s8"]
        self.s16_ch = GLOBAL_SCALE_CHANNELS["s16"]
        self.s32_ch = GLOBAL_SCALE_CHANNELS["s32"]

        self.init_conv = ResDoubleConv(in_ch, self.s4_ch)
        self.encoder_s4 = ResUNetMambaEncoderBlock(self.s4_ch, self.s8_ch, d_state=4)
        self.encoder_s8 = ResUNetMambaEncoderBlock(self.s8_ch, self.s16_ch, d_state=6)
        self.encoder_s16 = ResUNetMambaEncoderBlock(self.s16_ch, self.s32_ch, d_state=8)

        self.bottleneck = nn.Sequential(
            ResDoubleConv(self.s32_ch, self.s32_ch),
            Mamba2d(d_model=self.s32_ch, d_state=10, d_conv=3, expand=1),
            ResDoubleConv(self.s32_ch, self.s32_ch),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x_init = self.init_conv(x)
        skip_s4, x_s8 = self.encoder_s4(x_init)
        skip_s8, x_s16 = self.encoder_s8(x_s8)
        skip_s16, x_s32 = self.encoder_s16(x_s16)
        x_bottleneck = self.bottleneck(x_s32)

        return {
            "skip_s4": skip_s4,
            "skip_s8": skip_s8,
            "skip_s16": skip_s16,
            "s32": x_bottleneck,
            "s16": x_s16,
            "s8": x_s8,
            "s4": x_init,
        }


class DualBackboneFeatureSelector(nn.Module):
    def __init__(self, scales_ch: dict = None):
        super().__init__()
        self.scales_ch = scales_ch if scales_ch is not None else GLOBAL_SCALE_CHANNELS
        self.scales = self.scales_ch.keys()
        self.scale_selectors = nn.ModuleDict()
        for scale in self.scales:
            ch = self.scales_ch[scale]
            self.scale_selectors[scale] = nn.Sequential(
                ResDoubleConv(ch * 2, ch), conv1x1(ch, ch), nn.Sigmoid()
            )

    def forward(self, fastsam_feats: dict, convmamba_feats: dict) -> dict:
        fused_feats = {}
        for scale in self.scales:
            f_feat = fastsam_feats[scale]
            c_feat = convmamba_feats[scale]
            if f_feat.shape[-2:] != c_feat.shape[-2:]:
                f_feat = F.interpolate(
                    f_feat, size=c_feat.shape[-2:], mode="bilinear", align_corners=False
                )
            concat_feat = torch.cat([f_feat, c_feat], dim=1)
            select_weight = self.scale_selectors[scale](concat_feat)
            fused_feats[scale] = f_feat * select_weight + c_feat * (1 - select_weight)
        fused_feats["skip_s4"] = convmamba_feats["skip_s4"]
        fused_feats["skip_s8"] = convmamba_feats["skip_s8"]
        fused_feats["skip_s16"] = convmamba_feats["skip_s16"]
        return fused_feats


class ResUNetDecoder(nn.Module):
    def __init__(self, scales_ch: dict = None):
        super().__init__()
        self.scales_ch = scales_ch if scales_ch is not None else GLOBAL_SCALE_CHANNELS
        ch4, ch8, ch16, ch32 = (
            self.scales_ch["s4"],
            self.scales_ch["s8"],
            self.scales_ch["s16"],
            self.scales_ch["s32"],
        )

        self.decoder_s32 = ResUNetDecoderBlock(ch32, ch16, ch16)
        self.decoder_s16 = ResUNetDecoderBlock(ch16, ch8, ch8)
        self.decoder_s8 = ResUNetDecoderBlock(ch8, ch4, ch4)

        self.out_head = nn.Sequential(
            ResDoubleConv(ch4, 16),
            nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
            conv1x1(16, 8),
            conv1x1(8, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, fused_feats: dict, input_size: Tuple[int, int]) -> torch.Tensor:
        s32 = fused_feats["s32"]
        s16 = fused_feats["s16"]
        s8 = fused_feats["s8"]
        s4 = fused_feats["s4"]
        skip_s16 = fused_feats["skip_s16"]
        skip_s8 = fused_feats["skip_s8"]
        skip_s4 = fused_feats["skip_s4"]

        x = self.decoder_s32(s32, skip_s16, s16)
        x = self.decoder_s16(x, skip_s8, s8)
        x = self.decoder_s8(x, skip_s4, s4)
        x = self.out_head(x)
        x = F.interpolate(x, size=input_size, mode="bilinear", align_corners=True)
        return x


class FundusVesselSeg(nn.Module):
    def __init__(
        self,
        fastsam_weight_path: str = "FastSAM-s.pt",
        device: str = "cuda",
        fastsam_conf: float = 0.4,
        fastsam_iou: float = 0.9,
        fastsam_imgsz: int = 1344,
    ):
        super().__init__()
        self.device = torch.device(device)

        self.input_norm = nn.BatchNorm2d(3).to(self.device)

        self.fastsam_encoder = FastSAMEncoder(
            model_path=fastsam_weight_path,
            device=device,
            conf=fastsam_conf,
            iou=fastsam_iou,
            imgsz=fastsam_imgsz,
        )

        self.resunet_convmamba_backbone = ResUNetConvMambaBackbone(in_ch=3).to(self.device)
        self.feature_selector = DualBackboneFeatureSelector().to(self.device)
        self.resunet_decoder = ResUNetDecoder().to(self.device)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Parameter):
                nn.init.normal_(m, mean=0, std=0.01)
            elif isinstance(m, Mamba2d):
                nn.init.constant_(m.res_scale, 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]

        x = x.to(self.device, non_blocking=True)

        self.input_norm = self.input_norm.to(self.device)

        x = self.input_norm(x)

        fastsam_feats = self.fastsam_encoder(x)
        convmamba_feats = self.resunet_convmamba_backbone(x)
        fused_feats = self.feature_selector(fastsam_feats, convmamba_feats)
        seg_out = self.resunet_decoder(fused_feats, input_size)

        return seg_out
