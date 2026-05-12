from copy import deepcopy

from einops import rearrange
from omegaconf import OmegaConf

import torch
import torch.nn as nn
import torch.nn.functional as F

from .resnet1d import *
from mamba_ssm.models.mixer_seq_simple import create_block


def map_output_size(output_dim):
    alpha_dim = int(output_dim * (output_dim + 1) / 2)
    return alpha_dim


class ResidualMLP(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim, bias=False, device="cuda"),
            nn.LayerNorm(dim, device="cuda"),
            nn.ReLU(),
            nn.Linear(dim, dim, bias=False, device="cuda"),
            nn.LayerNorm(dim, device="cuda"),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(x)


class CrossModalFusion(nn.Module):
    def __init__(self, input_dims, fusion_dim=128, num_heads=4, dropout=0.1):
        super().__init__()
        self.fusion_dim = fusion_dim
        self.proj_layers = nn.ModuleList(
            [
                nn.Linear(in_dim, fusion_dim, bias=False, device="cuda")
                for in_dim in input_dims
            ]
        )
        self.attn = nn.MultiheadAttention(
            fusion_dim, num_heads, batch_first=True, device="cuda"
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, feature_list):  # list of B x T x D_i
        projected = [proj(feat) for proj, feat in zip(self.proj_layers, feature_list)]
        tokens = torch.stack(projected, dim=2)  # B x T x N x fusion_dim
        B, T, N, D = tokens.shape
        tokens = tokens.view(B * T, N, D)
        out, _ = self.attn(tokens, tokens, tokens)
        out = self.dropout(out)
        out = out.mean(dim=1)
        return out.view(B, T, D)


def token_stack(features: list):
    return torch.stack(features, dim=2)


class UncertaintyModel(nn.Module):
    def __init__(self, cfg, modalities):
        super(UncertaintyModel, self).__init__()

        self.cfg = cfg
        self.use_features = cfg["use_features"]
        self.fuse_with_attention = cfg.get("fuse_with_attention", False)
        # Optional: feed the per-frame VIO covariance (36-dim) alongside the
        # 6-DoF pose into the pcp encoder. Default False keeps prior behaviour.
        self.use_cov = cfg.get("pcp", {}).get("use_cov", False)
        pcp_input_dim = 6 + 36 if self.use_cov else 6

        if not self.use_features:
            ######### imu, input is B x T x 15 x 6 #########
            self.use_double_int = cfg["imu"]["use_double_int"]
            imu_input_dim = 12 if self.use_double_int else 6

            output_cov_dim = map_output_size(cfg["decoder"]["output_dim"])
            output_mean_dim = cfg["decoder"]["output_dim"]

            fc_config = {
                "fc_dim": 1024,
                "in_dim": 1,
                "dropout": cfg["imu"]["dropout"],
                "trans_planes": 256,
            }
            self.imu_encoder = ResNet1D(
                imu_input_dim,
                cfg["imu"]["output_dim"],
                BasicBlock1D,
                [3, 4, 6, 3],
                base_plane=64,
                output_block=FCOutputModule,
                kernel_size=3,
                **fc_config
            )
            self.imu_encoder.cuda()

            ######### pcp, input is B x T x (6 or 6+36) #########
            pcp_layers = []
            for i in range(len(cfg["pcp"]["hidden_dims"])):
                prev_dim = (
                    cfg["pcp"]["hidden_dims"][i - 1] if i > 0 else pcp_input_dim
                )
                current_dim = cfg["pcp"]["hidden_dims"][i]
                pcp_layers.append(
                    nn.Linear(
                        in_features=prev_dim,
                        out_features=current_dim,
                        bias=False,
                        device="cuda",
                    )
                )
                pcp_layers.append(nn.LayerNorm(current_dim, device="cuda"))
                pcp_layers.append(nn.ReLU())
                pcp_layers.append(nn.Dropout(cfg["pcp"]["dropout"]))
            self.pcp_encoders = nn.Sequential(*pcp_layers)

            ######### camera, input is B x T x W x H x 6 #########
            if cfg["image"]["backbone"] == "conv":
                # First-conv input channels: explicit config knob.
                # final cam tensor is (T, C, H, W) with C = (1 if grayscale else 3) * (2 if stereo else 1)
                # so: 1 / 2 / 3 / 6 depending on cam_grayscale + cam1_dir.
                image_in_channels = cfg["image"].get("in_channels", 2)
                image_encoder = []
                for i in range(len(cfg["image"]["conv"]["hidden_dims"])):
                    prev_dim = (
                        cfg["image"]["conv"]["hidden_dims"][i - 1]
                        if i > 0
                        else image_in_channels
                    )
                    current_dim = cfg["image"]["conv"]["hidden_dims"][i]
                    kernel_size = cfg["image"]["conv"]["kernel_sizes"][i]
                    stride = cfg["image"]["conv"]["strides"][i]

                    image_encoder.append(
                        nn.Conv2d(
                            in_channels=prev_dim,
                            out_channels=current_dim,
                            kernel_size=kernel_size,
                            stride=stride,
                            device="cuda",
                        )
                    )
                    image_encoder.append(nn.BatchNorm2d(current_dim, device="cuda")),
                    image_encoder.append(nn.LeakyReLU())
                    image_encoder.append(nn.Dropout(cfg["image"]["conv"]["dropout"]))
                image_encoder.append(nn.Flatten())

            elif cfg["image"]["backbone"] == "resnet":
                from torchvision.models import resnet18, ResNet18_Weights

                resnet = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
                image_encoder = list(resnet.children())[:-2]

            for i in range(len(cfg["image"]["fc"]["hidden_dims"])):
                if i > 0:
                    prev_dim = cfg["image"]["fc"]["hidden_dims"][i - 1]
                else:
                    if cfg["image"]["backbone"] == "conv":
                        prev_dim = self.calculate_conv_output(
                            hidden_dims=cfg["image"]["conv"]["hidden_dims"],
                            kernel_sizes=cfg["image"]["conv"]["kernel_sizes"],
                            strides=cfg["image"]["conv"]["strides"],
                        )
                    elif cfg["image"]["backbone"] == "resnet":
                        prev_dim = 512

                current_dim = cfg["image"]["fc"]["hidden_dims"][i]
                image_encoder.append(
                    nn.Linear(
                        in_features=prev_dim,
                        out_features=current_dim,
                        bias=True,
                        device="cuda",
                    )
                )
                image_encoder.append(
                    nn.BatchNorm1d(device="cuda", num_features=current_dim)
                )
                image_encoder.append(nn.ReLU())
                image_encoder.append(nn.Dropout(cfg["image"]["fc"]["dropout"]))

            self.image_encoder = nn.Sequential(*image_encoder).cuda()
        else:
            output_cov_dim = map_output_size(cfg["decoder"]["output_dim"])
            output_mean_dim = cfg["decoder"]["output_dim"]

            # ─── add two simple MLPs that project features back to the same size ───
            imu_feat_dim = cfg["imu"]["output_dim"]
            img_feat_dim = cfg["image"]["fc"]["hidden_dims"][-1]

            self.imu_projector = nn.Sequential(
                nn.Linear(imu_feat_dim, imu_feat_dim, bias=False, device="cuda"),
                nn.LayerNorm(imu_feat_dim, device="cuda"),
                nn.ReLU(),
                nn.Dropout(cfg["imu"]["dropout"]),
            ).cuda()

            self.image_projector = nn.Sequential(
                nn.Linear(img_feat_dim, img_feat_dim, device="cuda"),
                nn.LayerNorm(img_feat_dim, device="cuda"),
                nn.ReLU(),
                nn.Dropout(cfg["image"]["fc"]["dropout"]),
            ).cuda()

            ######### pcp, input is B x T x (6 or 6+36) #########
            pcp_layers = []
            for i in range(len(cfg["pcp"]["hidden_dims"])):
                prev_dim = (
                    cfg["pcp"]["hidden_dims"][i - 1] if i > 0 else pcp_input_dim
                )
                current_dim = cfg["pcp"]["hidden_dims"][i]
                pcp_layers.append(
                    nn.Linear(
                        in_features=prev_dim,
                        out_features=current_dim,
                        bias=False,
                        device="cuda",
                    )
                )
                pcp_layers.append(nn.LayerNorm(current_dim, device="cuda"))
                pcp_layers.append(nn.ReLU())
                pcp_layers.append(nn.Dropout(cfg["pcp"]["dropout"]))
            self.pcp_encoders = nn.Sequential(*pcp_layers)

        ######### mamba #########
        mamba_kwargs = {
            "d_state": cfg["mamba"]["num_state"],
            "d_conv": cfg["mamba"]["num_conv"],
            "expand": cfg["mamba"]["expand"],
        }

        d_model = 0
        if "cam" in modalities:
            d_model += cfg["image"]["fc"]["hidden_dims"][-1]
        if "imu" in modalities:
            d_model += cfg["imu"]["output_dim"]
        if "pcp" in modalities:
            d_model += cfg["pcp"]["hidden_dims"][-1]

        if d_model == 0:
            raise ValueError("No input data")

        self.layers = nn.ModuleList(
            [
                create_block(
                    layer_idx=i,
                    d_intermediate=0,
                    d_model=cfg["decoder"]["hidden_dims"][0],
                    device="cuda",
                    ssm_cfg=mamba_kwargs,
                )
                for i in range(cfg["mamba"]["num_layer"])
            ]
        )

        if self.fuse_with_attention:

            input_dims = []
            if "cam" in modalities:
                input_dims.append(cfg["image"]["fc"]["hidden_dims"][-1])
            if "imu" in modalities:
                input_dims.append(cfg["imu"]["output_dim"])
            if "pcp" in modalities:
                input_dims.append(cfg["pcp"]["hidden_dims"][-1])

            self.cross_modal_attn = CrossModalFusion(
                input_dims=input_dims,
                fusion_dim=cfg["decoder"]["hidden_dims"][0],
                dropout=cfg["decoder"]["dropout"],
            )
            d_model = (
                self.cross_modal_attn.fusion_dim
            )  # override concat dim for decoder
        else:
            self.cross_modal_attn = nn.Dropout(cfg["decoder"]["dropout"])

        self.dropout = nn.Dropout(cfg["decoder"]["dropout"])

        ######### decoder #########
        if (
            cfg["decoder"]["predict"] != "mean_only_gt"
            or cfg["decoder"]["predict"] != "mean_only_error"
        ):
            decoder_cov_layers = []
            for i in range(len(cfg["decoder"]["hidden_dims"])):
                prev_dim = cfg["decoder"]["hidden_dims"][i - 1] if i > 0 else d_model
                current_dim = cfg["decoder"]["hidden_dims"][i]
                decoder_cov_layers.append(
                    nn.Linear(
                        in_features=prev_dim,
                        out_features=current_dim,
                        bias=True,
                        device="cuda",
                    )
                )
                decoder_cov_layers.append(nn.LayerNorm(current_dim, device="cuda"))
                decoder_cov_layers.append(nn.LeakyReLU())
                decoder_cov_layers.append(nn.Dropout(cfg["decoder"]["dropout"]))
            decoder_cov_layers.append(
                nn.Linear(
                    in_features=current_dim,
                    out_features=output_cov_dim,
                    bias=True,
                    device="cuda",
                )
            )
            self.decoder_cov_layer = nn.Sequential(*decoder_cov_layers)

            if self.cfg["decoder"]["init_zero_weight_mean"]:
                for layer in self.decoder_cov_layer:
                    if isinstance(layer, nn.Linear):
                        layer.weight.data.normal_(0, 1e-3)
                        layer.bias.data.normal_(0, 1e-3)

        if self.cfg["decoder"]["predict"] != "zero_mean":
            decoder_mean_layers = deepcopy(decoder_cov_layers)
            decoder_mean_layers[-1] = nn.Linear(
                in_features=current_dim,
                out_features=output_mean_dim,
                bias=True,
                device="cuda",
            )
            self.decoder_mean_layer = nn.Sequential(*decoder_mean_layers)

            if self.cfg["decoder"]["init_zero_weight_mean"]:
                # Mean head starts near identity so the corrected pose ≈ est at
                # init; cov head uses small random init to break symmetry.
                for layer in self.decoder_mean_layer:
                    if isinstance(layer, nn.Linear):
                        layer.weight.data.fill_(1e-6)
                        layer.bias.data.fill_(1e-6)

        skip_layers = []
        skip_layers.append(
            nn.Linear(
                in_features=6,
                out_features=6,
                bias=True,
                device="cuda",
            )
        )
        skip_layers.append(nn.LayerNorm(6, device="cuda"))
        skip_layers.append(nn.ReLU())
        skip_layers.append(nn.Dropout(cfg["decoder"]["dropout"]))

        self.skip_layer = nn.Sequential(*skip_layers).cuda()

        for layer in self.skip_layer:
            if isinstance(layer, nn.Linear):
                layer.weight.data.fill_(1e-6)
                layer.bias.data.fill_(1e-6)

    def calculate_conv_output(self, hidden_dims, kernel_sizes, strides):
        # h_out, w_out = 360, 640
        h_out, w_out = 480, 752
        for i in range(len(hidden_dims)):
            kernel_size = kernel_sizes[i]
            stride = strides[i]
            h_out = (h_out - (kernel_size - 1) - 1) // stride + 1
            w_out = (w_out - (kernel_size - 1) - 1) // stride + 1

        return h_out * w_out * hidden_dims[-1]

    def forward(self, batch, inference_params=None):
        hidden_states = []
        time_dim = batch["est_poses"].size(1)

        if not self.use_features:
            if "cam" in batch:
                image_data = batch["cam"].float().cuda()
                image_data = rearrange(image_data, "b t d h w-> (b t) d h w")
                image_feat = self.image_encoder(image_data)  # (b t) c h w
                hidden_states.append(
                    rearrange(image_feat, "(b t) d -> b t d", t=time_dim)
                )

            if "imu" in batch:
                imu_data = batch["imu"].float().cuda()
                imu_data = rearrange(imu_data, "b t n d -> (b t) d n")

                imu_feat = self.imu_encoder(imu_data)
                hidden_states.append(
                    rearrange(imu_feat, "(b t) d -> b t d", t=time_dim)
                )

        else:
            if "image_feat" in batch:
                image_feat = batch["image_feat"].float().cuda()
                image_feat = self.image_projector(image_feat)
                hidden_states.append(image_feat)
            if "imu_feat" in batch:
                imu_feat = batch["imu_feat"].float().cuda()
                imu_feat = self.imu_projector(imu_feat)
                hidden_states.append(imu_feat)

        if "pcp" in batch:
            pcp_data = batch["pcp"].float().cuda()  # BxTx6
            if self.use_cov and "cov" in batch:
                B, T = pcp_data.shape[:2]
                cov_data = batch["cov"].float().cuda().reshape(B, T, 36)
                pcp_data = torch.cat([pcp_data, cov_data], dim=-1)  # BxTx42
            pcp_feat = self.pcp_encoders(pcp_data)
            # pcp_feat = pcp_data
            hidden_states.append(pcp_feat)

        if len(hidden_states) == 0:
            raise ValueError("No input data")

        # hidden_states = torch.cat(hidden_states, dim=-1)
        if self.fuse_with_attention:
            # assumes all features are same dim and already projected
            # hidden_states = token_stack(hidden_states)  # B x T x N x D
            hidden_states = self.cross_modal_attn(hidden_states)
        else:
            hidden_states = torch.cat(hidden_states, dim=-1)  # B x T x D
            # hidden_states = self.dropout(hidden_states)

        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(
                hidden_states, residual, inference_params=inference_params
            )

        if (
            self.cfg["decoder"]["predict"] == "mean_only_gt"
            or self.cfg["decoder"]["predict"] == "mean_only_error"
        ):
            alpha_mean = self.decoder_mean_layer(hidden_states)
            # Per-chunk first-pose alignment makes gt[0] = est[0] = I, so the
            # true residual at t=0 is exactly zero. Force the prediction to match.
            alpha_mean[:, 0, :] = 0.0
            if "error" in self.cfg["decoder"]["predict"]:
                alpha = alpha_mean + self.skip_layer(batch["est_log"])
            else:
                alpha = alpha_mean + batch["est_log"]
        else:
            alpha = self.decoder_cov_layer(hidden_states)
            if self.cfg["decoder"]["predict"] != "zero_mean":
                alpha_mean = self.decoder_mean_layer(hidden_states)
                # Per-chunk first-pose alignment makes gt[0] = est[0] = I, so the
                # true residual at t=0 is exactly zero. Force the prediction to match.
                alpha_mean[:, 0, :] = 0.0
                if "gt" in self.cfg["decoder"]["predict"]:
                    alpha_mean = alpha_mean + batch["est_log"]
                else:
                    alpha_mean = alpha_mean + self.skip_layer(batch["est_log"])
                alpha = torch.cat([alpha_mean, alpha], dim=-1)

        return alpha

    def load_checkpoint(self, state_dict, strict: bool = True):
        return super().load_state_dict(state_dict, strict)

    def save_checkpoint(self, logdir, suffix=""):
        torch.save(self.state_dict(), logdir + "/model" + suffix)
        OmegaConf.save(self.cfg, logdir + "/config.yaml")
