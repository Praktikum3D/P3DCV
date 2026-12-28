import copy
import math

import torch
import torch.nn as nn
from easydict import EasyDict as edict
from einops.layers.torch import Rearrange
from einops import rearrange, repeat

from .utils_transformer import (
    QK_Norm_TransformerBlock,
    _init_weights,
    _init_weights_layerwise
)
from utils import camera_utils, image_mask
from .utils_pe import get_2d_sincos_pos_embed
from .utils_rot import rot6d2mat, quat2mat
from .utils_gaussian import get_point_range_func, Renderer
from .utils_vis import build_stepback_c2ws
from . import camera_head  # [P3DCV-KB]


def build_transformer_blocks(
    num_layers: int,
    d: int,
    d_head: int,
    use_qk_norm: bool,
    special_init: bool = False,
    depth_init: bool = False
) -> nn.ModuleList:
    """
    Initializes a list of QK_Norm_TransformerBlock layers with optional special initialization.

    Args:
        num_layers (int): Number of layers.
        d (int): Embedding dimension.
        d_head (int): Head dimension.
        use_qk_norm (bool): Whether to use qk normalization.
        special_init (bool): If True, use special weight initialization.
        depth_init (bool): If True, use layer-depth-aware std deviation.

    Returns:
        nn.ModuleList: Initialized transformer layers.
    """
    layers = [
        QK_Norm_TransformerBlock(d, d_head, use_qk_norm=use_qk_norm)
        for _ in range(num_layers)
    ]

    if special_init:
        for idx, layer in enumerate(layers):
            if depth_init:
                std = 0.02 / (2 * (idx + 1)) ** 0.5
            else:
                std = 0.02 / (2 * num_layers) ** 0.5
            layer.apply(lambda module: _init_weights_layerwise(module, std))

    return nn.ModuleList(layers)


class GaussiansUpsampler(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        # scale and opacity initialization
        self.scaling_bias = self.config.model.get("scaling_bias", -2.3)
        self.scaling_max = self.config.model.get("scaling_max", -1.2)
        self.opacity_bias = self.config.model.get("opacity_bias", -2.0)

        """
        xyz : torch.tensor of shape (n_gaussians, 3)
        features : torch.tensor of shape (n_gaussians, (sh_degree + 1) ** 2, 3)
        scaling : torch.tensor of shape (n_gaussians, 3)
        rotation : torch.tensor of shape (n_gaussians, 4)
        opacity : torch.tensor of shape (n_gaussians, 1)
        """

    def to_gs(self, gaussians):
        """
        gaussians: [b, n_gaussians, d]
        """
        xyz, features, scaling, rotation, opacity = gaussians.split(
            [3, (self.config.model.gaussians.sh_degree + 1) ** 2 * 3, 3, 4, 1], dim=2
        )

        if not self.config.model.hard_pixelalign:
            xyz = xyz.clamp(-500.0, 500.0)

        features = features.reshape(
            features.size(0),
            features.size(1),
            (self.config.model.gaussians.sh_degree + 1) ** 2,
            3,
        )

        scaling = (scaling + self.scaling_bias).clamp(max=self.scaling_max).clamp(min=-10.0)
        opacity = (opacity + self.opacity_bias).clamp(min=-10.0)

        return xyz, features, scaling, rotation, opacity

    def forward(self, gaussians, images):
        """
        triplane: [b, n_gaussians, d]
        images: [b, l, d]
        output: [b, n_gaussians, dd]
        """
        u = self.config.model.gaussians.upsampler.upsample_factor
        if u > 1:
            raise NotImplementedError("GaussiansUpsampler only supports u=1")

        gaussians = self.linear(self.layernorm(gaussians))

        return gaussians


class PoseLoopMix(nn.Module):
    """[P3DCV-LOOPMAP] Input of the next pose-encoder pass: A = W_X X + W_Z Z + b, written as
    A = X + D_X X + D_Z Z + b with D_X = W_X - I. D_X, D_Z, b start at 0, so every number of passes
    gives exactly the one-pass result at the start (also under bf16), and weight decay on D_X pulls
    W_X towards I. Z is None on the first pass."""

    def __init__(self, d):
        super().__init__()
        self.d_x = nn.Linear(d, d, bias=True)
        self.d_z = nn.Linear(d, d, bias=False)
        for w in (self.d_x.weight, self.d_x.bias, self.d_z.weight):
            nn.init.zeros_(w)

    def forward(self, x, z=None):
        a = x + self.d_x(x)
        return a if z is None else a + self.d_z(z)


class ERayZer(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config
        self.d = self.config.model.transformer.d
        self.d_head = self.config.model.transformer.d_head
        self.hh = self.ww = self.config.model.image_tokenizer.image_size // self.config.model.image_tokenizer.patch_size
        self.ph = self.pw = self.config.model.image_tokenizer.patch_size
        self.inference = True
        # Images with an empty black border (e.g. the corners of a circular
        # fisheye image): mask it in attention, Gaussians and loss. Off by default.
        mask_cfg = self.config.model.get("black_border_mask", None) or {}
        self.black_border_mask = bool(mask_cfg.get("enabled", False))
        self.black_border_threshold = float(mask_cfg.get("threshold", 0.01))
        self.black_border_margin = int(mask_cfg.get("margin", 1))
        self.freeze_focal_steps = self.config.training.get(
            "freeze_focal_steps",
            self.config.training.get("no_pass_steps", 0),
        )
        # [P3DCV-KB] camera model of the predicted cameras (pinhole | kb)
        self.camera_model = str(camera_head.camera_config(self.config.model).model)
        # [P3DCV-KB] gradient routes of the KB camera (testing aid, see tests/kb_head)
        self.kb_grad_routes = {"tokens", "placement", "render"}
        if (
            self.camera_model == "kb"
            and int(self.freeze_focal_steps or 0) > 0
            and self.config.training.get("camera_schedule", None)
        ):
            print(
                "WARNING: [P3DCV-KB] training.freeze_focal_steps is ignored with "
                "model.camera.model=kb; training.camera_schedule controls the camera."
            )
 
        # image tokenizer
        self.image_tokenizer = nn.Sequential(
            Rearrange(
                "b v c (hh ph) (ww pw) -> (b v) (hh ww) (ph pw c)",
                ph=self.ph,
                pw=self.pw,
            ),
            nn.Linear(
                self.config.model.image_tokenizer.in_channels
                * (self.ph * self.pw),
                self.d,
                bias=False,
            ),
        )
        self.image_tokenizer.apply(_init_weights)

        # image positional embedding embedder
        self.use_pe_embedding_layer = self.config.model.get('input_with_pe', True)
        if self.use_pe_embedding_layer:
            self.pe_embedder = (
                nn.Sequential(
                    nn.Linear(
                        self.d,
                        self.d,
                    ),
                    nn.SiLU(),
                    nn.Linear(
                        self.d,
                        self.d,
                    ),
                )
                if self.use_pe_embedding_layer
                else nn.Identity()
            )
            self.pe_embedder.apply(_init_weights)

            self.pe_embedder_plucker = (
                nn.Sequential(
                    nn.Linear(
                        self.d,
                        self.d,
                    ),
                    nn.SiLU(),
                    nn.Linear(
                        self.d,
                        self.d,
                    ),
                )
                if self.use_pe_embedding_layer
                else nn.Identity()
            )
            self.pe_embedder_plucker.apply(_init_weights)

        # Reference: VGGT (https://github.com/facebookresearch/vggt/blob/main/vggt/models/aggregator.py)
        # Note: We have two camera tokens, one for the first frame and one for the rest
        # The same applies for register tokens
        self.num_register_tokens = 4
        self.camera_token = nn.Parameter(torch.randn(1, 1, self.d))
        self.register_token = nn.Parameter(torch.randn(1, self.num_register_tokens, self.d))

        # Initialize parameters with small values
        nn.init.normal_(self.camera_token, std=1e-6)
        nn.init.normal_(self.register_token, std=1e-6)

        # qk norm settings
        use_qk_norm = self.config.model.transformer.get("use_qk_norm", False)

        # transformer encoder and init
        self.transformer_encoder = build_transformer_blocks(
            num_layers=config.model.transformer.encoder_n_layer,
            d=self.d,
            d_head=self.d_head,
            use_qk_norm=use_qk_norm,
            special_init=config.model.transformer.get("special_init", False),
            depth_init=config.model.transformer.get("depth_init", False),
        )

        # transformer encoder2 and init
        self.transformer_encoder_geom = build_transformer_blocks(
            num_layers=config.model.transformer.encoder_geom_n_layer,
            d=self.d,
            d_head=self.d_head,
            use_qk_norm=use_qk_norm,
            special_init=config.model.transformer.get("special_init", False),
            depth_init=config.model.transformer.get("depth_init", False),
        )

        # pose predictor
        self.pose_predictor = PoseEstimator(self.config)

        # [P3DCV-LOOPMAP] trainable loop over the pose encoder (model.pose_loop, off by default):
        # training draws K from 1..train_max per forward, passes 1..K-1 without gradient;
        # evaluation uses eval_passes.
        pose_loop = self.config.model.get("pose_loop", None) or {}
        self.pose_loop_enabled = bool(pose_loop.get("enabled", False))
        if self.pose_loop_enabled:
            self.pose_loop_train_max = int(pose_loop.get("train_max", 4))
            self.pose_loop_eval_passes = int(pose_loop.get("eval_passes", 1))
            self.pose_loop_mix = PoseLoopMix(self.d)
        
        # input pose tokenizer
        self.input_pose_tokenizer = nn.Sequential(
            Rearrange(
                "b v (hh ph) (ww pw) c -> (b v) (hh ww) (ph pw c)",
                ph=self.ph,
                pw=self.pw,
            ),
            nn.Linear(
                6
                * (self.ph * self.pw),
                self.d,
                bias=False,
            ),
        )
        self.input_pose_tokenizer.apply(_init_weights)

        # fuse mlp
        self.mlp_fuse = nn.Sequential(
            nn.LayerNorm(self.d*2, bias=False),
            nn.Linear(
                self.d*2,
                self.d,
                bias=True,
            ),
            nn.SiLU(),
            nn.Linear(
                self.d,
                self.d,
                bias=True,
            ),
        )
        self.mlp_fuse.apply(_init_weights)

        # 3D gaussian decoder
        self.gs_per_pixel_sqrt = self.config.model.gs_per_pixel_sqrt
        self.image_token_decoder = nn.Sequential(
            nn.LayerNorm(self.d, bias=False),
            nn.Linear(
                self.d,
                (self.ph * self.pw) * (
                    3 + (self.config.model.gaussians.sh_degree + 1) ** 2 * 3 + 3 + 4 + 1
                ),
                bias=False,
            ),
        )
        self.image_token_decoder.apply(_init_weights)

        self.upsampler = GaussiansUpsampler(self.config)
        self.range_func = get_point_range_func(self.config.model.gaussians)
        self.renderer = Renderer(self.config)

        # config backup
        self.config_bk = copy.deepcopy(self.config)
        self.render_interpolate = config.training.get("render_interpolate", False)

        if config.model.transformer.get('fix_decoder', False):
            self.freeze_weights()

        # training settings
        if config.inference or config.get("evaluation", False):
            self.inference_view_selector_type = config.get("inference_view_selector_type", "even_I_B")
            if config.training.get('random_inputs', False):
                self.random_index = True
            else:
                self.random_index = False
        else:
            self.inference_view_selector_type = None
            self.random_index = config.training.get('random_split', False)
        
    def _split_indices(self, batch_size, num_views, device):
        num_input = int(self.config.training.num_input_views)
        num_target = int(self.config.training.num_target_views)
        if num_input + num_target != int(self.config.training.num_views):
            raise ValueError("num_input_views + num_target_views must equal num_views")

        if self.random_index:
            input_idx = torch.zeros((batch_size, num_input), dtype=torch.long)
            target_idx = torch.zeros((batch_size, num_target), dtype=torch.long)
            all_indices = torch.arange(num_views, dtype=torch.long)
            for item_idx in range(batch_size):
                input_idx[item_idx, 0] = 0
                input_idx[item_idx, -1] = num_views - 1
                remaining = torch.arange(1, num_views - 1, dtype=torch.long)
                middle = remaining[torch.randperm(len(remaining))[: num_input - 2]]
                input_idx[item_idx, 1:-1], _ = middle.sort()
                keep_target = torch.ones(num_views, dtype=torch.bool)
                keep_target[input_idx[item_idx]] = False
                target_idx[item_idx] = all_indices[keep_target]
            return input_idx.to(device), target_idx.to(device)

        group_count = math.gcd(num_input, num_target)
        group_size = num_views // group_count
        in_per_group = num_input // group_count
        target_per_group = num_target // group_count
        input_list = []
        target_list = []
        for group_idx in range(group_count):
            start = group_idx * group_size
            block = list(range(start, start + group_size))
            input_list.extend(block[:in_per_group])
            target_list.extend(block[in_per_group : in_per_group + target_per_group])
        force_last_for_eval = (
            self.inference_view_selector_type == "even_I_B"
            and (self.config.inference or self.config.get("evaluation", False))
        )
        if self.config.training.get("force_first_last_in_input", False) or force_last_for_eval:
            last_view = num_views - 1
            if last_view not in input_list:
                moved = input_list.pop(-1)
                target_list.append(moved)
                if last_view in target_list:
                    target_list.remove(last_view)
                input_list.append(last_view)
        input_idx = torch.tensor(sorted(input_list), dtype=torch.long, device=device)
        target_idx = torch.tensor(sorted(target_list), dtype=torch.long, device=device)
        return (
            input_idx.unsqueeze(0).repeat(batch_size, 1),
            target_idx.unsqueeze(0).repeat(batch_size, 1),
        )

    def forward(self, data, iter=0, create_visual=False, render_video=False):
        image_all = data['image'] * 2.0 - 1.0                                     # [b, v_all, c, h, w], range (0,1) to (-1,1)
        b, v, c, h, w = image_all.shape
        device = image_all.device
        batch_idx = torch.arange(b, device=device).unsqueeze(1)
        image_data_all = data["image"]

        # Padding input to 10 views if less than 10 views (repeat the last view)
        if v < 10:
            pad_input = True
            v_all = 10
            pad_views = 10 - v
            last_view = image_all[:, -1:, ...].repeat(1, pad_views, 1, 1, 1)
            image_all = torch.cat([image_all, last_view], dim=1)                   # [b, v_all, c, h, w]
            last_image = image_data_all[:, -1:, ...].repeat(1, pad_views, 1, 1, 1)
            image_data_all = torch.cat([image_data_all, last_image], dim=1)
        else:
            pad_input = False
            v_all = v

        # [b, v_all, 1, h, w] bool (True = valid pixel) or None if every pixel is valid
        pixel_valid_all = self._pixel_valid_mask(data, image_data_all, v_all)
        pose_token_valid = None
        if pixel_valid_all is not None:
            patch_valid = image_mask.patch_valid_mask(pixel_valid_all, self.ph)          # [b, v_all, n]
            special = patch_valid.new_ones(b, v_all, 1 + self.num_register_tokens)
            pose_token_valid = torch.cat([special, patch_valid], dim=-1)                # [b, v_all, 1+4+n]

        '''se3 pose prediction for all views'''
        # tokenize images, add spatial-temporal p.e.
        img_tokens = self.image_tokenizer(image_all)                              # [b*v_all, n, d]
        _, n, d = img_tokens.shape

        # add spatial positional embedding
        if self.use_pe_embedding_layer:
            img_tokens = self.add_spatial_pe(
                img_tokens,
                b, v_all,
                self.hh,
                self.ww,
                embedder=self.pe_embedder,
            )

        # concanate all tokens together
        cam_tokens = repeat(self.camera_token, '1 n d -> bv n d', bv=b*v_all)
        register_tokens = repeat(self.register_token, '1 n d -> bv n d', bv=b*v_all)
        all_tokens = torch.cat([cam_tokens, register_tokens, img_tokens], dim=1)
        _, n2, _ = all_tokens.shape
        all_tokens = rearrange(all_tokens, '(b v) n d -> b (v n) d', b=b)         # [b, v_all*n, d]

        # pose estimation for all views
        if self.pose_loop_enabled:
            all_tokens = self.run_pose_loop(all_tokens, b, v_all, pose_token_valid)
        else:
            all_tokens = self.run_vggt_encoder(all_tokens, b, v_all, token_valid=pose_token_valid)
        # [P3DCV-LOOPMAP] training-free replay: feed the pose encoder's output back in as its input
        # (model.pose_loop_passes, default 1 = original E-RayZer). 16 layers, so input and output layouts match.
        for _ in range(int(self.config.model.get("pose_loop_passes", 1)) - 1):
            all_tokens = self.run_vggt_encoder(all_tokens, b, v_all, token_valid=pose_token_valid)
        all_tokens = rearrange(all_tokens, 'b (v n) d -> (b v) n d', v=v_all)
        cam_tokens, _, _ = all_tokens.split([1, self.num_register_tokens, n], dim=1) 

        # get se3 poses and intrinsics
        cam_tokens = cam_tokens[:, 0]                                             # [b*v_all, d]
        kb = self.camera_model == "kb"  # [P3DCV-KB]
        kb_cam = None
        if kb:
            # [P3DCV-KB] one KB camera per sequence, pooled over the real (not padded) views
            cam_info, kb_cam = self.pose_predictor(
                cam_tokens, v_all, num_real_views=min(int(data.get("num_real_views", v)), v),
                iter=iter, aspect_wh=w / h,
            )
        else:
            cam_info = self.pose_predictor(cam_tokens, v_all)                 # [b*v_all, num_pose_element+3+4], rot, 3d trans, 4d fxfycxcy
        pred_c2w, pred_fxfycxcy = get_cam_se3(cam_info) # [b*v_all, 4, 4], [b*v_all, 4]
        pred_c2w = rearrange(pred_c2w, '(b v) n d -> b v n d', b=b)
        pred_fxfycxcy = rearrange(pred_fxfycxcy, '(b v) d -> b v d', b=b)
        if iter < self.freeze_focal_steps and not kb:  # [P3DCV-KB] kb: camera_schedule instead
            pred_fxfycxcy = pred_fxfycxcy.detach()
        normalized = True
        num_real_views = int(data.get("num_real_views", v))
        img_tokens_all = rearrange(img_tokens, '(b v) n d -> b v n d', b=b)
        if self.config.inference:
            if v < int(self.config.training.num_input_views):
                v_input = int(self.config.training.num_input_views)
            else:
                v_input = v
            input_idx = torch.arange(v_input, dtype=torch.long, device=device).unsqueeze(0).repeat(b, 1)
            target_idx = torch.arange(v, dtype=torch.long, device=device).unsqueeze(0).repeat(b, 1)
        else:
            input_idx, target_idx = self._split_indices(b, v_all, device)

        # get plucker ray and embeddings
        c2w_input = pred_c2w[batch_idx, input_idx]                              # [b, v_input, 4, 4]
        fxfycxcy_input = pred_fxfycxcy[batch_idx, input_idx]                    # [b, v_input, 4]
        img_tokens_input = img_tokens_all[batch_idx, input_idx]                 # [b, v_input, n, d]
        c2w_target = pred_c2w[batch_idx, target_idx]                            # [b, v_target, 4, 4]
        fxfycxcy_target = pred_fxfycxcy[batch_idx, target_idx].clone()          # [b, v_target, 4]
        target_image = image_data_all[batch_idx, target_idx]
        v_input = input_idx.shape[1]
        input_pixel_valid = target_pixel_valid = geom_token_valid = None
        if pixel_valid_all is not None:
            input_pixel_valid = pixel_valid_all[batch_idx, input_idx]             # [b, v_input, 1, h, w]
            target_pixel_valid = pixel_valid_all[batch_idx, target_idx]           # [b, v_target, 1, h, w]
            geom_token_valid = image_mask.patch_valid_mask(input_pixel_valid, self.ph)  # [b, v_input, n]

        # [P3DCV-KB] KB coefficients of the input / target views, the ray-valid masks
        rc_all = rc_input = rc_target = None
        ray_valid_input = None
        if kb:
            rc_all = kb_cam.radial_coeffs_views                                     # [b, v_all, 4]
            rc_input = rc_all[batch_idx, input_idx]                                 # [b, v_input, 4]
            rc_target = rc_all[batch_idx, target_idx]                               # [b, v_target, 4]
            with torch.no_grad(), camera_head.float32_no_autocast(device.type):
                # pixels the predicted target camera cannot represent get no loss
                _, ray_valid_target = cam_info_to_plucker(
                    c2w_target.float(), fxfycxcy_target.float(), self.config.model.target_image,
                    normalized=normalized, return_moment=False, radial_coeffs=rc_target, return_valid_mask=True,
                )
            ray_valid_target = rearrange(ray_valid_target, '(b v) c h w -> b v c h w', b=b)
            if target_pixel_valid is not None:
                ray_valid_target = ray_valid_target & target_pixel_valid
            target_pixel_valid = None if bool(ray_valid_target.all()) else ray_valid_target

        if kb:
            # [P3DCV-KB] KB rays for the Plücker tokens, float32; invalid rays -> 0
            plucker_rays_input, ray_valid_input = self._kb_plucker(
                c2w_input, fxfycxcy_input, rc_input, normalized, True, "tokens"
            )
            plucker_rays_input = plucker_rays_input * ray_valid_input
        else:
            plucker_rays_input = cam_info_to_plucker(c2w_input, fxfycxcy_input, self.config.model.target_image, normalized=normalized, return_moment=True)
        plucker_rays_input = rearrange(plucker_rays_input, '(b v) c h w -> b v h w c', b=b, v=v_input)
        plucker_emb_input = self.input_pose_tokenizer(plucker_rays_input)                                     # [b*v_input, n, d]
        if self.use_pe_embedding_layer:
            plucker_emb_input = self.add_spatial_pe(
                plucker_emb_input,
                b, v_input,
                self.hh, self.ww,
                embedder=self.pe_embedder_plucker,
            )
        plucker_emb_input = rearrange(plucker_emb_input, '(b v) n d -> b (v n) d', v=v_input)                 # [b, v_input*n, d]

        '''predict scene representation using (posed) input views'''
        # get posed image representation
        img_tokens_input = rearrange(img_tokens_input, 'b v n d -> b (v n) d')
        img_tokens_input = torch.cat([img_tokens_input, plucker_emb_input], dim=-1)                           # [b, v_input*n, 2d]
        all_tokens = self.mlp_fuse(img_tokens_input)                                                          # [b, v_input*n, d]

        # encoder layers, predict depths and feature vectors
        all_tokens = self.run_vggt_encoder_geom(all_tokens, b, v_input, token_valid=geom_token_valid)                     # [b, v_input*n, d]
        img_aligned_gaussians = self.image_token_decoder(all_tokens)
        img_aligned_gaussians = rearrange(
            img_aligned_gaussians,
            'b (v n) d -> b v n d',
            v=v_input,
        )
        img_aligned_gaussians = rearrange(
            img_aligned_gaussians, 
            'b v n (ph pw c) -> b (v n ph pw) c', 
            ph=self.ph,
            pw=self.pw,
        )
        xyz, features, scaling, rotation, opacity = self.upsampler.to_gs(img_aligned_gaussians)
        if kb:
            # [P3DCV-KB] no Gaussians from pixels the predicted camera cannot represent
            ray_valid_in = rearrange(ray_valid_input, '(b v) c h w -> b v c h w', b=b)
            if input_pixel_valid is not None:
                ray_valid_in = ray_valid_in & input_pixel_valid
            input_pixel_valid = None if bool(ray_valid_in.all()) else ray_valid_in
        if input_pixel_valid is not None:
            # no Gaussians from the empty border: invisible and without gradient
            gs_valid = image_mask.gaussian_valid_mask(input_pixel_valid, self.ph)       # [b, v_input*h*w, 1]
            opacity = torch.where(gs_valid, opacity, opacity.new_tensor(image_mask.INVALID_OPACITY_LOGIT))
        img_aligned_xyz = rearrange(
            xyz,
            "b (v hh ww ph pw) c -> b v c (hh ph) (ww pw)",
            v=v_input,
            hh=self.hh,
            ww=self.ww,
            ph=self.ph,
            pw=self.pw,
        )

        if self.config.model.hard_pixelalign:
            img_aligned_xyz = img_aligned_xyz.mean(dim=2, keepdim=True)
            img_aligned_xyz = self.range_func(img_aligned_xyz)
            if kb:  # [P3DCV-KB] KB rays for the placement x = o + t d
                plucker_rays_input, _ = self._kb_plucker(
                    c2w_input, fxfycxcy_input, rc_input, normalized, False, "placement"
                )
            else:
                plucker_rays_input = cam_info_to_plucker(c2w_input, fxfycxcy_input, self.config.model.target_image, normalized=normalized, return_moment=False)
            plucker_rays_input = rearrange(plucker_rays_input, '(b v) c h w -> b v c h w', b=b)
            ray_o, ray_d = plucker_rays_input.split([3, 3], dim=2)
            img_aligned_xyz = ray_o + img_aligned_xyz * ray_d
            input_xyz = img_aligned_xyz  # [P3DCV-PLUCKER] [b, v_input, 3, h, w], with gradient
            xyz = rearrange(
                img_aligned_xyz,
                "b v c (hh ph) (ww pw) -> b (v hh ww ph pw) c",
                ph=self.ph,
                pw=self.pw,
            )
        else:
            xyz = img_aligned_xyz 
            input_xyz = None  # [P3DCV-PLUCKER]

        gaussian_attrs = edict(
            xyz=xyz,
            features=features,
            scaling=scaling,
            rotation=rotation,
            opacity=opacity,
        )

        loss_metrics = None
        render = None
        height, width = h, w
        if normalized:
            fxfycxcy_target[..., 0] *= width
            fxfycxcy_target[..., 1] *= height
            fxfycxcy_target[..., 2] *= width
            fxfycxcy_target[..., 3] *= height
        if kb:
            # [P3DCV-KB] render the target views with the predicted KB camera
            fxfycxcy_render, rc_render = fxfycxcy_target, rc_target
            if "render" not in self.kb_grad_routes:
                fxfycxcy_render, rc_render = fxfycxcy_render.detach(), rc_render.detach()
            render = self.renderer(
                xyz,
                features,
                scaling,
                rotation,
                opacity,
                height,
                width,
                C2W=c2w_target,
                fxfycxcy=fxfycxcy_render,
                camera_model="kb",
                radial_coeffs=rc_render,
            )
        else:
            render = self.renderer(
                xyz,
                features,
                scaling,
                rotation,
                opacity,
                height,
                width,
                C2W=c2w_target,
                fxfycxcy=fxfycxcy_target,
            )
        render_results = edict(
            rendered_images=render.render
        )

        vis_only_results = None
        if create_visual or render_video or self.config.inference or self.config.get("evaluation", False):
            with torch.no_grad():
                vis_only_results = self.render_images_video(gaussian_attrs, c2w_target, fxfycxcy_target, normalized=False, step_back=self.config.get('evaluation_step_back_distance', 0),
                                                            radial_coeffs_all=rc_target)  # [P3DCV-KB]
                # vis_only_results_input = self.render_images_video(gaussian_attrs, c2w_input, fxfycxcy_input, normalized=False)

        gaussians = []
        pixelalign_xyz = []
        gaussians_usage = []
        gaussians_scale = []
        gaussians_opacity = []
        for b in range(xyz.size(0)):
            self.renderer.gaussians_model.empty()
            gaussians_model = copy.deepcopy(self.renderer.gaussians_model)
            gaussians.append(
                gaussians_model.set_data(
                    xyz[b].detach().float(),
                    features[b].detach().float(),
                    scaling[b].detach().float(),
                    rotation[b].detach().float(),
                    opacity[b].detach().float(),
                )
            )

            threshold = 0.05
            usage_mask = gaussians[-1].get_opacity > threshold
            usage = usage_mask.sum() / usage_mask.numel()
            if torch.is_tensor(usage):
                usage = usage.item()
            gaussians_usage.append(usage)

            mean_scale = gaussians[-1].get_scaling.mean()
            if torch.is_tensor(mean_scale):
                mean_scale = mean_scale.item()
            gaussians_scale.append(mean_scale)

            mean_opacity = gaussians[-1].get_opacity.mean()
            if torch.is_tensor(mean_opacity):
                mean_opacity = mean_opacity.item()
            gaussians_opacity.append(mean_opacity)

            img_aligned_xyz = gaussians[-1].get_xyz
            img_aligned_xyz = rearrange(
                img_aligned_xyz,
                "(v hh ww ph pw) c -> v c (hh ph) (ww pw)",
                v=v_input,
                hh=self.hh,
                ww=self.ww,
                ph=self.ph,
                pw=self.pw,
            )
            pixelalign_xyz.append(img_aligned_xyz)
        pixelalign_xyz = torch.stack(pixelalign_xyz, dim=0)

        # return results
        result = edict(
            ray_o=ray_o,
            gaussians=gaussians,
            pixelalign_xyz=pixelalign_xyz,
            image=image_data_all,
            target_image=target_image,
            render=render_results.rendered_images,
            c2w=pred_c2w,
            fxfycxcy=rearrange(pred_fxfycxcy, 'b v d -> (b v) d'),
            c2w_input=c2w_input,
            fxfycxcy_input=fxfycxcy_input,
            c2w_target=c2w_target,
            fxfycxcy_target=fxfycxcy_target,
            input_idx=input_idx,
            target_idx=target_idx,
            input_xyz=input_xyz,  # [P3DCV-PLUCKER] Gaussian centres of the input pixels (geometry_losses.py)
            # [b, v, 1, h, w] bool, True = valid pixel; None if every pixel is valid
            input_mask=input_pixel_valid,
            target_mask=target_pixel_valid,
        )
        if kb:
            # [P3DCV-KB] predicted KB camera and its regularisers (float32)
            result.radial_coeffs = rearrange(rc_all, 'b v d -> (b v) d')
            result.radial_coeffs_input = rc_input
            result.radial_coeffs_target = rc_target
            result.theta_e = kb_cam.theta_e
            result.k_tilde = kb_cam.k_tilde
            result.camera_f = kb_cam.f
            result.camera_raw = kb_cam.raw
            reg_cfg = self.config.training.get("camera_reg", None) or {}
            with camera_head.float32_no_autocast(device.type):
                # psi' >= eps up to the image corner (and at least up to theta_e)
                theta_hi = camera_head.kb_penalty_theta_hi(kb_cam.theta_e, kb_cam.f, kb_cam.radial_coeffs, w / h)
                monotone = camera_head.kb_monotone_penalty(
                    kb_cam.radial_coeffs, theta_hi, eps=float(reg_cfg.get("mono_eps", 0.05))
                )
                prior = ((kb_cam.k_tilde.float() - self.pose_predictor.kb_k_tilde_prior) ** 2).mean()
            result.camera_reg = edict(monotone=monotone, prior=prior)

        if vis_only_results is not None:
            result.render_video = vis_only_results.rendered_images_video.detach().clamp(0, 1)

        return result

    def _kb_plucker(self, c2w, fxfycxcy, radial_coeffs, normalized, return_moment, route):
        """[P3DCV-KB] cam_info_to_plucker with the KB camera, float32 with autocast
        disabled. Returns (plucker [(b v), 6, h, w], valid [(b v), 1, h, w]).
        route ("tokens" / "placement") is a testing aid: if it is not in
        self.kb_grad_routes, the camera is detached for this route."""
        if route not in self.kb_grad_routes:
            fxfycxcy, radial_coeffs = fxfycxcy.detach(), radial_coeffs.detach()
        with camera_head.float32_no_autocast(c2w.device.type):
            return cam_info_to_plucker(
                c2w.float(), fxfycxcy.float(), self.config.model.target_image,
                normalized=normalized, return_moment=return_moment,
                radial_coeffs=radial_coeffs.float(), return_valid_mask=True,
            )

    def _pixel_valid_mask(self, data, image_data_all, v_all):
        """Valid-pixel mask [b, v_all, 1, h, w] bool, or None if every pixel is valid.

        Taken from data["mask"] ([b, v, 1, h, w], True = valid) or data["data_mask"]
        (group loader) if the dataset provides one, else computed from the images when
        config.model.black_border_mask.enabled (black pixels connected to the
        image border are invalid, see utils/image_mask.py).
        """
        # [P3DCV-GROUP] the group loader's data_mask (float, 1 = the camera images the scene)
        # is the same thing; "mask" still wins for datasets that set it.
        given = data.get("mask")
        if given is None and data.get("data_mask") is not None:
            given = data["data_mask"] > 0.5
        if given is not None:
            mask = given.to(device=image_data_all.device, dtype=torch.bool)
            if mask.shape[1] < v_all:  # padded views repeat the last one
                mask = torch.cat([mask, mask[:, -1:].expand(-1, v_all - mask.shape[1], -1, -1, -1)], dim=1)
        elif self.black_border_mask:
            mask = image_mask.black_border_mask(
                image_data_all, threshold=self.black_border_threshold, margin=self.black_border_margin
            )
        else:
            return None
        if bool(mask.all()):
            return None
        return mask

    def add_spatial_pe(self, tokens, b, v, h_tokens, w_tokens, embedder):
        """
        Add spatial (and optionally temporal) positional encoding to tokens.
        
        Args:
            tokens (Tensor): shape [b*v, n, d]
            b (int): batch size
            v (int): number of views
            h_tokens (int): number of tokens along height
            w_tokens (int): number of tokens along width
            embedder (nn.Module): PE projection layer

        Returns:
            Tensor: tokens with spatial PE added, shape [b*v, n, d]
        """
        bv, n, d = tokens.shape
        assert (h_tokens * w_tokens) == n, f"Token count {n} != h*w {h_tokens}x{w_tokens}"

        spatial_pe = get_2d_sincos_pos_embed(
            embed_dim=d,
            grid_size=(h_tokens, w_tokens),
            device=tokens.device
        ).to(tokens.dtype)  # [n, d]

        spatial_pe = spatial_pe.reshape(1, 1, n, d).repeat(b, v, 1, 1)   # [b, v, n, d]
        spatial_pe = spatial_pe.reshape(bv, n, d)                       # [b*v, n, d]

        pe = embedder(spatial_pe)                                       # [b*v, n, d]
        return tokens + pe

    @staticmethod
    def slice_expand_and_flatten(token_tensor, B, S):
        """
        Processes specialized tokens with shape (1, 2, X, C) for multi-frame processing:
        1) Uses the first position (index=0) for the first frame only
        2) Uses the second position (index=1) for all remaining frames (S-1 frames)
        3) Expands both to match batch size B
        4) Concatenates to form (B, S, X, C) where each sequence has 1 first-position token
        followed by (S-1) second-position tokens
        5) Flattens to (B*S, X, C) for processing

        Returns:
            torch.Tensor: Processed tokens with shape (B*S, X, C)
        """

        # Slice out the "query" tokens => shape (1, 1, ...)
        query = token_tensor[:, 0:1, ...].expand(B, 1, *token_tensor.shape[2:])
        # Slice out the "other" tokens => shape (1, S-1, ...)
        others = token_tensor[:, 1:, ...].expand(B, S - 1, *token_tensor.shape[2:])
        # Concatenate => shape (B, S, ...)
        combined = torch.cat([query, others], dim=1)

        # Finally flatten => shape (B*S, ...)
        combined = combined.view(B * S, *combined.shape[2:])
        return combined

    def pose_loop_passes(self):
        """[P3DCV-LOOPMAP] Number of pose-encoder passes of this forward."""
        if self.training:
            return int(torch.randint(1, self.pose_loop_train_max + 1, (1,)).item())
        return self.pose_loop_eval_passes

    def run_pose_loop(self, x, b, v, token_valid=None):
        """[P3DCV-LOOPMAP] K passes of the pose encoder, input of pass k+1 = mix(X, Z_k).
        In training only the last pass gets a gradient (the mixing layer through its input)."""
        passes = self.pose_loop_passes()
        self.last_pose_loop_passes = passes
        z = None
        for k in range(passes):
            if self.training and k < passes - 1:
                with torch.no_grad():
                    z = self.run_vggt_encoder(self.pose_loop_mix(x, z), b, v, token_valid=token_valid)
                # torch 2.3: weights cast under no_grad stay cached without grad and break the
                # checkpointed backward of the last pass
                torch.clear_autocast_cache()
            else:
                z = self.run_vggt_encoder(self.pose_loop_mix(x, z), b, v, token_valid=token_valid)
        return z

    def run_vggt_encoder(self, all_tokens_encoder, b, v, token_valid=None):
        """token_valid: optional [b, v, l] bool, False for tokens not to attend to."""
        checkpoint_every = self.config.training.grad_checkpoint_every
        frame_mask = global_mask = None
        if token_valid is not None:
            frame_mask = image_mask.attention_key_mask(rearrange(token_valid, 'b v l -> (b v) l'))
            global_mask = image_mask.attention_key_mask(rearrange(token_valid, 'b v l -> b (v l)'))
        for i in range(0, len(self.transformer_encoder), checkpoint_every):
            if i % 2 == 0:
                # frame attention
                all_tokens_encoder = rearrange(all_tokens_encoder, 'b (v n) d -> (b v) n d', v=v)
            else:
                # global attention
                all_tokens_encoder = rearrange(all_tokens_encoder, '(b v) n d -> b (v n) d', b=b)

            key_mask = frame_mask if i % 2 == 0 else global_mask
            all_tokens_encoder = torch.utils.checkpoint.checkpoint(
                self.run_layers_encoder(i, i+1),
                all_tokens_encoder,
                key_mask,
                use_reentrant=False,
            )
            if checkpoint_every > 1:
                all_tokens_encoder = self.run_layers_encoder(i + 1, i + checkpoint_every)(all_tokens_encoder, key_mask)
        return all_tokens_encoder
    
    def run_vggt_encoder_geom(self, all_tokens_encoder, b, v, token_valid=None):
        """token_valid: optional [b, v, l] bool, False for tokens not to attend to."""
        checkpoint_every = self.config.training.grad_checkpoint_every
        frame_mask = global_mask = None
        if token_valid is not None:
            frame_mask = image_mask.attention_key_mask(rearrange(token_valid, 'b v l -> (b v) l'))
            global_mask = image_mask.attention_key_mask(rearrange(token_valid, 'b v l -> b (v l)'))
        for i in range(0, len(self.transformer_encoder_geom), checkpoint_every):
            if i % 2 == 0:
                # frame attention
                all_tokens_encoder = rearrange(all_tokens_encoder, 'b (v n) d -> (b v) n d', v=v)
            else:
                # global attention
                all_tokens_encoder = rearrange(all_tokens_encoder, '(b v) n d -> b (v n) d', b=b)

            key_mask = frame_mask if i % 2 == 0 else global_mask
            all_tokens_encoder = torch.utils.checkpoint.checkpoint(
                self.run_layers_encoder_geom(i, i+1),
                all_tokens_encoder,
                key_mask,
                use_reentrant=False,
            )
            if checkpoint_every > 1:
                all_tokens_encoder = self.run_layers_encoder_geom(i + 1, i + checkpoint_every)(all_tokens_encoder, key_mask)
        return all_tokens_encoder

    def run_layers_encoder(self, start, end):
        def custom_forward(concat_nerf_img_tokens, key_mask=None):
            for i in range(start, min(end, len(self.transformer_encoder))):
                concat_nerf_img_tokens = self.transformer_encoder[i](concat_nerf_img_tokens, key_mask=key_mask)
            return concat_nerf_img_tokens
        return custom_forward
    
    def run_layers_encoder_geom(self, start, end):
        def custom_forward(concat_nerf_img_tokens, key_mask=None):
            for i in range(start, min(end, len(self.transformer_encoder_geom))):
                concat_nerf_img_tokens = self.transformer_encoder_geom[i](concat_nerf_img_tokens, key_mask=key_mask)
            return concat_nerf_img_tokens
        return custom_forward

    def render_images_video(self, gaussian_attrs, c2w_all, fxfycxcy_all, normalized=False, step_back=0,
                            radial_coeffs_all=None):
        '''
        points_input_all  : [b, v_input, h_rend_input, w_rend_input, 3]
        features_input_all: [b, v_input, h_rend_input, w_rend_input, c]
        c2w_all           : [b*v, 4, 4]
        fxfycxcy_all      : [b*v, 4]
        radial_coeffs_all : [P3DCV-KB] None (pinhole) or [b, v, 4] KB coefficients;
                            one camera per sequence, so view 0's are used for all frames
        '''
        with torch.no_grad():
            xyz = gaussian_attrs.xyz.detach()
            features = gaussian_attrs.features.detach()
            scaling = gaussian_attrs.scaling.detach()
            rotation = gaussian_attrs.rotation.detach()
            opacity = gaussian_attrs.opacity.detach()
            c2w_all = c2w_all.detach()
            fxfycxcy_all = fxfycxcy_all.detach()

            b, v, _, _ = c2w_all.shape
            device = xyz.device

            all_renderings = []
            num_frames = 30
            traj_type = "interpolate"
            order_poses = False
            
            for i in range(b):
                c2ws = c2w_all[i]                   # [v, 4, 4]
                fxfycxcy = fxfycxcy_all[i]          # [v, 4]
                if traj_type == "interpolate":
                    # build Ks from fxfycxcy
                    Ks = torch.zeros((c2ws.shape[0], 3, 3), device=device)
                    Ks[:, 0, 0] = fxfycxcy[:, 0]
                    Ks[:, 1, 1] = fxfycxcy[:, 1]
                    Ks[:, 0, 2] = fxfycxcy[:, 2]
                    Ks[:, 1, 2] = fxfycxcy[:, 3]
                    c2ws, Ks = camera_utils.get_interpolated_poses_many(
                        c2ws[:, :3, :4], Ks, num_frames, order_poses=order_poses
                    )
                    frame_c2ws = torch.cat([c2ws.to(device), torch.tensor([[[0, 0, 0, 1]]], device=device).repeat(c2ws.shape[0], 1, 1)], dim=1)    # [v',4,4]
                    frame_fxfycxcy = torch.zeros((c2ws.shape[0], 4), device=device)
                    frame_fxfycxcy[:, 0] = Ks[:, 0, 0]      # [v',4]
                    frame_fxfycxcy[:, 1] = Ks[:, 1, 1]
                    frame_fxfycxcy[:, 2] = Ks[:, 0, 2]
                    frame_fxfycxcy[:, 3] = Ks[:, 1, 2]
                elif traj_type == "same":
                    frame_c2ws = c2ws.clone()
                    frame_fxfycxcy = fxfycxcy.clone()
                else:
                    raise NotImplementedError
                
                if step_back > 0:
                    frame_c2ws = build_stepback_c2ws(frame_c2ws, step_back_distance=step_back)

                batch_size = 5
                num_views = frame_c2ws.shape[0]
                renderings = []

                for start in range(0, num_views, batch_size):
                    end = min(start + batch_size, num_views)

                    # Slice views
                    batch_c2w = frame_c2ws[start:end].unsqueeze(0)  # [1, batch_size, 4, 4]
                    batch_fx = frame_fxfycxcy[start:end].unsqueeze(0)  # [1, batch_size, 4]

                    # [P3DCV-KB] KB camera of this sequence for every frame
                    kb_kwargs = {}
                    if radial_coeffs_all is not None:
                        kb_kwargs = dict(
                            camera_model="kb",
                            radial_coeffs=radial_coeffs_all[i, :1].detach().expand(1, end - start, 4),
                        )
                    # Call renderer on minibatch
                    rendered_images_batch = self.renderer(
                        xyz,
                        features,
                        scaling,
                        rotation,
                        opacity,
                        self.config.model.image_tokenizer.image_size,
                        self.config.model.image_tokenizer.image_size,
                        C2W=batch_c2w,
                        fxfycxcy=batch_fx,
                        **kb_kwargs,
                    ).render.squeeze(0)  # [batch_size, H, W, 3]

                    renderings.append(rendered_images_batch)

                # Concatenate all rendered minibatches
                rendered_images_all = torch.cat(renderings, dim=0)  # [num_views, H, W, 3]
                all_renderings.append(rendered_images_all)

            all_renderings = torch.stack(all_renderings)    # [b,v',c,h,w]

        render_results = edict(
            rendered_images_video=all_renderings
        )
        return render_results


def get_cam_se3(cam_info):
    '''
    cam_info: [b,num_pose_element+3+4], rot, 3d trans, 4d fxfycxcy
    '''
    b, n = cam_info.shape

    if n == 13:
        rot_6d = cam_info[:,:6]
        R = rot6d2mat(rot_6d)  # [b,3,3]
        t = cam_info[:,6:9].unsqueeze(-1)   # [b,3,1]
        fxfycxcy = cam_info[:,9:]   # normalized by resolution / shift from average, [b,4]
    elif n == 11:
        rot_quat = cam_info[:,:4]
        R = quat2mat(rot_quat)
        t = cam_info[:,4:7].unsqueeze(-1)   # [b,3,1]
        fxfycxcy = cam_info[:,7:]   # normalized by resolution / shift from average, [b,4]
    else:
        raise NotImplementedError

    Rt = torch.cat([R, t], dim=2)  # [b,3,4]
    c2w = torch.cat([Rt, 
                    torch.tensor([0, 0, 0, 1], dtype=R.dtype, device=R.device).view(1, 1, 4).repeat(b, 1, 1)], dim=1)  # [b,4,4]
    return c2w, fxfycxcy


def cam_info_to_plucker(c2w, fxfycxcy, target_imgs_info, normalized=True, return_moment=True,
                        radial_coeffs=None, return_valid_mask=False,
                        kb_max_theta=camera_utils.KB_DEFAULT_MAX_THETA):
    '''
    c2w: [b,4,4] or [b,v,4,4]
    fxfycxcy: [b,4] or [b,v,4]
    radial_coeffs: None (pinhole, the default) or Kannala-Brandt / OpenCV fisheye
        coefficients (k1, k2, k3, k4), [b,4] or [b,v,4] with the same batching as
        fxfycxcy. They are dimensionless and never normalised by the resolution.
        With coefficients, ray directions come from KB unprojection
        (camera_utils.kb_unproject) with the same pixel-space fx, fy, cx, cy and
        pixel centres (x + 0.5) as the renderer with camera_model="kb", and
        gradients flow to fxfycxcy and radial_coeffs. k1..k4 = 0 is the
        equidistant fisheye (TartanAir lcam_fish). A caller that predicts the
        coefficients passes them here and the same values to
        render_opencv_cam_gsplat(..., camera_model="kb", radial_coeffs=...).
    return_valid_mask: if True, also return a [b,1,h,w] bool mask that is False for
        pixels outside the region the KB model can represent (their rays are a
        finite placeholder without gradient). All True without radial_coeffs.
    kb_max_theta: largest incidence angle (radians) of the KB model.
    '''
    if len(c2w.shape) == 3:
        b = c2w.shape[0]
    elif len(c2w.shape) == 4:
        if radial_coeffs is not None:
            if radial_coeffs.dim() == 2:
                radial_coeffs = radial_coeffs[:, None, :].expand(c2w.shape[0], c2w.shape[1], 4)
            radial_coeffs = rearrange(radial_coeffs, "b v d -> (b v) d")
        c2w, fxfycxcy = rearrange(c2w.clone(), "b v n d -> (b v) n d"), \
            rearrange(fxfycxcy.clone(), "b v d -> (b v) d")
        b = c2w.shape[0]

    device = c2w.device
    h, w = target_imgs_info.height, target_imgs_info.width

    fxfycxcy = fxfycxcy.clone()
    if normalized:
        fxfycxcy[:, 0] *= w
        fxfycxcy[:, 1] *= h
        fxfycxcy[:, 2] *= w
        fxfycxcy[:, 3] *= h

    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    y, x = y.to(c2w), x.to(c2w)
    x = x[None, :, :].expand(b, -1, -1).reshape(b, -1)
    y = y[None, :, :].expand(b, -1, -1).reshape(b, -1)
    x = (x + 0.5 - fxfycxcy[:, 2:3]) / fxfycxcy[:, 0:1]
    y = (y + 0.5 - fxfycxcy[:, 3:4]) / fxfycxcy[:, 1:2]
    if radial_coeffs is None:
        z = torch.ones_like(x)
        ray_d = torch.stack([x, y, z], dim=2)  # [b, h*w, 3]
        valid = None
    else:
        # Kannala-Brandt unprojection, unit directions in camera space
        ray_d, valid = camera_utils.kb_unproject(
            torch.stack([x, y], dim=2),  # [b, h*w, 2]
            radial_coeffs.to(x)[:, None, :],  # [b, 1, 4]
            max_theta=kb_max_theta,
        )  # [b, h*w, 3], [b, h*w]
    ray_d = torch.bmm(ray_d, c2w[:, :3, :3].transpose(1, 2))  # [b, h*w, 3]
    ray_d = ray_d / torch.norm(ray_d, dim=2, keepdim=True)  # [b, h*w, 3]
    ray_o = c2w[:, :3, 3][:, None, :].expand_as(ray_d)  # [b, h*w, 3]

    ray_o = ray_o.reshape(b, h, w, 3).permute(0, 3, 1, 2)   # [b,3,h,w]
    ray_d = ray_d.reshape(b, h, w, 3).permute(0, 3, 1, 2)
    
    if return_moment:
        plucker = torch.cat(
            [
                torch.cross(ray_o, ray_d, dim=1),
                ray_d,
            ],
            dim=1,
        )
    else:
        plucker = torch.cat(
            [
                ray_o,
                ray_d,
            ],
            dim=1,
        )
    if return_valid_mask:
        if valid is None:
            valid = torch.ones(b, h, w, dtype=torch.bool, device=device)
        return plucker, valid.reshape(b, 1, h, w)  # [b,c=6,h,w], [b,1,h,w]
    return plucker     # [b,c=6,h,w]


class CanonicalKHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.model.transformer.d

        self.layers = nn.ModuleList([
            nn.Linear(d, d, bias=True),
            nn.SiLU(),
            nn.Linear(d, 1, bias=True)
        ])

        # Apply weight initialization
        self.apply(_init_weights)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
        return x


class PoseEstimator(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config
        self.canonical = self.config.model.pose_latent.get('canonical', 'first')
        assert self.canonical in ["first", "middle", "unordered"], \
            f"Unknown canonical mode: {self.canonical}"
        self.is_pairwise = self.config.model.pose_latent.get('mode', 'pairwise') == 'pairwise'
        self.rel_head_input = self.config.model.transformer.d * 2 if self.is_pairwise else config.model.transformer.d
        self.pose_consistency_reg_weight = self.config.training.get('pose_consistency_reg_weight', 0.0)

        self.pose_rep = self.config.model.pose_latent.get('representation', '6d')
        if self.pose_rep == '6d':
            self.num_pose_element = 6
        elif self.pose_rep == 'quat':
            self.num_pose_element = 4
        else:
            raise NotImplementedError

        self.rel_head = nn.Sequential(
            nn.Linear(
                self.rel_head_input,
                config.model.transformer.d,
                bias=True,
            ),
            nn.SiLU(),
            nn.Linear(
                config.model.transformer.d,
                self.num_pose_element+3,
                bias=True,
            ),
        )
        self.rel_head.apply(_init_weights)

        self.canonical_k_head = nn.Sequential(
            nn.Linear(
                config.model.transformer.d,
                config.model.transformer.d,
                bias=True,
            ),
            nn.SiLU(),
            nn.Linear(
                config.model.transformer.d,
                1,
                bias=False,
            ),
        )
        self.canonical_k_head.apply(_init_weights)

        self.f_bias = 1.25

        # [P3DCV-KB] Kannala-Brandt camera head (config.model.camera.model: kb).
        # In pinhole mode (the default) nothing is added, so the module tree,
        # the random initialisation and the outputs stay as before.
        self.camera_cfg = camera_head.camera_config(config.model)
        self.camera_model = str(self.camera_cfg.model)
        if self.camera_model == "kb":
            d = config.model.transformer.d
            self.kb_theta_min = math.radians(float(self.camera_cfg.theta_e_min_deg))
            self.kb_theta_max = math.radians(float(self.camera_cfg.theta_e_max_deg))
            self.kb_k_bound = float(self.camera_cfg.k_tilde_bound)
            self.kb_head = camera_head.KBIntrinsicsHead(d)
            self.kb_head.apply(_init_weights)
            theta_e0, k_tilde0 = camera_head.prior_camera(self.camera_cfg)
            raw0 = camera_head.raw_from_kb(theta_e0, k_tilde0, self.kb_theta_min, self.kb_theta_max, self.kb_k_bound)
            # not saved in checkpoints (derived from the config)
            self.register_buffer("kb_raw_prior", raw0.float(), persistent=False)
            self.register_buffer("kb_k_tilde_prior", k_tilde0.float(), persistent=False)
            self.kb_theta_e_prior = theta_e0
            camera_head.init_head_to_prior(
                self.kb_head, theta_e0, k_tilde0, self.kb_theta_min, self.kb_theta_max, self.kb_k_bound
            )
            self.kb_schedule = camera_head.parse_camera_schedule(config.training.get("camera_schedule", None))
        elif self.camera_model != "pinhole":
            raise ValueError(f"Unknown model.camera.model: {self.camera_model!r} (pinhole | kb)")

    @torch.no_grad()
    def init_kb_head_from_pinhole(self):
        """[P3DCV-KB] Warm start of the KB head after a pinhole checkpoint was loaded:
        copy the first Linear of canonical_k_head, then set the last layer so that
        the head outputs exactly the prior camera."""
        assert self.camera_model == "kb"
        self.kb_head.first.weight.copy_(self.canonical_k_head[0].weight)
        self.kb_head.first.bias.copy_(self.canonical_k_head[0].bias)
        theta_e0, k_tilde0 = camera_head.prior_camera(self.camera_cfg)
        camera_head.init_head_to_prior(
            self.kb_head, theta_e0, k_tilde0, self.kb_theta_min, self.kb_theta_max, self.kb_k_bound
        )

    def _canonical_f(self, x):
        """Pinhole focal length of the old head ([..., 1]). [P3DCV-KB] In kb mode
        canonical_k_head is not used; a placeholder is returned and the four
        fxfycxcy columns are overwritten by the KB camera in forward()."""
        if self.camera_model == "kb":
            return x.new_zeros(*x.shape[:-1], 1)
        return self.canonical_k_head(x) + self.f_bias

    def predict_kb_camera(self, x, num_real_views, iter=None, aspect_wh=1.0):
        """[P3DCV-KB] One KB camera per sequence from the camera tokens x [b, v, d],
        pooled (mean) over the first num_real_views views (padded copies excluded).
        float32 with autocast disabled. In training mode the outputs that the
        camera schedule does not learn yet are replaced by their prior value (a
        constant) before the activations."""
        v_real = max(1, min(int(num_real_views), x.shape[1]))
        with camera_head.float32_no_autocast(x.device.type):
            pooled = x[:, :v_real].float().mean(dim=1)                      # [b, d]
            raw = self.kb_head(pooled)                                       # [b, 5]
            raw_used = raw
            learn = None
            if self.training and iter is not None:
                learn = camera_head.schedule_learn_mask(self.kb_schedule, int(iter))
            if learn is not None:
                learn = learn.to(raw.device)
                raw_used = torch.where(learn, raw, self.kb_raw_prior.to(raw))
            cam = camera_head.kb_from_raw(
                raw_used, self.kb_theta_min, self.kb_theta_max, self.kb_k_bound, aspect_wh
            )
        cam.raw = raw
        cam.raw_used = raw_used
        cam.learn_mask = learn
        return cam

    def forward(self, x, v, num_real_views=None, iter=None, aspect_wh=1.0):
        '''
        x: [b*v, d] or [b, v, d]
        [P3DCV-KB] num_real_views, iter, aspect_wh are only used in kb mode. In kb
        mode the return value is (cam_info, kb_camera) with the four fxfycxcy
        columns of cam_info replaced by the KB camera's (same for every view)
        and kb_camera an edict (radial_coeffs [b, v, 4], theta_e [b],
        k_tilde [b, 4], f [b], raw [b, 5], ...). Pinhole mode returns exactly
        what it returned before.
        '''
        if self.camera_model == "kb":
            return self._forward_kb(x, v, num_real_views, iter, aspect_wh)

        if x.ndim == 2:
            x = rearrange(x, '(b v) d -> b v d', v=v)
            return_dim2 = True
        else:
            return_dim2 = False

        b = x.shape[0]

        if self.is_pairwise:
            if v == 1:
                return self.forward_canonical_single_view(x, v, self.canonical, return_dim2)
            else:
                return self.forward_canonical(x, v, self.canonical, return_dim2)
        else:
            return self.forward_global(x, v, self.canonical, return_dim2)

    def _forward_kb(self, x, v, num_real_views, iter, aspect_wh):
        """[P3DCV-KB] Pose branch unchanged, intrinsics from the KB head."""
        return_dim2 = x.ndim == 2
        x3 = rearrange(x, '(b v) d -> b v d', v=v) if return_dim2 else x
        b = x3.shape[0]
        if self.is_pairwise:
            if v == 1:
                out = self.forward_canonical_single_view(x3, v, self.canonical, False)
            else:
                out = self.forward_canonical(x3, v, self.canonical, False)
        else:
            out = self.forward_global(x3, v, self.canonical, False)
        pose_reg = None
        if isinstance(out, tuple):  # pose-consistency regulariser
            out, pose_reg = out
        cam = self.predict_kb_camera(x3, v if num_real_views is None else num_real_views, iter, aspect_wh)
        fxfycxcy = cam.fxfycxcy[:, None, :].expand(b, v, 4)
        out = torch.cat([out[..., :-4].float(), fxfycxcy], dim=-1)           # [b, v, n]
        cam.radial_coeffs_views = cam.radial_coeffs[:, None, :].expand(b, v, 4)
        cam.pose_reg = pose_reg
        if return_dim2:
            out = rearrange(out, 'b v d -> (b v) d')
        return out, cam

    def forward_global(self, x, v, canonical, return_dim2):
        '''
        Unordered: extrinsics per view, intrinsics averaged across views.
        Adds predicted offsets to canonical identity extrinsics per view.
        '''
        b = x.shape[0]

        # Identity canonical extrinsics per view
        if self.pose_rep == '6d':
            rt_canonical = torch.tensor([1, 0, 0, 0, 1, 0, 0, 0, 0], device=x.device).reshape(1, 1, 9).repeat(b, v, 1)
        elif self.pose_rep == 'quat':
            rt_canonical = torch.tensor([1, 0, 0, 0, 0, 0, 0], device=x.device).reshape(1, 1, 7).repeat(b, v, 1)
        else:
            raise NotImplementedError

        # Predict extrinsics offset (rotation and translation)
        extrinsics_offset = self.rel_head(x)  # [b, v, num_pose_element + 3]

        # Determine canonical index
        if self.canonical == "first":
            cano_idx = 0
        elif self.canonical == "middle":
            cano_idx = v // 2
        elif self.canonical == "unordered":
            cano_idx = None  # no canonical frame; apply residuals to all
        else:
            raise ValueError(f"Unknown canonical mode: {self.canonical}")

        # Apply residuals
        if cano_idx is None:
            rt_final = rt_canonical + extrinsics_offset
        else:
            # Ordered mode: zero out residuals for canonical frame
            mask = torch.ones((1, v, 1), device=x.device)
            mask[:, cano_idx, :] = 0.0
            rt_final = rt_canonical + extrinsics_offset * mask

        # Predict fx/fy per view
        fxfy_per_view = self._canonical_f(x)  # [b, v, 1]  [P3DCV-KB] was canonical_k_head(x) + f_bias
        fxfy_per_view = fxfy_per_view.repeat(1, 1, 2)           # [b, v, 2]

        # Average intrinsics across views
        fxfy_avg = fxfy_per_view.mean(dim=1, keepdim=True)      # [b, 1, 2]
        fxfy_all = fxfy_avg.repeat(1, v, 1)                     # [b, v, 2]

        # Combine extrinsics and intrinsics
        info_all = torch.cat([rt_final, fxfy_all], dim=-1)  # [b, v, num_pose_element + 3 + 2]

        # Add cx, cy (fixed at 0.5)
        cxcy_all = torch.tensor([0.5, 0.5], device=info_all.device).reshape(1, 1, 2).repeat(b, v, 1)
        info_all = torch.cat([info_all, cxcy_all], dim=-1)

        return rearrange(info_all, 'b v d -> (b v) d') if return_dim2 else info_all

    def forward_canonical(self, x, v, canonical, return_dim2):
        '''
        Canonical-based modes: "first" or "middle"
        '''
        b = x.shape[0]

        if canonical == 'first':
            x_canonical = x[:, 0:1]     # [b, 1, d]
            x_rel = x[:, 1:]            # [b, v-1, d]
        elif canonical == 'middle':
            cano_idx = v // 2
            rel_indices = torch.cat([torch.arange(cano_idx), torch.arange(cano_idx + 1, v)], dim=0).to(x.device)
            x_canonical = x[:, cano_idx:cano_idx+1]  # [b, 1, d]
            x_rel = x[:, rel_indices]                # [b, v-1, d]
        else:
            raise NotImplementedError

        # Predict canonical intrinsics
        fxfy_canonical = self._canonical_f(x_canonical[:, 0])  # [b, 1]  [P3DCV-KB] was canonical_k_head(.) + f_bias
        fxfy_canonical = fxfy_canonical.unsqueeze(1).repeat(1, 1, 2)             # [b, 1, 2]

        # Identity canonical extrinsics
        if self.pose_rep == '6d':
            rt_canonical = torch.tensor([1, 0, 0, 0, 1, 0, 0, 0, 0], device=fxfy_canonical.device).reshape(1, 1, 9).repeat(b, 1, 1)
        elif self.pose_rep == 'quat':
            rt_canonical = torch.tensor([1, 0, 0, 0, 0, 0, 0], device=fxfy_canonical.device).reshape(1, 1, 7).repeat(b, 1, 1)

        info_canonical = torch.cat([rt_canonical, fxfy_canonical], dim=-1)  # [b, 1, num_pose_element + 3 + 2]

        # Relative extrinsics
        feat_rel = torch.cat([x_canonical.repeat(1, v - 1, 1), x_rel], dim=-1)  # [b, v-1, 2*d]
        info_rel = self.rel_head(feat_rel)                                     # [b, v-1, num_pose_element + 3]
        info_all = info_canonical.repeat(1, v, 1)                             # [b, v, num_pose_element + 3 + 2]

        if canonical == 'first':
            info_all[:, 1:, :self.num_pose_element + 3] += info_rel
        elif canonical == 'middle':
            info_all[:, rel_indices, :self.num_pose_element + 3] += info_rel

        # Add cx, cy (fixed at 0.5)
        cxcy_all = torch.tensor([0.5, 0.5], device=info_all.device).reshape(1, 1, 2).repeat(b, v, 1)
        info_all = torch.cat([info_all, cxcy_all], dim=-1)

        if self.pose_consistency_reg_weight > 0:
            info_reg = self.forward_canonical_reg(x, info_all[:, :, :self.num_pose_element + 3], canonical)
            return rearrange(info_all, 'b v d -> (b v) d') if return_dim2 else info_all, info_reg
        else:
            return rearrange(info_all, 'b v d -> (b v) d') if return_dim2 else info_all

    def forward_canonical_single_view(self, x, v, canonical, return_dim2):
        '''
        Canonical-based modes: "first" or "middle"
        '''
        b = x.shape[0]

        x_canonical = x[:, 0:1]     # [b, 1, d]

        # Predict canonical intrinsics
        fxfy_canonical = self._canonical_f(x_canonical[:, 0])  # [b, 1]  [P3DCV-KB] was canonical_k_head(.) + f_bias
        fxfy_canonical = fxfy_canonical.unsqueeze(1).repeat(1, 1, 2)             # [b, 1, 2]

        # Identity canonical extrinsics
        if self.pose_rep == '6d':
            rt_canonical = torch.tensor([1, 0, 0, 0, 1, 0, 0, 0, 0], device=fxfy_canonical.device).reshape(1, 1, 9).repeat(b, 1, 1)
        elif self.pose_rep == 'quat':
            rt_canonical = torch.tensor([1, 0, 0, 0, 0, 0, 0], device=fxfy_canonical.device).reshape(1, 1, 7).repeat(b, 1, 1)

        info_canonical = torch.cat([rt_canonical, fxfy_canonical], dim=-1)    # [b, 1, num_pose_element + 3 + 2]                                    # [b, v-1, num_pose_element + 3]
        info_all = info_canonical.repeat(1, v, 1)                             # [b, v, num_pose_element + 3 + 2]

        # Add cx, cy (fixed at 0.5)
        cxcy_all = torch.tensor([0.5, 0.5], device=info_all.device).reshape(1, 1, 2).repeat(b, v, 1)
        info_all = torch.cat([info_all, cxcy_all], dim=-1)

        return rearrange(info_all, 'b v d -> (b v) d') if return_dim2 else info_all
