import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from easydict import EasyDict as edict
from einops.layers.torch import Rearrange
from einops import rearrange, repeat

from .utils_transformer import (
    QK_Norm_TransformerBlock,
    _init_weights,
    _init_weights_layerwise
)
from utils import camera_utils
from .utils_pe import get_2d_sincos_pos_embed
from .utils_rot import rot6d2mat, quat2mat
from .utils_gaussian import UCM_MODELS, get_point_range_func, Renderer, camera_rays
from .utils_vis import build_stepback_c2ws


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


CORNER_OPACITY_LOGIT = -20.0
"""Opacity logit that makes a Gaussian invisible for good, sigmoid(-20) is about 2e-9.

to_gs clamps the predicted logit at -10, but -10 is sigmoid 4.5e-5 and tens of thousands of such
Gaussians still add up to a visible haze, so the corners get a value below that clamp. The value is a
constant, never a prediction, so it cannot destabilise anything.
"""


def corner_gaussian_mask(hh, ww, ph, pw, device=None):
    """Which Gaussian of ONE input view is born on a black corner pixel, [hh*ww*ph*pw] bool.

    A fisheye image such as TartanAir lcam_fish only fills the circle that spans its width, the four
    corners outside it are black. E-RayZer still turns every one of those pixels into a Gaussian, and
    the loss never sees them because the target mask (render_mask with image_circle) cuts the same
    circle away, so they are free to drift anywhere and leak into other views.

    The circle is a property of the image data, pixel centres, centre (w/2, h/2), radius w/2, the same
    definition render_mask uses. It is deliberately NOT built from the predicted intrinsics, which move
    during training, since which pixels are black is fixed by the camera that recorded the images.

    The returned order is the Gaussian order of ERayZer.forward, 'b (v hh ww ph pw) c', so pixel (y, x)
    of a view sits at index ((y // ph * ww + x // pw) * ph + y % ph) * pw + x % pw.
    """
    h, w = hh * ph, ww * pw
    y, x = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    outside = (x + 0.5 - w / 2) ** 2 + (y + 0.5 - h / 2) ** 2 > (w / 2) ** 2
    return rearrange(outside, "(hh ph) (ww pw) -> (hh ww ph pw)", ph=ph, pw=pw)


def mask_corner_opacity(opacity, corner_mask, v_input, logit=CORNER_OPACITY_LOGIT):
    """Make the Gaussians of the black image corners invisible, opacity [b, v_input*n, 1] of logits.

    corner_mask is the single view mask of corner_gaussian_mask, [n] bool, tiled over the input views
    because the Gaussians are laid out as 'b (v hh ww ph pw) c'. The mask is a constant, so the filled
    entries simply receive no gradient while every other entry stays bit for bit what it was.
    """
    tiled = corner_mask.to(opacity.device).repeat(v_input)[None, :, None]
    return opacity.masked_fill(tiled, logit)


def mask_corner_opacity_from_data(opacity, data_mask, ph, pw, logit=CORNER_OPACITY_LOGIT):
    """Hide the Gaussians born on pixels that carry no image data, opacity [b, v_input*n, 1].

    `data_mask` is [b, v_input, 1, h, w] of the INPUT views, 1 where the image is real. It replaces
    the fixed circle of `corner_gaussian_mask` once the camera augmentation gives every sample its
    own camera, whose valid region depends on the drawn model, field of view and alpha.

    The Gaussian order is the 'b (v hh ww ph pw) c' of ERayZer.forward, the same order
    corner_gaussian_mask produces for a single view, so the rearrange below must match it exactly.
    """
    outside = data_mask[:, :, 0] <= 0.5
    outside = rearrange(outside, "b v (hh ph) (ww pw) -> b (v hh ww ph pw)", ph=ph, pw=pw)
    return opacity.masked_fill(outside[..., None], logit)


DEFAULT_TANGENT_MAX_STEP = 0.05
"""Relative depth change per coarse pixel above which a pixel counts as an EDGE, not a slope.

The same criterion `scripts/hires_slant_diagnosis.py` uses to keep depth discontinuities out of its
slant bins, and for the same reason: at a silhouette the depth gradient is a jump between two
surfaces, not the tilt of one, and a tangent plane fitted to it is meaningless. That diagnosis found
36 percent of all pixels on such edges, carrying the highest error of any group, so this is not a
rare corner case but a third of the image.
"""

DEFAULT_TANGENT_MAX_OFFSET = 2.0
"""Largest depth offset of a child, in units of the lateral spacing between two children.

A child moved further along its ray than a couple of times its own spacing from its neighbour is no
longer a sub pixel refinement of its parent, it is a Gaussian somewhere else. The spacing at range d
is d / f with f in pixels of the fine grid, which is also roughly the footprint the child has to
cover, so the cap is in the one unit that means the same thing at every depth and every focal
length. At the slants this data actually shows the cap does not bind: the offset reaches twice the
spacing only at a slant of about 4, which is the top of the measured range.
"""


def tangent_plane_depth_offset(
    depth,
    u,
    focal,
    max_relative_step=DEFAULT_TANGENT_MAX_STEP,
    max_offset=DEFAULT_TANGENT_MAX_OFFSET,
):
    """How much each child's range has to move to sit on the surface instead of on a sphere.

    `depth` is the predicted range per FINE pixel, [b, v, 1, H, W], `focal` is [b, v] in fine pixels,
    and the result has the shape of `depth` and is meant to be added to it.

    THE PROBLEM. Every child inherits the range its parent predicted and sits on its own sub pixel
    ray, so the u*u children of a pixel lie on a sphere of that radius around the camera. A surface
    is a plane, not a sphere, and the two only agree where the surface faces the camera. Measured on
    the real checkpoint, the error of the rebuild rises monotonically by a factor of 2.5 across the
    slant of the surface while the control, which carries the resolution change and no tiling, stays
    flat. That is what this corrects.

    THE CORRECTION. Within one parent block the surface is, to first order, a plane, so the range at
    a child offset by delta from the parent centre is d + grad(d) . delta. The gradient is taken on
    the COARSE grid, the block mean of the fine depth, because that is the grid the surface is
    sampled on; taking it on the fine depth map would differentiate a map that is piecewise constant
    inside a block at step 0 and would see the block boundaries as cliffs. What is added is only the
    first order term, so whatever the head predicts per child on top of its block mean survives, and
    a trained head can unlearn the term because it is a deterministic function of its own output.

    WHERE IT MUST NOT ACT. On a depth edge the gradient is a jump between two surfaces. Fitting a
    plane there would throw children far in front of or behind both of them, so the offset is zeroed
    wherever the relative step exceeds `max_relative_step`, and what is left is capped at
    `max_offset` lateral spacings so that no child can be moved further than its own footprint.
    """
    b, v, _, height, width = depth.shape
    if u == 1:
        return torch.zeros_like(depth)

    flat = depth.reshape(b * v, 1, height, width)
    # The parent grid: one value per u*u block, which at step 0 is exactly the parent's own range.
    coarse = F.avg_pool2d(flat, u)
    padded = F.pad(coarse, (1, 1, 1, 1), mode="replicate")
    d_dy = 0.5 * (padded[..., 2:, 1:-1] - padded[..., :-2, 1:-1])
    d_dx = 0.5 * (padded[..., 1:-1, 2:] - padded[..., 1:-1, :-2])

    # A jump, not a slope: both components go to zero together, so an edge leaves the children of
    # that parent exactly where they are today.
    relative_step = torch.sqrt(d_dy**2 + d_dx**2) / coarse.abs().clamp_min(1e-6)
    on_edge = relative_step > max_relative_step
    d_dy = d_dy.masked_fill(on_edge, 0.0)
    d_dx = d_dx.masked_fill(on_edge, 0.0)

    # Where each child sits inside its block, in coarse pixels from the parent centre. Child (i, j)
    # of a u by u block covers the fine pixel whose centre is at (i + 0.5) / u of the block.
    steps = (torch.arange(u, device=depth.device, dtype=depth.dtype) + 0.5) / u - 0.5
    offset_y = steps[:, None].expand(u, u).repeat(height // u, width // u)
    offset_x = steps[None, :].expand(u, u).repeat(height // u, width // u)

    fine_dy = d_dy.repeat_interleave(u, dim=-2).repeat_interleave(u, dim=-1)
    fine_dx = d_dx.repeat_interleave(u, dim=-2).repeat_interleave(u, dim=-1)
    offset = fine_dy * offset_y + fine_dx * offset_x

    # The cap, in world units: one lateral spacing between neighbouring children is range / focal,
    # with the focal length in fine pixels.
    spacing = coarse.repeat_interleave(u, dim=-2).repeat_interleave(u, dim=-1) / focal.reshape(
        b * v, 1, 1, 1
    ).abs().clamp_min(1e-6)
    limit = (max_offset * spacing).abs()
    return torch.clamp(offset, -limit, limit).reshape(b, v, 1, height, width)


def corner_masking_default(config):
    """Whether to hide the corner Gaussians unless model.mask_input_corners says otherwise.

    On for fisheye input data (camera_name contains "fish") rendered with a wide angle camera model.
    Off for pinhole: there the loss has no mask at all, every pixel including the corners is supervised,
    and hiding Gaussians would change a training that works.
    """
    dataset = config.get("dataset", edict())
    camera_name = str(dataset.get("camera_name", "")) if isinstance(dataset, dict) else ""
    camera_model = config.model.get("camera_model", "pinhole")
    return "fish" in camera_name and camera_model != "pinhole"


class GaussiansUpsampler(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        # scale and opacity initialization
        self.scaling_bias = self.config.model.get("scaling_bias", -2.3)
        self.scaling_max = self.config.model.get("scaling_max", -1.2)
        self.opacity_bias = self.config.model.get("opacity_bias", -2.0)

        # With model.gs_per_pixel_sqrt = u every input pixel becomes u*u Gaussians sitting on a u
        # times finer ray grid, so each of them has to cover u times less of the image to paint the
        # same surface. scaling is a log size, so dividing the size by u is subtracting log(u), and
        # BOTH ends move: scaling_max is where the largest Gaussians of a trained checkpoint sit, and
        # leaving the cap where it was would keep exactly those at their old size while every other
        # Gaussian shrinks, which is the opposite of what a sharper head is for.
        #
        # Both shifts are config keys, because how far they SHOULD move is a question with an
        # answer that can be measured. The children inherit their parent's opacity logit and get
        # one u'th of its size, which keeps the summed alpha of the layer the same, and a first
        # order calculation says that is also what keeps its composited opacity the same, see
        # scripts/tile_shift_sweep.py for the calculation and for the measurement that goes with it.
        # The defaults are exactly what the code did before they existed: -log(u) on the scale and
        # nothing on the opacity. They only ever matter for a model with u above 1, which is why a
        # step 0 evaluation can measure them.
        u = int(self.config.model.get("gs_per_pixel_sqrt", 1))
        if u > 1:
            scale_shift = float(self.config.model.get("tile_scale_log_shift", -math.log(u)))
            opacity_shift = float(self.config.model.get("tile_opacity_logit_shift", 0.0))
            self.scaling_bias = self.scaling_bias + scale_shift
            self.scaling_max = self.scaling_max + scale_shift
            self.opacity_bias = self.opacity_bias + opacity_shift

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


class ERayZer(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config
        self.d = self.config.model.transformer.d
        self.d_head = self.config.model.transformer.d_head
        self.hh = self.ww = self.config.model.image_tokenizer.image_size // self.config.model.image_tokenizer.patch_size
        self.ph = self.pw = self.config.model.image_tokenizer.patch_size
        self.inference = True
        self.freeze_focal_steps = self.config.training.get(
            "freeze_focal_steps",
            self.config.training.get("no_pass_steps", 0),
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
        camera_model = self.config.model.get("camera_model", "pinhole")
        if camera_model in UCM_MODELS:
            # (E)UCM alpha per scene, starts at alpha_init and stays in (0, 1).
            self.alpha_head = nn.Linear(self.config.model.transformer.d, 1)
            nn.init.zeros_(self.alpha_head.weight)
            a0 = float(self.config.model.get("alpha_init", 0.5))
            nn.init.constant_(self.alpha_head.bias, math.log(a0 / (1 - a0)))
        self.learn_beta = bool(self.config.model.get("learn_beta", False))
        if camera_model == "eucm":
            # EUCM beta per scene, the second shape parameter of the camera. beta = 1 is exactly the
            # UCM, and that is where this head is pinned: unless model.learn_beta is on, forward
            # replaces its output by a constant 1.0, so no gradient reaches it and the rendering is
            # the UCM one bit for bit. The head still exists, lands in the checkpoint and in the
            # camera parameter group of the optimizer, so turning beta on later changes one switch
            # and nothing else. exp() of the head keeps a learned beta positive, and the zero
            # initialisation makes exp(0) = 1 the starting point of the learnable mode as well.
            self.beta_head = nn.Linear(self.config.model.transformer.d, 1)
            nn.init.zeros_(self.beta_head.weight)
            nn.init.zeros_(self.beta_head.bias)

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

        # 3D gaussian decoder.
        #
        # model.gs_per_pixel_sqrt = u is the only thing that makes the Gaussians finer than the
        # transformer: the token grid stays hh x ww at the configured image size, but every token now
        # decodes a (ph*u) x (pw*u) block instead of a ph x pw one, so the Gaussian grid is u times
        # finer per axis and u*u Gaussians are born per input pixel. The transformer, its tokens and
        # its plucker embedding are untouched, only this last linear layer grows, which is what keeps
        # the cost of a sharper reconstruction in one place.
        #
        # gph and gpw are therefore the block size of everything on the Gaussian side, while ph and
        # pw stay the patch size of the tokenizers. At u = 1 the two are the same object and every
        # expression below is literally the one from before.
        self.gs_per_pixel_sqrt = int(self.config.model.get("gs_per_pixel_sqrt", 1))
        if self.gs_per_pixel_sqrt < 1:
            raise ValueError(
                f"model.gs_per_pixel_sqrt is a positive integer, got {self.config.model.gs_per_pixel_sqrt!r}"
            )
        self.gph = self.ph * self.gs_per_pixel_sqrt
        self.gpw = self.pw * self.gs_per_pixel_sqrt
        # Height and width of the Gaussian ray grid, the resolution the target views are rendered and
        # supervised at. cam_info_to_plucker reads height and width off this object.
        self.gaussian_image = edict(
            height=int(self.config.model.target_image.height) * self.gs_per_pixel_sqrt,
            width=int(self.config.model.target_image.width) * self.gs_per_pixel_sqrt,
        )
        # Put the children of a pixel on the local tangent plane of the surface rather than on a
        # sphere of their parent's range, see tangent_plane_depth_offset. Off by default: it changes
        # where every Gaussian of a fine model sits, so a run has to ask for it.
        # Render the INPUT views as well as the target views, so an evaluation can score the two
        # groups apart. Off by default: it is a second render of the whole scene and only a
        # diagnosis wants it.
        self.render_input_views = bool(self.config.model.get("render_input_views", False))
        self.tile_tangent_depth = bool(self.config.model.get("tile_tangent_depth", False))
        self.tile_tangent_max_step = float(
            self.config.model.get("tile_tangent_max_step", DEFAULT_TANGENT_MAX_STEP)
        )
        self.tile_tangent_max_offset = float(
            self.config.model.get("tile_tangent_max_offset", DEFAULT_TANGENT_MAX_OFFSET)
        )
        self.image_token_decoder = nn.Sequential(
            nn.LayerNorm(self.d, bias=False),
            nn.Linear(
                self.d,
                (self.gph * self.gpw) * (
                    3 + (self.config.model.gaussians.sh_degree + 1) ** 2 * 3 + 3 + 4 + 1
                ),
                bias=False,
            ),
        )
        self.image_token_decoder.apply(_init_weights)

        self.upsampler = GaussiansUpsampler(self.config)
        self.range_func = get_point_range_func(self.config.model.gaussians)
        self.renderer = Renderer(self.config)

        # One camera per view. fx, fy, cx, cy have always been predicted from the camera token of
        # each view, so they are per view already; alpha and beta were the only parts built from the
        # mean of the view tokens and broadcast. These heads add a deviation per view on top of that
        # scene value, before the sigmoid respectively the exp, so the scene value keeps acting as
        # the prior and the deviation only has to explain what sets one view apart.
        #
        # Both heads are initialised to zero, weight and bias, so the deviation is exactly 0.0 and
        # the forward pass starts out bitwise identical to the one camera per scene model. They are
        # created whenever their scene head exists, so the parameter set does not depend on
        # model.camera_per_view and a checkpoint moves between the two arms of a comparison without
        # a key mismatch. The switch only decides whether the deviation is used; off reproduces the
        # old expression literally. The names contain "alpha_head" and "beta_head", which puts them
        # in the camera parameter group of the optimizer, see train.CAMERA_HEAD_NAMES.
        #
        # Built last on purpose: nn.Linear draws from the global generator, so creating them next to
        # alpha_head would shift the random initialisation of every module built after it and a run
        # from scratch with a fixed seed would silently get different weights everywhere.
        self.camera_per_view = bool(self.config.model.get("camera_per_view", True))
        if hasattr(self, "alpha_head"):
            self.alpha_head_view = nn.Linear(self.config.model.transformer.d, 1)
            nn.init.zeros_(self.alpha_head_view.weight)
            nn.init.zeros_(self.alpha_head_view.bias)
        if hasattr(self, "beta_head"):
            self.beta_head_view = nn.Linear(self.config.model.transformer.d, 1)
            nn.init.zeros_(self.beta_head_view.weight)
            nn.init.zeros_(self.beta_head_view.bias)

        # Gaussians born on the black corners of a fisheye input image are never supervised, see
        # corner_gaussian_mask. An explicit model.mask_input_corners always wins over the default.
        self.mask_input_corners = bool(
            self.config.model.get("mask_input_corners", corner_masking_default(self.config))
        )
        # not persistent: the mask is derived from the configured image size, no checkpoint carries it
        self.register_buffer(
            "corner_mask",
            corner_gaussian_mask(self.hh, self.ww, self.gph, self.gpw),
            persistent=False,
        )

        # Colour skip from the input image to the DC term of the spherical harmonics, only once the
        # head predicts more than one Gaussian per pixel. A token carries a whole patch through a
        # 768 wide bottleneck, so the colour of a single sub pixel is exactly the detail that
        # bottleneck cannot hold, while the image itself has it for free. The weight starts at zero,
        # so the forward pass of a loaded checkpoint is unchanged at step 0 and the skip is something
        # training adds rather than something it first has to undo.
        #
        # Built last on purpose, after the camera heads: nn.Linear draws from the global generator,
        # so creating it earlier would shift the random initialisation of every module built after it
        # and a run from scratch with a fixed seed would silently get different weights everywhere.
        if self.gs_per_pixel_sqrt > 1:
            self.color_skip = nn.Linear(3, 3, bias=False)
            nn.init.zeros_(self.color_skip.weight)
        else:
            self.color_skip = None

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

    def camera_parameter_per_view(self, scene_logit, view_head, view_tokens, activation, v_all):
        """One camera parameter for every view: a scene value plus a deviation per view.

        `scene_logit` is [b, 1] off the mean of the view tokens, `view_tokens` is [b, v_all, d], and
        the result is [b, v_all, 1] after `activation` (sigmoid for alpha, exp for beta). The
        deviation is added before the activation, so it moves the parameter in the unconstrained
        coordinate and the activation still bounds the result.

        With `model.camera_per_view` off this is literally the expression the one camera per scene
        model used, which is what makes the comparison between the two arms a fair one. With it on
        and the view head at its zero initialisation the deviation is exactly 0.0, so
        `activation(x + 0.0)` returns the same bits as `activation(x)` and the start of training is
        unchanged; `tests/test_camera_per_view.py` pins that.
        """
        if not self.camera_per_view:
            return activation(scene_logit)[:, None].expand(-1, v_all, -1)
        deviation = view_head(view_tokens).float()                                # [b, v_all, 1]
        return activation(scene_logit[:, None] + deviation)

    def forward(
        self,
        data,
        iter=0,
        create_visual=False,
        render_video=False,
        fxfycxcy_override=None,
        c2w_override=None,
    ):
        """`fxfycxcy_override` and `c2w_override` are optional and off by default; with both absent
        this method is the one it was before they existed. Each replaces what the network predicted
        at the single point where that quantity is last written, so the whole reconstruction is
        built with it. See replace_intrinsics and replace_poses, and mind the scale on the poses.
        """
        image_all = data['image'] * 2.0 - 1.0                                     # [b, v_all, c, h, w], range (0,1) to (-1,1)
        b, v, c, h, w = image_all.shape
        device = image_all.device
        batch_idx = torch.arange(b, device=device).unsqueeze(1)
        image_data_all = data["image"]
        # Which pixels of each view carry real image data, [b, v_all, 1, h, w] or None. The camera
        # augmentation resamples every sample to its own camera, so the valid region is no longer
        # the fixed image circle of lcam_fish but differs from sample to sample.
        data_mask_all = data.get("data_mask")
        if data_mask_all is not None:
            data_mask_all = data_mask_all.to(device=device, dtype=image_data_all.dtype)

        # The high resolution views, [b, v_all, c, h*u, w*u]. With more than one Gaussian per input
        # pixel the Gaussian grid, the rendering and the loss all live at h*u, w*u, so the target has
        # to be a real image of that size; upsampling the h x w one would measure sharpness that was
        # never in the data. The loader delivers it as "image_hr", see TartanAirDataset.
        u = self.gs_per_pixel_sqrt
        image_hr_all = data_mask_hr_all = None
        if u > 1:
            image_hr_all = data.get("image_hr")
            if image_hr_all is None:
                raise ValueError(
                    "model.gs_per_pixel_sqrt > 1 renders and supervises at the high resolution and "
                    "needs the batch field 'image_hr'; the tartanair loader produces it, see "
                    "TartanAirDataset._augmented_views"
                )
            image_hr_all = image_hr_all.to(device=device, dtype=image_data_all.dtype)
            if image_hr_all.shape[-2:] != (h * u, w * u):
                raise ValueError(
                    f"'image_hr' is {tuple(image_hr_all.shape[-2:])}, expected {(h * u, w * u)} for "
                    f"model.gs_per_pixel_sqrt={u}"
                )
            data_mask_hr_all = data.get("data_mask_hr")
            if data_mask_hr_all is None and data_mask_all is not None:
                raise ValueError(
                    "a batch with 'data_mask' and model.gs_per_pixel_sqrt > 1 also needs "
                    "'data_mask_hr', the same mask at the resolution the loss is taken at"
                )
            if data_mask_hr_all is not None:
                data_mask_hr_all = data_mask_hr_all.to(device=device, dtype=image_data_all.dtype)

        # Padding input to 10 views if less than 10 views (repeat the last view)
        if v < 10:
            pad_input = True
            v_all = 10
            pad_views = 10 - v
            last_view = image_all[:, -1:, ...].repeat(1, pad_views, 1, 1, 1)
            image_all = torch.cat([image_all, last_view], dim=1)                   # [b, v_all, c, h, w]
            last_image = image_data_all[:, -1:, ...].repeat(1, pad_views, 1, 1, 1)
            image_data_all = torch.cat([image_data_all, last_image], dim=1)
            if data_mask_all is not None:  # the padded views repeat the last one, mask included
                last_mask = data_mask_all[:, -1:, ...].repeat(1, pad_views, 1, 1, 1)
                data_mask_all = torch.cat([data_mask_all, last_mask], dim=1)
            if image_hr_all is not None:  # the high resolution views repeat with them
                last_hr = image_hr_all[:, -1:, ...].repeat(1, pad_views, 1, 1, 1)
                image_hr_all = torch.cat([image_hr_all, last_hr], dim=1)
            if data_mask_hr_all is not None:
                last_mask_hr = data_mask_hr_all[:, -1:, ...].repeat(1, pad_views, 1, 1, 1)
                data_mask_hr_all = torch.cat([data_mask_hr_all, last_mask_hr], dim=1)
        else:
            pad_input = False
            v_all = v

        if u == 1:
            # One Gaussian per pixel: the high resolution views ARE the views, so every expression
            # below that reads them is the one this model always had.
            image_hr_all, data_mask_hr_all = image_data_all, data_mask_all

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
        all_tokens = self.run_vggt_encoder(all_tokens, b, v_all)
        all_tokens = rearrange(all_tokens, 'b (v n) d -> (b v) n d', v=v_all)
        cam_tokens, _, _ = all_tokens.split([1, self.num_register_tokens, n], dim=1) 

        # get se3 poses and intrinsics
        cam_tokens = cam_tokens[:, 0]                                             # [b*v_all, d]
        cam_info = self.pose_predictor(cam_tokens, v_all)                 # [b*v_all, num_pose_element+3+4], rot, 3d trans, 4d fxfycxcy
        pred_c2w, pred_fxfycxcy = get_cam_se3(cam_info) # [b*v_all, 4, 4], [b*v_all, 4]
        pred_c2w = rearrange(pred_c2w, '(b v) n d -> b v n d', b=b)
        pred_fxfycxcy = rearrange(pred_fxfycxcy, '(b v) d -> b v d', b=b)
        if hasattr(self, "alpha_head"):  # (E)UCM alpha as a fifth intrinsic, a scene value per view
            view_tokens = rearrange(cam_tokens, '(b v) d -> b v d', b=b)                          # [b, v_all, d]
            scene_token = view_tokens.mean(1)                                                     # [b, d]
            alpha = self.camera_parameter_per_view(
                self.alpha_head(scene_token).float(),  # bf16 would saturate at 1
                self.alpha_head_view, view_tokens, torch.sigmoid, v_all,
            )                                                                                     # [b, v_all, 1]
            pred_fxfycxcy = torch.cat([pred_fxfycxcy, alpha.to(pred_fxfycxcy)], dim=-1)
            if hasattr(self, "beta_head"):  # EUCM beta as a sixth intrinsic, see __init__
                beta = self.camera_parameter_per_view(
                    self.beta_head(scene_token).float(),
                    self.beta_head_view, view_tokens, torch.exp, v_all,
                )
                if not self.learn_beta:
                    # Exactly 1.0 and detached from both heads, which makes the camera the plain UCM.
                    beta = torch.ones_like(beta)
                pred_fxfycxcy = torch.cat([pred_fxfycxcy, beta.to(pred_fxfycxcy)], dim=-1)
        if fxfycxcy_override is not None:
            # Build the scene with a camera that comes from outside instead of the predicted one.
            # Here and nowhere else, because this is the last line that writes pred_fxfycxcy and
            # every later reader of the intrinsics (the plucker rays of the input views, the
            # pixelaligned Gaussian centres, the render of the target views, the returned camera)
            # reads it. Replacing it at this one point is therefore the same as predicting that
            # camera, which is exactly what the rebuilt reconstruction has to mean.
            pred_fxfycxcy = replace_intrinsics(fxfycxcy_override, pred_fxfycxcy, b, v_all)
        if c2w_override is not None:
            # The same for the poses, at the same point and for the same reason: every later reader
            # of the poses reads pred_c2w. The caller has to have aligned them into this model's
            # frame and scale already, see replace_poses and camera_eval.align_similarity.
            pred_c2w = replace_poses(c2w_override, pred_c2w, b, v_all)
        if iter < self.freeze_focal_steps:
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
        # Target image and masks come from the high resolution views, which at u = 1 are the views
        # themselves: the loss is taken where the Gaussians are, and the corner mask indexes the
        # Gaussian grid.
        target_image = image_hr_all[batch_idx, target_idx]
        v_input = input_idx.shape[1]
        data_mask_input = data_mask_target = None
        if data_mask_hr_all is not None:
            data_mask_input = data_mask_hr_all[batch_idx, input_idx]             # [b, v_input, 1, h*u, w*u]
            data_mask_target = data_mask_hr_all[batch_idx, target_idx]           # [b, v_target, 1, h*u, w*u]

        plucker_rays_input = cam_info_to_plucker(c2w_input, fxfycxcy_input, self.config.model.target_image, normalized=normalized, return_moment=True, camera_model=self.config.model.get("camera_model", "pinhole"))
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
        all_tokens = self.run_vggt_encoder_geom(all_tokens, b, v_input)                                                   # [b, v_input*n, d]
        img_aligned_gaussians = self.image_token_decoder(all_tokens)
        img_aligned_gaussians = rearrange(
            img_aligned_gaussians,
            'b (v n) d -> b v n d',
            v=v_input,
        )
        img_aligned_gaussians = rearrange(
            img_aligned_gaussians,
            'b v n (ph pw c) -> b (v n ph pw) c',
            ph=self.gph,
            pw=self.gpw,
        )
        xyz, features, scaling, rotation, opacity = self.upsampler.to_gs(img_aligned_gaussians)
        if self.color_skip is not None:
            # The colour of the high resolution pixel this Gaussian is born on, in the (-1, 1) range
            # the tokenizer sees, laid out in the Gaussian order 'b (v hh ww ph pw) c'. It is added
            # to the DC term of the spherical harmonics, the constant part of the colour, and to
            # nothing else; the view dependent terms stay the transformer's business.
            pixel_color = rearrange(
                image_hr_all[batch_idx, input_idx] * 2.0 - 1.0,
                "b v c (hh ph) (ww pw) -> b (v hh ww ph pw) c",
                ph=self.gph,
                pw=self.gpw,
            )
            dc = features[:, :, :1, :] + self.color_skip(pixel_color.to(features.dtype))[:, :, None, :]
            features = torch.cat([dc, features[:, :, 1:, :]], dim=2)
        if self.mask_input_corners:
            # right here, so every later user of opacity sees the same tensor: the renderer, the video
            # renderer and the usage and opacity statistics further down
            if data_mask_input is not None:
                opacity = mask_corner_opacity_from_data(opacity, data_mask_input, self.gph, self.gpw)
            else:
                opacity = mask_corner_opacity(opacity, self.corner_mask, v_input)
        img_aligned_xyz = rearrange(
            xyz,
            "b (v hh ww ph pw) c -> b v c (hh ph) (ww pw)",
            v=v_input,
            hh=self.hh,
            ww=self.ww,
            ph=self.gph,
            pw=self.gpw,
        )

        if self.config.model.hard_pixelalign:
            img_aligned_xyz = img_aligned_xyz.mean(dim=2, keepdim=True)
            img_aligned_xyz = self.range_func(img_aligned_xyz)
            # self.gaussian_image is model.target_image scaled by u, so every Gaussian sits on the ray
            # of its OWN sub pixel of the input view rather than four of them sharing one ray.
            plucker_rays_input = cam_info_to_plucker(c2w_input, fxfycxcy_input, self.gaussian_image, normalized=normalized, return_moment=False, camera_model=self.config.model.get("camera_model", "pinhole"))
            plucker_rays_input = rearrange(plucker_rays_input, '(b v) c h w -> b v c h w', b=b)
            ray_o, ray_d = plucker_rays_input.split([3, 3], dim=2)
            if self.tile_tangent_depth:
                # Put the children of a pixel on the local tangent plane instead of on a sphere of
                # their parent's range, see tangent_plane_depth_offset. Off by default, so a run
                # that does not ask for it builds the Gaussians exactly as before.
                img_aligned_xyz = img_aligned_xyz + tangent_plane_depth_offset(
                    img_aligned_xyz,
                    self.gs_per_pixel_sqrt,
                    fxfycxcy_input[..., 0] * self.gaussian_image.width,
                    self.tile_tangent_max_step,
                    self.tile_tangent_max_offset,
                )
            img_aligned_xyz = ray_o + img_aligned_xyz * ray_d
            xyz = rearrange(
                img_aligned_xyz,
                "b v c (hh ph) (ww pw) -> b (v hh ww ph pw) c",
                ph=self.gph,
                pw=self.gpw,
            )
        else:
            xyz = img_aligned_xyz 

        gaussian_attrs = edict(
            xyz=xyz,
            features=features,
            scaling=scaling,
            rotation=rotation,
            opacity=opacity,
        )

        loss_metrics = None
        render = None
        # Render where the Gaussians are. fxfycxcy is normalized by the image size, so the same
        # camera denormalized by h*u, w*u is the same physical camera at the finer resolution.
        height, width = h * u, w * u
        if normalized:
            fxfycxcy_target[..., 0] *= width
            fxfycxcy_target[..., 1] *= height
            fxfycxcy_target[..., 2] *= width
            fxfycxcy_target[..., 3] *= height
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

        want_gaussian_objects = bool(
            create_visual or render_video or self.config.inference or self.config.get("evaluation", False)
        )
        # The fly through is thirty interpolated frames of the whole scene, per batch element, and
        # it is the single most expensive thing in this forward pass: at five target views it draws
        # six times as many frames as the ones being scored, and with u*u Gaussians per pixel it
        # draws them out of four times as many Gaussians. Only a caller that is going to LOOK at it
        # asks for it now. A metric evaluation never reads result.render_video, so running an
        # evaluation no longer pays for it; `evaluate.py` passes render_video=True when its config
        # asks, and the viewer sets create_visual, so both keep what they had.
        vis_only_results = None
        if create_visual or render_video or self.config.inference:
            with torch.no_grad():
                vis_only_results = self.render_images_video(gaussian_attrs, c2w_target, fxfycxcy_target, normalized=False, step_back=self.config.get('evaluation_step_back_distance', 0))
                # vis_only_results_input = self.render_images_video(gaussian_attrs, c2w_input, fxfycxcy_input, normalized=False)

        # The three Gaussian statistics, straight off the tensors. They used to come out of a
        # copy.deepcopy of the GaussianModel plus a detached float copy of all five attribute
        # tensors, per batch element, in EVERY training forward pass, although nothing in the
        # training loop reads the model objects; with u*u Gaussians per pixel that copy grows with
        # u*u. get_opacity is sigmoid and get_scaling is exp (the renderer builds its GaussianModel
        # without a scaling_modifier), so this is the same arithmetic on the same shapes and the
        # numbers are unchanged to the bit. Stacking first and converting once costs one host
        # synchronisation per forward pass instead of three per batch element.
        threshold = 0.05
        usage_t, scale_t, opacity_t = [], [], []
        for i in range(xyz.size(0)):
            opacity_act = torch.sigmoid(opacity[i].detach().float())
            scaling_act = torch.exp(scaling[i].detach().float())
            usage_mask = opacity_act > threshold
            usage_t.append(usage_mask.sum() / usage_mask.numel())
            scale_t.append(scaling_act.mean())
            opacity_t.append(opacity_act.mean())
        n_items = xyz.size(0)
        stats = torch.stack(usage_t + scale_t + opacity_t).tolist()
        gaussians_usage = stats[:n_items]
        gaussians_scale = stats[n_items : 2 * n_items]
        gaussians_opacity = stats[2 * n_items :]

        # The GaussianModel objects and the pixel aligned point map are read by the viewer, the
        # inference script and the evaluation, never by the training loop, so they are built when
        # somebody asks for them. result.gaussians and result.pixelalign_xyz are therefore still
        # there in exactly the cases that read them.
        gaussians = []
        pixelalign_xyz = None
        if want_gaussian_objects:
            for i in range(n_items):
                self.renderer.gaussians_model.empty()
                gaussians_model = copy.deepcopy(self.renderer.gaussians_model)
                gaussians.append(
                    gaussians_model.set_data(
                        xyz[i].detach().float(),
                        features[i].detach().float(),
                        scaling[i].detach().float(),
                        rotation[i].detach().float(),
                        opacity[i].detach().float(),
                    )
                )
            pixelalign_xyz = rearrange(
                xyz.detach().float(),
                "b (v hh ww ph pw) c -> b v c (hh ph) (ww pw)",
                v=v_input,
                hh=self.hh,
                ww=self.ww,
                ph=self.gph,
                pw=self.gpw,
            )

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
            gaussians_usage=gaussians_usage,
            gaussians_scale=gaussians_scale,
            gaussians_opacity=gaussians_opacity,
        )

        if u > 1:
            # The same target views at the resolution the tokenizer reads, so a score taken at the
            # fine resolution can be repeated at the coarse one against the real coarse frame rather
            # than against a resampling of the fine one. Only the subset gather, no extra work.
            result.target_image_lowres = image_data_all[batch_idx, target_idx]

        if self.render_input_views:
            # The INPUT views, rendered from the frozen scene, which is the one measurement that
            # separates the two reasons a reconstruction can be blurry. The Gaussians are pixel
            # aligned to these very views, so this asks whether the model can reproduce what it was
            # SHOWN. Blurry here means the blur is already in the representation, a matter of
            # resolution or capacity; sharp here and blurry on the target views means the geometry
            # does not carry it across, which is a different problem with a different fix.
            #
            # It is a second render of the whole scene, so it is off unless a run asks for it, and
            # nothing in training does.
            fxfycxcy_input_px = fxfycxcy_input.clone()
            if normalized:
                fxfycxcy_input_px[..., 0] *= width
                fxfycxcy_input_px[..., 1] *= height
                fxfycxcy_input_px[..., 2] *= width
                fxfycxcy_input_px[..., 3] *= height
            result.render_input = self.renderer(
                xyz,
                features,
                scaling,
                rotation,
                opacity,
                height,
                width,
                C2W=c2w_input,
                fxfycxcy=fxfycxcy_input_px,
            ).render
            result.fxfycxcy_input_px = fxfycxcy_input_px
            result.input_image = image_hr_all[batch_idx, input_idx]
            if u > 1:
                result.input_image_lowres = image_data_all[batch_idx, input_idx]
            if data_mask_input is not None:
                result.input_data_mask = data_mask_input

        if data_mask_target is not None:
            # The target views are a random subset of all views, so the loss cannot use the batch
            # field directly; it needs the same subset the rendered images belong to.
            result.target_data_mask = data_mask_target

        if vis_only_results is not None:
            result.render_video = vis_only_results.rendered_images_video.detach().clamp(0, 1)

        return result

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

    def run_vggt_encoder(self, all_tokens_encoder, b, v):
        checkpoint_every = self.config.training.grad_checkpoint_every
        for i in range(0, len(self.transformer_encoder), checkpoint_every):
            if i % 2 == 0:
                # frame attention
                all_tokens_encoder = rearrange(all_tokens_encoder, 'b (v n) d -> (b v) n d', v=v)
            else:
                # global attention
                all_tokens_encoder = rearrange(all_tokens_encoder, '(b v) n d -> b (v n) d', b=b)

            all_tokens_encoder = torch.utils.checkpoint.checkpoint(
                self.run_layers_encoder(i, i+1),
                all_tokens_encoder,
                use_reentrant=False,
            )
            if checkpoint_every > 1:
                all_tokens_encoder = self.run_layers_encoder(i + 1, i + checkpoint_every)(all_tokens_encoder)
        return all_tokens_encoder
    
    def run_vggt_encoder_geom(self, all_tokens_encoder, b, v):
        checkpoint_every = self.config.training.grad_checkpoint_every
        for i in range(0, len(self.transformer_encoder_geom), checkpoint_every):
            if i % 2 == 0:
                # frame attention
                all_tokens_encoder = rearrange(all_tokens_encoder, 'b (v n) d -> (b v) n d', v=v)
            else:
                # global attention
                all_tokens_encoder = rearrange(all_tokens_encoder, '(b v) n d -> b (v n) d', b=b)

            all_tokens_encoder = torch.utils.checkpoint.checkpoint(
                self.run_layers_encoder_geom(i, i+1),
                all_tokens_encoder,
                use_reentrant=False,
            )
            if checkpoint_every > 1:
                all_tokens_encoder = self.run_layers_encoder_geom(i + 1, i + checkpoint_every)(all_tokens_encoder)
        return all_tokens_encoder

    def run_layers_encoder(self, start, end):
        def custom_forward(concat_nerf_img_tokens):
            for i in range(start, min(end, len(self.transformer_encoder))):
                concat_nerf_img_tokens = self.transformer_encoder[i](concat_nerf_img_tokens)
            return concat_nerf_img_tokens
        return custom_forward
    
    def run_layers_encoder_geom(self, start, end):
        def custom_forward(concat_nerf_img_tokens):
            for i in range(start, min(end, len(self.transformer_encoder_geom))):
                concat_nerf_img_tokens = self.transformer_encoder_geom[i](concat_nerf_img_tokens)
            return concat_nerf_img_tokens
        return custom_forward

    def render_images_video(self, gaussian_attrs, c2w_all, fxfycxcy_all, normalized=False, step_back=0):
        '''
        points_input_all  : [b, v_input, h_rend_input, w_rend_input, 3]
        features_input_all: [b, v_input, h_rend_input, w_rend_input, c]
        c2w_all           : [b*v, 4, 4]
        fxfycxcy_all      : [b*v, 4]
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
                    frame_fxfycxcy = fxfycxcy[:1].repeat(c2ws.shape[0], 1)  # keeps the UCM alpha column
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

                    # Call renderer on minibatch
                    # The intrinsics arrive already denormalized by the resolution the target views
                    # were rendered at, h*u by w*u, so the video has to use that same resolution or
                    # it would draw a zoomed in crop of the scene.
                    video_size = self.config.model.image_tokenizer.image_size * self.gs_per_pixel_sqrt
                    rendered_images_batch = self.renderer(
                        xyz,
                        features,
                        scaling,
                        rotation,
                        opacity,
                        video_size,
                        video_size,
                        C2W=batch_c2w,
                        fxfycxcy=batch_fx,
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


def replace_intrinsics(override, predicted, b, v):
    """`override` in the place of the intrinsics `predicted`, [b, v, d] like them.

    The camera a reconstruction is BUILT with, handed in from outside. The benchmark uses it to ask
    the one question the rescoring of a frozen scene cannot answer: a scene rendered with a corrected
    camera loses PSNR because its Gaussians are pixel aligned to the camera that built it, so the
    only way to find out whether the corrected camera is better is to build the scene with it.

    `override` is [b, v, d] or [b*v, d] in the layout `ERayZer.forward` returns as `result.fxfycxcy`,
    which is the NORMALISED form: fx and cx as fractions of the width, fy and cy of the height, with
    alpha and beta, where the camera model has them, appended unnormalised. It has to carry exactly
    as many views and exactly as many parameters as the prediction, padding views included, because
    it replaces it entirely and a silently broadcast row would be a different camera per view
    without looking like one.

    It is cast to the dtype and device of the prediction rather than taken as it comes. Under
    autocast the predicted intrinsics are bf16, and a float32 override would otherwise change the
    dtype of everything downstream of them, which would be a second difference on top of the camera.

    Only the intrinsics move. The poses are not touched, deliberately: a per scene refinement fits
    the focal length of the camera and leaves the poses where the network put them, so an override
    that also moved the poses would be answering a different question.
    """
    if not torch.is_tensor(override):
        raise TypeError(f"the intrinsics override has to be a tensor, got {type(override).__name__}")
    if override.ndim == 2 and override.shape[0] == b * v:
        override = rearrange(override, '(b v) d -> b v d', b=b, v=v)
    if override.ndim != 3 or tuple(override.shape) != tuple(predicted.shape):
        raise ValueError(
            f"the intrinsics override is {tuple(override.shape)} but the predicted intrinsics are "
            f"{tuple(predicted.shape)}; it replaces them, so it has to have the same shape, with "
            f"one row per view (padding views included) and one column per camera parameter"
        )
    return override.to(device=predicted.device, dtype=predicted.dtype)


def replace_poses(override, predicted, b, v):
    """`override` in the place of the poses `predicted`, [b, v, 4, 4] like them.

    The twin of `replace_intrinsics`, at the same point and with the same contract, because the two
    oracles answer the same shape of question and a reader should not have to learn two mechanisms.
    Where that one says "only the intrinsics move", this one moves only the poses.

    THE SCALE IS THE TRAP. Camera poses are determined only up to a similarity: rotate, translate
    and SCALE the whole set and nothing about the pictures changes, because the depths the model
    predicts scale with them. Ground truth poses dropped in as they come are therefore in a
    different unit from the depths the head learned, and the reconstruction collapses while still
    producing a number. The caller has to align them first, see
    `erayzer_core.utils.camera_eval.align_similarity`; this function will not do it silently,
    because an alignment hidden in here would be invisible at the call site that depends on it.
    """
    if not torch.is_tensor(override):
        raise TypeError(f"the pose override has to be a tensor, got {type(override).__name__}")
    if override.ndim == 3 and override.shape[0] == b * v:
        override = rearrange(override, '(b v) i j -> b v i j', b=b, v=v)
    if override.ndim != 4 or tuple(override.shape) != tuple(predicted.shape):
        raise ValueError(
            f"the pose override is {tuple(override.shape)} but the predicted poses are "
            f"{tuple(predicted.shape)}; it replaces them, so it has to have the same shape, with "
            "one 4 by 4 per view, padding views included"
        )
    return override.to(device=predicted.device, dtype=predicted.dtype)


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


def cam_info_to_plucker(c2w, fxfycxcy, target_imgs_info, normalized=True, return_moment=True, camera_model="pinhole"):
    '''
    c2w: [b,4,4] or [b,v,4,4]
    fxfycxcy: [b,4] or [b,v,4], UCM [...,5] with alpha last, EUCM [...,6] with beta after it
    '''
    if len(c2w.shape) == 3: 
        b = c2w.shape[0]
    elif len(c2w.shape) == 4:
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

    ray_o, ray_d = camera_rays(c2w, fxfycxcy, h, w, camera_model)  # [b,h,w,3] each
    ray_o = ray_o.permute(0, 3, 1, 2)   # [b,3,h,w]
    ray_d = ray_d.permute(0, 3, 1, 2)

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
        self.f_scale = float(self.config.model.get("f_scale", 1.0))  # fisheye: maps the pinhole f to px per radian

    def forward(self, x, v):
        '''
        x: [b*v, d] or [b, v, d]
        '''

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
        fxfy_per_view = (self.canonical_k_head(x) + self.f_bias) * self.f_scale  # [b, v, 1]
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
        fxfy_canonical = (self.canonical_k_head(x_canonical[:, 0]) + self.f_bias) * self.f_scale  # [b, 1]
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
        fxfy_canonical = (self.canonical_k_head(x_canonical[:, 0]) + self.f_bias) * self.f_scale  # [b, 1]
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
