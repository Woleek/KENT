"""CLIP style losses and graph total-variation regularizer."""

from collections.abc import Iterable, Sequence
from typing import Protocol, cast

import open_clip
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torchvision import transforms


class OpenClipTokenizer(Protocol):
    def __call__(self, texts: str | list[str]) -> torch.Tensor:
        """Tokenize one or more strings for CLIP."""
        ...


class OpenClipModel(Protocol):
    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        """Encode an image batch."""
        ...

    def encode_text(self, text: torch.Tensor) -> torch.Tensor:
        """Encode a tokenized text batch."""
        ...

    def eval(self) -> "OpenClipModel":
        """Put the model in eval mode."""
        ...

    def parameters(self) -> Iterable[torch.nn.Parameter]:
        """Iterate model parameters."""
        ...

# 79 ImageNet prompt templates for CLIP text embeddings
IMAGENET_TEMPLATES = [
    "a bad photo of a {}.",
    "a sculpture of a {}.",
    "a photo of the hard to see {}.",
    "a low resolution photo of the {}.",
    "a rendering of a {}.",
    "graffiti of a {}.",
    "a bad photo of the {}.",
    "a cropped photo of the {}.",
    "a tattoo of a {}.",
    "the embroidered {}.",
    "a photo of a hard to see {}.",
    "a bright photo of a {}.",
    "a photo of a clean {}.",
    "a photo of a dirty {}.",
    "a dark photo of the {}.",
    "a drawing of a {}.",
    "a photo of my {}.",
    "the plastic {}.",
    "a photo of the cool {}.",
    "a close-up photo of a {}.",
    "a black and white photo of the {}.",
    "a painting of the {}.",
    "a painting of a {}.",
    "a pixelated photo of the {}.",
    "a sculpture of the {}.",
    "a bright photo of the {}.",
    "a cropped photo of a {}.",
    "a plastic {}.",
    "a photo of the dirty {}.",
    "a jpeg corrupted photo of a {}.",
    "a blurry photo of the {}.",
    "a photo of the {}.",
    "a good photo of the {}.",
    "a rendering of the {}.",
    "a {} in a video game.",
    "a photo of one {}.",
    "a doodle of a {}.",
    "a close-up photo of the {}.",
    "a photo of a {}.",
    "the origami {}.",
    "the {} in a video game.",
    "a sketch of a {}.",
    "a doodle of the {}.",
    "a origami {}.",
    "a low resolution photo of a {}.",
    "the toy {}.",
    "a rendition of the {}.",
    "a photo of the clean {}.",
    "a photo of a large {}.",
    "a rendition of a {}.",
    "a photo of a nice {}.",
    "a photo of a weird {}.",
    "a blurry photo of a {}.",
    "a cartoon {}.",
    "art of a {}.",
    "a sketch of the {}.",
    "a embroidered {}.",
    "a pixelated photo of a {}.",
    "itap of the {}.",
    "a jpeg corrupted photo of the {}.",
    "a good photo of a {}.",
    "a plushie {}.",
    "a photo of the nice {}.",
    "a photo of the small {}.",
    "a photo of the weird {}.",
    "the cartoon {}.",
    "art of the {}.",
    "a drawing of the {}.",
    "a photo of the large {}.",
    "a black and white photo of a {}.",
    "the plushie {}.",
    "a dark photo of a {}.",
    "itap of a {}.",
    "graffiti of the {}.",
    "a toy {}.",
    "itap of my {}.",
    "a photo of a cool {}.",
    "a photo of a small {}.",
    "a tattoo of the {}.",
]


def normalize_for_clip(image: torch.Tensor) -> torch.Tensor:
    """Resize to 224 and apply CLIP mean/std. Input (B,C,H,W) or (C,H,W) in [0, 1]."""
    if image.dim() == 3:
        image = image.unsqueeze(0)
    image = F.interpolate(image, size=224, mode="bicubic", align_corners=False)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=image.device)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=image.device)
    return (image - mean.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)


def graph_tv_loss(
    edges: torch.Tensor,
    attr: torch.Tensor,
    eps: float = 1e-8,
    quat_sign_align: bool = False,
) -> torch.Tensor:
    """Isotropic graph total variation of a per-Gaussian attribute field.

    Mean over graph edges (i, j) of the unsquared L2 norm ||attr_i - attr_j||. Trailing
    attribute dims are flattened so the norm covers the full attribute vector.

    Args:
        edges: (2, E) long tensor of edge endpoints.
        attr: (N, ...) per-Gaussian attribute tensor.
        eps: under the sqrt, keeps the gradient finite at coincident endpoints.
        quat_sign_align: for (N, 4) quaternions, flip each edge's destination sign when
            the dot product is negative (q and -q are the same rotation).

    Returns:
        Scalar TV loss (mean per-edge norm; 0 when there are no edges).
    """
    if edges.numel() == 0 or attr.shape[0] == 0:
        return attr.new_zeros(())
    src, dst = edges[0], edges[1]
    a_src, a_dst = attr[src], attr[dst]
    if quat_sign_align:
        dot = (a_src * a_dst).sum(dim=-1, keepdim=True)
        a_dst = torch.where(dot < 0, -a_dst, a_dst)
    diff = (a_src - a_dst).reshape(edges.shape[1], -1)  # (E, D): flatten trailing dims
    edge_norms = torch.sqrt((diff * diff).sum(dim=-1) + eps)  # (E,) unsquared L2 per edge
    return edge_norms.mean()


class CLIPStyleLoss:
    """CLIP directional style loss: pushes render-minus-source CLIP features along the style direction."""

    def __init__(
        self,
        style_prompt: str | None = None,
        style_image_path: str | None = None,
        object_prompt: str = "accessory",
        num_crops: int = 32,
        crop_size: int = 128,
        direction_eps: float = 0.1,
        use_checkpoint: bool = False,
        device: torch.device | str = "cuda",
    ):
        if style_prompt is None and style_image_path is None:
            raise ValueError("Either style_prompt or style_image_path must be provided")

        self.device = torch.device(device)
        self.num_crops = num_crops
        self.crop_size = crop_size
        # Recompute the patch-crop ViT in backward to save VRAM.
        self.use_checkpoint = use_checkpoint
        # Soft-normalization scale; keeps the directional loss Jacobian bounded when render == anchor.
        self.direction_eps = direction_eps

        # Load CLIP model (using open_clip)
        clip_model, _, self._clip_preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32",
            pretrained="laion2b_s34b_b79k",
            device=self.device,
        )
        self.clip_model = cast(OpenClipModel, clip_model)
        self.tokenizer = cast(OpenClipTokenizer, open_clip.get_tokenizer("ViT-B-32"))
        self.clip_model.eval()
        for param in self.clip_model.parameters():
            param.requires_grad = False

        # Compute style direction
        self.style_direction = self._compute_style_direction(
            style_prompt, style_image_path, object_prompt
        )

        # `augment` is the per-crop reference; the hot path uses batched_random_perspective.
        self.cropper = transforms.Compose([transforms.RandomCrop(crop_size)])
        self.distortion_scale = 0.5
        self.patch_resize = 224
        self.augment = transforms.Compose(
            [
                transforms.RandomPerspective(fill=0, p=1, distortion_scale=self.distortion_scale),
                transforms.Resize(self.patch_resize),
            ]
        )

    @staticmethod
    def sample_perspective_endpoints(
        n: int, width: int, height: int, distortion_scale: float
    ) -> torch.Tensor:
        """Vectorized torchvision RandomPerspective.get_params for n crops (same randint bounds).

        Returns (n, 4, 2) int64 endpoints as [top-left, top-right, bottom-right, bottom-left].
        """
        half_w, half_h = width // 2, height // 2
        dx = int(distortion_scale * half_w)
        dy = int(distortion_scale * half_h)

        def r(lo: int, hi: int) -> torch.Tensor:  # randint in [lo, hi)
            return torch.randint(lo, hi, size=(n,))

        tl_x, tl_y = r(0, dx + 1), r(0, dy + 1)
        tr_x, tr_y = r(width - dx - 1, width), r(0, dy + 1)
        br_x, br_y = r(width - dx - 1, width), r(height - dy - 1, height)
        bl_x, bl_y = r(0, dx + 1), r(height - dy - 1, height)

        return torch.stack(
            [
                torch.stack([tl_x, tl_y], dim=-1),
                torch.stack([tr_x, tr_y], dim=-1),
                torch.stack([br_x, br_y], dim=-1),
                torch.stack([bl_x, bl_y], dim=-1),
            ],
            dim=1,
        )

    @staticmethod
    def perspective_coeffs(
        startpoints: torch.Tensor, endpoints: torch.Tensor
    ) -> torch.Tensor:
        """Batched form of torchvision _get_perspective_coeffs.

        startpoints (4, 2) shared across the batch; endpoints (n, 4, 2).
        Solves the same 8x8 system in float64 via lstsq, returning (n, 8) float32.
        """
        n = endpoints.shape[0]
        p1 = endpoints.to(torch.float64)                       # (n, 4, 2) transformed corners
        p2 = startpoints.to(torch.float64).unsqueeze(0).expand(n, 4, 2)

        zeros = torch.zeros(n, 4, dtype=torch.float64)
        ones = torch.ones(n, 4, dtype=torch.float64)
        p1x, p1y = p1[..., 0], p1[..., 1]
        p2x, p2y = p2[..., 0], p2[..., 1]

        # Even rows: [p1x, p1y, 1, 0, 0, 0, -p2x*p1x, -p2x*p1y]
        even = torch.stack([p1x, p1y, ones, zeros, zeros, zeros, -p2x * p1x, -p2x * p1y], dim=-1)
        # Odd rows:  [0, 0, 0, p1x, p1y, 1, -p2y*p1x, -p2y*p1y]
        odd = torch.stack([zeros, zeros, zeros, p1x, p1y, ones, -p2y * p1x, -p2y * p1y], dim=-1)

        a = torch.stack([even, odd], dim=2).reshape(n, 8, 8)   # interleave to rows 2i, 2i+1
        b = p2.reshape(n, 8)
        return torch.linalg.lstsq(a, b, driver="gels").solution.to(torch.float32)

    @staticmethod
    def perspective_grid(
        coeffs: torch.Tensor, ow: int, oh: int, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        """Batched form of torchvision _perspective_grid. coeffs (n, 8) -> (n, oh, ow, 2)."""
        n = coeffs.shape[0]
        coeffs = coeffs.to(device=device, dtype=dtype)
        theta1 = coeffs[:, :6].reshape(n, 2, 3)
        g_h = coeffs[:, 6:8]
        theta2 = torch.cat([g_h, torch.ones(n, 1, dtype=dtype, device=device)], dim=1)
        theta2 = theta2.unsqueeze(1).expand(n, 2, 3)

        d = 0.5
        base = torch.empty(1, oh, ow, 3, dtype=dtype, device=device)
        base[..., 0].copy_(torch.linspace(d, ow * 1.0 + d - 1.0, steps=ow, device=device))
        base[..., 1].copy_(
            torch.linspace(d, oh * 1.0 + d - 1.0, steps=oh, device=device).unsqueeze(-1)
        )
        base[..., 2].fill_(1)

        rescale = torch.tensor([0.5 * ow, 0.5 * oh], dtype=dtype, device=device)
        flat = base.view(1, oh * ow, 3).expand(n, oh * ow, 3)
        out1 = flat.bmm(theta1.transpose(1, 2) / rescale)
        out2 = flat.bmm(theta2.transpose(1, 2))
        return (out1 / out2 - 1.0).view(n, oh, ow, 2)

    def batched_random_perspective(self, batch: torch.Tensor) -> torch.Tensor:
        """RandomPerspective(fill=0, p=1) with an independent warp per item, in one grid_sample.

        A ones-channel is carried through grid_sample and multiplied back in, matching
        torchvision's fill=0 behavior at partially out-of-bounds samples.
        """
        n, _, h, w = batch.shape
        endpoints = self.sample_perspective_endpoints(n, w, h, self.distortion_scale)
        startpoints = torch.tensor(
            [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=torch.int64
        )
        coeffs = self.perspective_coeffs(startpoints, endpoints)
        grid = self.perspective_grid(coeffs, w, h, batch.dtype, batch.device)

        mask = torch.ones(n, 1, h, w, dtype=batch.dtype, device=batch.device)
        out = F.grid_sample(
            torch.cat([batch, mask], dim=1),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        return out[:, :-1] * out[:, -1:]

    def _compute_style_direction(
        self,
        style_prompt: str | None,
        style_image_path: str | None,
        object_prompt: str,
    ) -> torch.Tensor:
        """Compute normalized style direction in CLIP space."""
        with torch.no_grad():
            if style_image_path is not None:
                from PIL import Image
                from torchvision import transforms as T

                img = Image.open(style_image_path).convert("RGB")
                img_tensor = T.ToTensor()(img)[:3].unsqueeze(0).to(self.device)
                style_features = self.clip_model.encode_image(normalize_for_clip(img_tensor))
                style_features = style_features / style_features.norm(dim=-1, keepdim=True)
            else:
                template_text = [t.format(style_prompt) for t in IMAGENET_TEMPLATES]
                tokens = self.tokenizer(template_text).to(self.device)
                style_features = self.clip_model.encode_text(tokens).detach()
                style_features = style_features.mean(dim=0, keepdim=True)
                style_features = style_features / style_features.norm(dim=-1, keepdim=True)

            # Object baseline
            template_source = [t.format(object_prompt) for t in IMAGENET_TEMPLATES]
            tokens_source = self.tokenizer(template_source).to(self.device)
            text_source = self.clip_model.encode_text(tokens_source).detach()
            text_source = text_source.mean(dim=0, keepdim=True)
            text_source = text_source / text_source.norm(dim=-1, keepdim=True)

            direction = style_features - text_source
            direction = direction / direction.norm(dim=-1, keepdim=True)
        return direction

    def compute_source_features(self, image_chw: torch.Tensor) -> torch.Tensor:
        """Normalized CLIP features of a (C, H, W) source render in [0, 1]."""
        with torch.no_grad():
            features = self.clip_model.encode_image(normalize_for_clip(image_chw.unsqueeze(0)))
            features = features / features.norm(dim=-1, keepdim=True)
        return features

    def direction_loss(
        self, rendered_chw: torch.Tensor, source_clip_features: torch.Tensor
    ) -> torch.Tensor:
        """Full-image CLIP directional loss for a (C, H, W) render in [0, 1]."""
        render_features = self.clip_model.encode_image(
            normalize_for_clip(rendered_chw.unsqueeze(0))
        )
        render_features = render_features / render_features.norm(dim=-1, keepdim=True)

        img_direction = render_features - source_clip_features
        return self._direction_loss_term(img_direction, self.style_direction).mean()


    def _soft_normalize(self, d: torch.Tensor) -> torch.Tensor:
        """d / sqrt(||d||^2 + eps^2): standard normalization with a finite Jacobian at d = 0."""
        norm_sq = (d * d).sum(dim=-1, keepdim=True)
        return d / torch.sqrt(norm_sq + self.direction_eps ** 2)

    def _direction_loss_term(
        self, d_img: torch.Tensor, d_style: torch.Tensor
    ) -> torch.Tensor:
        """1 - <soft_normalize(d_img), d_style>; d_style is already unit-norm."""
        d_hat = self._soft_normalize(d_img)
        # d_style may be (1, D) or (B, D); broadcast over the batch.
        return 1.0 - (d_hat * d_style).sum(dim=-1)

    def _make_crops(
        self, rendered_chw: torch.Tensor, crop_positions: "torch.Tensor | None"
    ) -> torch.Tensor:
        """num_crops perspective-augmented crops, resized for CLIP.

        crop_positions None: uniform RandomCrop over the frame. Otherwise (K, 2) (top, left)
        origins are sampled uniformly from the given set.
        """
        x = rendered_chw.unsqueeze(0)  # (1, C, H, W)
        if crop_positions is None or crop_positions.numel() == 0:
            crops = [self.cropper(x) for _ in range(self.num_crops)]
        else:
            k = int(crop_positions.shape[0])
            idx = torch.randint(0, k, (self.num_crops,)).tolist()
            c = self.crop_size
            crops = [
                x[:, :, int(crop_positions[j, 0]) : int(crop_positions[j, 0]) + c,
                  int(crop_positions[j, 1]) : int(crop_positions[j, 1]) + c]
                for j in idx
            ]
        batch = torch.cat(crops, dim=0)
        warped = self.batched_random_perspective(batch)
        return F.interpolate(
            warped, size=self.patch_resize, mode="bilinear", align_corners=False, antialias=False
        )

    def patch_loss(
        self,
        rendered_chw: torch.Tensor,
        source_clip_features: torch.Tensor,
        crop_positions: "torch.Tensor | None" = None,
    ) -> torch.Tensor:
        """Patch-based CLIP directional loss over random perspective-augmented crops.

        crop_positions: optional (K, 2) long tensor of (top, left) crop origins to sample from.
        """
        img_proc = self._make_crops(rendered_chw, crop_positions)

        if self.use_checkpoint:
            image_features = checkpoint(
                lambda x: self.clip_model.encode_image(normalize_for_clip(x)),
                img_proc,
                use_reentrant=False,
            )
        else:
            image_features = self.clip_model.encode_image(normalize_for_clip(img_proc))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        img_direction = image_features - source_clip_features
        return self._direction_loss_term(img_direction, self.style_direction).mean()

    def patch_loss_multi(
        self,
        rendered_chws: "Sequence[torch.Tensor]",
        source_clip_features: "Sequence[torch.Tensor]",
        crop_positions: "Sequence[torch.Tensor | None]",
    ) -> list[torch.Tensor]:
        """patch_loss for several views using one batched CLIP encode."""
        crops = [self._make_crops(r, cp) for r, cp in zip(rendered_chws, crop_positions)]
        sizes = [int(c.shape[0]) for c in crops]
        batch = torch.cat(crops, dim=0)

        if self.use_checkpoint:
            feats = checkpoint(
                lambda x: self.clip_model.encode_image(normalize_for_clip(x)),
                batch,
                use_reentrant=False,
            )
        else:
            feats = self.clip_model.encode_image(normalize_for_clip(batch))
        feats = feats / feats.norm(dim=-1, keepdim=True)

        return [
            self._direction_loss_term(f - anchor, self.style_direction).mean()
            for f, anchor in zip(feats.split(sizes), source_clip_features)
        ]


