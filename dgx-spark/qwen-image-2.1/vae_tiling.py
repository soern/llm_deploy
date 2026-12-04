"""Seam-reducing tiled decode for AutoencoderKLQwenImage21 (diffusers #14928, #15083).

Stock `tiled_decode` decodes each 16-latent tile with the 3D convs zero-padded
at the tile border, so every internal border is decoded wrong, and the 4-latent
overlap it blends over is smaller than the decoder's receptive field - hence
the stripes. This replacement decodes each tile with extra *context* latents
around it (clamped to the image), crops the context off, then blends the
(correct) overlaps exactly as upstream does. Tiles are also spread evenly so
the last row/column is never a thin sliver.

No import of torch/diffusers at module level: importing this is free.
Installed per VAE instance (monkeypatch); diffusers itself is not modified.
"""

import inspect
import math
from typing import Optional

TILE_PX_DEFAULT = 512
STRIDE_PX_DEFAULT = 384
CONTEXT_LATENTS_DEFAULT = 4
_REQUIRED_ATTRS = (
    "tiled_decode", "blend_v", "blend_h", "clear_cache", "post_quant_conv", "decoder",
    "spatial_compression_ratio", "tile_sample_min_height", "tile_sample_min_width",
    "tile_sample_stride_height", "tile_sample_stride_width", "config", "use_tiling",
)


def validate_params(tile_px: int, stride_px: int, context_latents: int, compression: int = 16) -> None:
    """Raise ValueError on an unusable combination."""
    if tile_px <= 0 or tile_px % compression:
        raise ValueError(f"VAE_TILE_PX={tile_px} must be a positive multiple of {compression}")
    if stride_px <= 0 or stride_px % compression:
        raise ValueError(f"VAE_TILE_STRIDE_PX={stride_px} must be a positive multiple of {compression}")
    if stride_px >= tile_px:
        raise ValueError(f"VAE_TILE_STRIDE_PX={stride_px} must be < VAE_TILE_PX={tile_px}")
    if context_latents < 0:
        raise ValueError(f"VAE_TILE_CONTEXT_LATENTS={context_latents} must be >= 0")


def padded_tile_px(tile_px: int, context_latents: int, compression: int = 16) -> int:
    """Worst-case edge (px) of one decoded region, context included."""
    return tile_px + 2 * context_latents * compression


def tile_starts(size: int, tile: int, stride: int) -> list[int]:
    """Start offsets (latent units) covering [0, size) with tiles of `tile`,
    spaced as close to `stride` as possible but spread EVENLY (the last tile
    ends exactly at `size`, no sliver). One tile if size <= tile."""
    if size <= tile:
        return [0]
    n = math.ceil((size - tile) / stride) + 1
    last = size - tile
    return [round(i * last / (n - 1)) for i in range(n)]


def check_vae_supported(vae) -> Optional[str]:
    """None if `vae` looks like the diffusers QwenImage21 VAE this patch was
    written against, else a human-readable reason."""
    missing = [a for a in _REQUIRED_ATTRS if not hasattr(vae, a)]
    if missing:
        return f"missing attributes {missing}"
    try:
        params = list(inspect.signature(vae.tiled_decode).parameters)
    except (TypeError, ValueError) as exc:
        return f"cannot inspect tiled_decode: {exc}"
    if params[:2] != ["z", "return_dict"]:
        return f"unexpected tiled_decode signature {params}"
    if not hasattr(vae.config, "patch_size"):
        return "config has no patch_size"
    return None


def make_context_tiled_decode(vae, tile_px: int, stride_px: int, context_latents: int):
    """Return a `tiled_decode(z, return_dict=True)` for `vae` (closure over the
    instance; reads sizes from the arguments, not from vae.tile_* attributes)."""
    from diffusers.models.autoencoders.vae import DecoderOutput
    import torch

    comp = int(vae.spatial_compression_ratio)
    validate_params(tile_px, stride_px, context_latents, comp)
    tile_lat = tile_px // comp
    stride_lat = stride_px // comp

    def tiled_decode(z, return_dict: bool = True):
        _, _, num_frames, height, width = z.shape
        patch = vae.config.patch_size
        # decoder output pixels per latent (decoder emits patchified pixels)
        scale = comp // patch if patch is not None else comp
        sample_height, sample_width = height * scale, width * scale

        ys = tile_starts(height, tile_lat, stride_lat)
        xs = tile_starts(width, tile_lat, stride_lat)

        def decode_tile(y, x):
            y1, x1 = min(y + tile_lat, height), min(x + tile_lat, width)
            cy0, cy1 = max(0, y - context_latents), min(height, y1 + context_latents)
            cx0, cx1 = max(0, x - context_latents), min(width, x1 + context_latents)
            vae.clear_cache()
            time = []
            for k in range(num_frames):
                vae._conv_idx = [0]
                tile = z[:, :, k : k + 1, cy0:cy1, cx0:cx1]
                tile = vae.post_quant_conv(tile)
                decoded = vae.decoder(
                    tile, feat_cache=vae._feat_map, feat_idx=vae._conv_idx, first_chunk=(k == 0)
                )
                time.append(decoded)
            out = torch.cat(time, dim=2)
            # drop the context: keep exactly the (y..y1, x..x1) latent region
            oy, ox = (y - cy0) * scale, (x - cx0) * scale
            return out[:, :, :, oy : oy + (y1 - y) * scale, ox : ox + (x1 - x) * scale]

        rows = []
        for y in ys:
            rows.append([decode_tile(y, x) for x in xs])
        vae.clear_cache()

        result_rows = []
        for i, row in enumerate(rows):
            result_row = []
            for j, tile in enumerate(row):
                # blend over the overlap actually used with the previous tile
                if i > 0:
                    tile = vae.blend_v(rows[i - 1][j], tile, (ys[i - 1] + tile_lat - ys[i]) * scale)
                if j > 0:
                    tile = vae.blend_h(row[j - 1], tile, (xs[j - 1] + tile_lat - xs[j]) * scale)
                # keep the non-overlapped part up to the next tile's start
                h_keep = (ys[i + 1] - ys[i]) * scale if i + 1 < len(ys) else tile.shape[-2]
                w_keep = (xs[j + 1] - xs[j]) * scale if j + 1 < len(xs) else tile.shape[-1]
                result_row.append(tile[:, :, :, :h_keep, :w_keep])
            result_rows.append(torch.cat(result_row, dim=-1))
        dec = torch.cat(result_rows, dim=3)[:, :, :, :sample_height, :sample_width]

        if patch is not None:
            from diffusers.models.autoencoders.autoencoder_kl_qwenimage21 import _unpatchify

            dec = _unpatchify(dec, patch_size=patch)

        dec = torch.clamp(dec, min=-1.0, max=1.0)

        if not return_dict:
            return (dec,)
        return DecoderOutput(sample=dec)

    return tiled_decode


def install_context_tiling(vae, tile_px: int, stride_px: int, context_latents: int) -> Optional[str]:
    """Patch `vae.tiled_decode` on the instance and set its tile attributes.
    Returns None on success, or the reason it was NOT installed (stock kept)."""
    reason = check_vae_supported(vae)
    if reason:
        return reason
    try:
        fn = make_context_tiled_decode(vae, tile_px, stride_px, context_latents)
        from diffusers.models.autoencoders.autoencoder_kl_qwenimage21 import _unpatchify  # noqa: F401
    except Exception as exc:  # ValueError from validation or ImportError
        return f"{type(exc).__name__}: {exc}"
    vae.tile_sample_min_height = vae.tile_sample_min_width = tile_px
    vae.tile_sample_stride_height = vae.tile_sample_stride_width = stride_px
    vae.tiled_decode = fn
    return None
