"""ComfyUI custom nodes for MiniMax H3 masked AV continuation and chaining.

Exposes:
- MiniMaxPrefixCacheConfig: Select continuation mode and a visible-video context length.
- MiniMaxPrefixCacheApplier: Builds native AV masks or Safe Native fallback conditioning.
- MiniMaxTrimPrefixLatent: Automatically trims leading overlap frames from generated clips (AV unified).
- MiniMaxLongVideoStitcher: Smoothly stitches video and audio latents between clips in unified LATENT space.
- MiniMaxCacheMonitor: Real-time diagnostics for VRAM, memory footprint, and session progress.
"""

import os
import json
import logging
from typing import Dict, Any, Tuple, Optional
import torch

try:
    from safetensors import safe_open
    from safetensors.torch import load_file as st_load, save_file as st_save
except ImportError:
    try:
        import safetensors.torch
        st_load = safetensors.torch.load_file
        st_save = safetensors.torch.save_file
    except ImportError:
        st_load = None
        st_save = None

logger = logging.getLogger("minimax_prefix_stream")

try:
    from .engine.continuation_state import encode_state, decode_state, prepare_identity_references, ANCHOR_KEY
    from .engine.cache_manager import (
        KVCacheConfig,
        PrefixKVCacheManager,
        pixel_frames_to_latent_steps,
        latent_steps_to_pixel_frames,
    )
    from .pipeline.long_video_director import LongVideoSession
    from .pipeline.disk_stream import MiniMaxDiskVideoStreamNode
    from .pipeline.native_masked_av import apply_native_masked_av, latent_boundaries
    from .pipeline.context_noise import encode_noisy_prefix
    from .pipeline.seam_protector import (
        audio_equal_power_crossfade,
        latent_soft_blend,
        stitch_video_latents,
        stitch_audio_latents,
        trim_prefix_frames,
        trim_audio_latents,
        trim_audio_waveform,
        stitch_video_images,
        stitch_audio_waveforms,
        trim_images_and_audio,
        estimate_luminance_gain,
        apply_luminance_gain_fade,
        _standardize_image_tensor,
        _standardize_audio_dict,
    )
    from .engine.clip_bin_manager import (
        save_clip_asset,
        load_clip_asset,
        get_project_dir,
        list_projects,
        load_project_index,
        get_clips_for_selection,
        format_clip_label,
        pil_to_tensor,
        create_placeholder_card,
    )
    from .engine.timeline_session_manager import (
        get_or_create_timeline_session,
        slice_video_and_audio,
        render_timeline_indicator_image,
        get_input_video_files,
        resolve_video_path,
        standardize_audio_dict,
    )
except (ImportError, ValueError):
    from engine.continuation_state import encode_state, decode_state, prepare_identity_references, ANCHOR_KEY
    from engine.cache_manager import (
        KVCacheConfig,
        PrefixKVCacheManager,
        pixel_frames_to_latent_steps,
        latent_steps_to_pixel_frames,
    )
    from pipeline.long_video_director import LongVideoSession
    from pipeline.disk_stream import MiniMaxDiskVideoStreamNode
    from pipeline.native_masked_av import apply_native_masked_av, latent_boundaries
    from pipeline.context_noise import encode_noisy_prefix
    from pipeline.seam_protector import (
        audio_equal_power_crossfade,
        latent_soft_blend,
        stitch_video_latents,
        stitch_audio_latents,
        trim_prefix_frames,
        trim_audio_latents,
        trim_audio_waveform,
        stitch_video_images,
        stitch_audio_waveforms,
        trim_images_and_audio,
        estimate_luminance_gain,
        apply_luminance_gain_fade,
        _standardize_image_tensor,
        _standardize_audio_dict,
    )
    from engine.clip_bin_manager import (
        save_clip_asset,
        load_clip_asset,
        get_project_dir,
        list_projects,
        load_project_index,
        get_clips_for_selection,
        format_clip_label,
        pil_to_tensor,
        create_placeholder_card,
    )
    from engine.timeline_session_manager import (
        get_or_create_timeline_session,
        slice_video_and_audio,
        render_timeline_indicator_image,
        get_input_video_files,
        resolve_video_path,
        standardize_audio_dict,
    )


class AnyType(str):
    """Wildcard type for ComfyUI input slots to accept multiple types (STRING, VHS_FILENAMES, etc.)."""
    def __ne__(self, __value: object) -> bool:
        return False

    def __eq__(self, __value: object) -> bool:
        return True


any_type = AnyType("*")


class MiniMaxPrefixCacheConfigNode:
    """Configures the user-facing continuation mode and video context length."""

    @classmethod
    def INPUT_TYPES(cls):

        return {
            "required": {
                "cache_mode": ([
                    "Native Masked AV (Recommended)",
                    "Safe Native (Fallback)"
                ], {
                    "default": "Native Masked AV (Recommended)",
                    "tooltip": "Native Masked AV copies the previous segment's AV latent directly to the start of the target and protects video/audio separately with ComfyUI's native denoise masks; Safe Native is a compatibility fallback for short clips or older workflows."
                }),
                "continuation_frames": (["39", "5", "22", "56", "73", "90", "107", "124", "141", "158", "175", "192"], {
                    "default": "39",
                    "tooltip": "Recommended default is 39 frames: 1.625 s / 65 audio ticks, exact audio-video duration alignment. 5 frames is only about 0.208 s / 8 ticks; the audio context is very short and must be rounded, so audio continuity may be unstable. The prefix is copied on H3's 17k+5 frame grid."
                }),
            },
            "optional": {
                "audio_tail_carryover": ([
                    "Match Video Handover",
                    "Full Previous Tail"
                ], {
                    "default": "Match Video Handover",
                    "tooltip": "Match Video Handover cuts the audio at the video handover position; Full Previous Tail also keeps the tail audio that the video discards, which may make the audio and video handover positions differ."
                }),
                "audio_feather_ticks": ("INT", {
                    "default": 0, "min": 0, "max": 16, "step": 1,
                    "tooltip": "Masked Prefix mode only: number of ticks at the end of the audio prefix that may be regenerated. 0 = fully protected; above 0 releases part of the audio and may change the handover sound. Forced to 0 when reference_noise is on."
                }),
                "video_context_denoise": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Experimental: 0 fully freezes the video prefix; above 0 uses a native soft mask that lets the history context be corrected. Compare 0/0.03/0.06; it may reduce history mottling but may also break seams and motion consistency, and has not been validated for H3 quality."
                }),
                "reference_noise": ("BOOLEAN", {
                    "default": False, "label_on": "On", "label_off": "Off",
                    "tooltip": "Reference-frame gradient noise: every level ramps smoothly from 0.4 down to 0 at the last frame. The difference between the noisy and clean VAE encodes is applied to the original latent, avoiding the extra encoding bias of direct replacement. Inherited audio gets no noise. Requires the video vae and the previous segment's full latent; Native Masked AV only."
                }),
                "audio_continuation_mode": (["Masked Prefix", "Native Audio Guide"], {
                    "default": "Masked Prefix",
                    "tooltip": "Masked Prefix freezes the target audio prefix; Native Audio Guide inherits the previous segment's sound through H3's native audio guidance condition, generates the target audio normally, and uses no audio freezing or feather. Experimental; verify by ear."
                }),
            }
        }

    RETURN_TYPES = ("MINIMAX_CACHE_CONFIG",)
    RETURN_NAMES = ("cache_config",)
    FUNCTION = "create_config"
    CATEGORY = "MiniMaxH3/PrefixStream"

    def create_config(
        self,
        cache_mode: str = "Native Masked AV (Recommended)",
        continuation_frames: Any = "39",
        audio_tail_carryover: str = "Match Video Handover",
        audio_feather_ticks: int = 0,
        video_context_denoise: float = 0.0,
        reference_noise: bool = False,
        audio_continuation_mode: str = "Masked Prefix",
        **kwargs
    ) -> Tuple[KVCacheConfig]:
        # Accept a saved legacy rolling_frames value if an old workflow sends it.
        actual_rolling = kwargs.get("rolling_frames", continuation_frames)
        try:
            r_frames = int(actual_rolling)
        except (ValueError, TypeError):
            r_frames = 39

        config = KVCacheConfig(
            cache_mode=cache_mode,
            rolling_frames=r_frames,
            audio_tail_carryover=audio_tail_carryover,
            audio_feather_ticks=int(audio_feather_ticks),
            video_context_denoise=float(video_context_denoise),
            reference_noise=bool(reference_noise),
            audio_continuation_mode=audio_continuation_mode,
        )
        return (config,)



def _unpack_latent(latent_dict: Optional[Dict[str, Any]]) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Unpacks video and audio tensors from an H3 latent dict, handling NestedTensor."""
    if latent_dict is None:
        return None, None
    samples = latent_dict.get("samples")
    if samples is None:
        return None, None
    if isinstance(samples, torch.Tensor) and not samples.is_nested:
        return samples, None
    if hasattr(samples, "unbind"):
        parts = list(samples.unbind())
        v = parts[0]
        a = parts[1] if len(parts) > 1 else None
    elif hasattr(samples, "tensors"):
        parts = samples.tensors
        v = parts[0]
        a = parts[1] if len(parts) > 1 else None
    elif isinstance(samples, (tuple, list)):
        v = samples[0]
        a = samples[1] if len(samples) > 1 else None
    elif isinstance(samples, torch.Tensor):
        v = samples
        a = None
    else:
        return None, None
    if v is not None and v.ndim == 4:
        v = v.unsqueeze(0)
    if a is not None and a.ndim == 3:
        a = a.unsqueeze(0)
    return v, a


def pack_av_latent(
    video: torch.Tensor,
    audio: Optional[torch.Tensor] = None,
    original_dict: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Packs video and audio tensors back into an H3 latent dict matching ComfyUI conventions."""
    out = dict(original_dict) if original_dict is not None else {}
    if audio is None:
        out["samples"] = video
        return out

    try:
        import comfy.nested_tensor
        out["samples"] = comfy.nested_tensor.NestedTensor([video, audio])
    except (ImportError, AttributeError):
        out["samples"] = (video, audio)
    return out


def _pack_nested_streams(video: torch.Tensor, audio: torch.Tensor):
    """Pack two H3 streams without importing ComfyUI during standalone tests."""
    try:
        import comfy.nested_tensor
        return comfy.nested_tensor.NestedTensor((video, audio))
    except (ImportError, AttributeError):
        return (video, audio)


def _drop_head_keyframes(conditioning: Any, protected_frames: int):
    """Remove native keyframes that collide with the hard-protected masked head."""
    if not conditioning:
        return conditioning
    out = []
    for item in conditioning:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            out.append(item)
            continue
        embedding, extra = item
        updated = dict(extra)
        prior = updated.get("minimax_keyframes") or []
        updated["minimax_keyframes"] = [
            dict(kf) for kf in prior
            if float(kf.get("resolved_frame_index", 0)) >= float(protected_frames)
        ]
        out.append([embedding, updated])
    return out


def _require_native_masked_av_support() -> None:
    """Probe for ComfyUI's native MiniMax H3 per-stream mask implementation."""
    import inspect
    try:
        import comfy.model_base as model_base
        import comfy.ldm.minimax.model as h3_model
    except Exception as exc:
        raise RuntimeError(
            "Native Masked AV requires a current ComfyUI build with MiniMax H3 AV-mask support (PR #15375)."
        ) from exc

    base_cls = getattr(model_base, "MiniMaxH3", None)
    model_cls = getattr(h3_model, "MiniMaxH3Model", None)
    forward = getattr(model_cls, "forward", None) if model_cls is not None else None
    inner = getattr(model_cls, "_forward", None) if model_cls is not None else None
    scale = base_cls.__dict__.get("scale_latent_inpaint") if base_cls is not None else None
    extra_conds = getattr(base_cls, "extra_conds", None) if base_cls is not None else None

    def has_params(fn, *names):
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        return all(name in params for name in names)

    def code_names(fn):
        import types
        found = set()
        def walk(code):
            if not isinstance(code, types.CodeType):
                return
            found.update(code.co_names)
            found.update(value for value in code.co_consts if isinstance(value, str))
            for value in code.co_consts:
                if isinstance(value, types.CodeType):
                    walk(value)
        walk(getattr(fn, "__code__", None))
        return found

    extra_names = code_names(extra_conds) if callable(extra_conds) else set()

    available = all((
        base_cls is not None,
        callable(getattr(h3_model, "mask_row_values", None)),
        callable(forward) and has_params(forward, "denoise_mask", "audio_denoise_mask"),
        callable(inner) and has_params(inner, "denoise_mask", "audio_denoise_mask"),
        callable(base_cls.__dict__.get("_token_grid_masks")) if base_cls is not None else False,
        callable(base_cls.__dict__.get("_denoise_mask_conds")) if base_cls is not None else False,
        callable(scale) and has_params(scale, "x", "denoise_mask"),
        callable(extra_conds) and "denoise_mask" in extra_names and "_denoise_mask_conds" in extra_names,
    ))
    if not available:
        raise RuntimeError(
            "Native Masked AV requires a current ComfyUI build with MiniMax H3 AV-mask support from PR #15375. "
            "Update ComfyUI, restart it completely, and reload the workflow."
        )


class MiniMaxPrefixCacheApplierNode:
    """Builds Native Masked AV sampling input or Safe Native fallback conditioning."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
            },
            "optional": {
                "cache_config": ("MINIMAX_CACHE_CONFIG",),
                "context_latent": ("LATENT", {"tooltip": "Full H3 audio-video LATENT of the previous segment. Leave empty for the first segment."}),
                "target_latent": ("LATENT", {"tooltip": "Target LATENT from MiniMaxH3ReferenceToVideo; Native Masked AV outputs a sampling latent with separate audio and video noise_masks."}),
                "identity_latent": ("LATENT", {"tooltip": "Optional fixed character/appearance reference: the original reference image encoded by the H3 VAE, or the first segment's full latent (first frame only). Used as an independent reference when continuing; does not overwrite the motion prefix."}),
                "continuation_model": ("MODEL", {"tooltip": "Optional; used only for continuation segments that have a context_latent. Can take a model with a correction LoRA loaded via a native LoRA node; the first segment still uses model. Never downloads or loads a LoRA automatically."}),
                "vae": ("VAE", {"tooltip": "Needed only when reference_noise is on; connect the native H3 video VAE. Unused when noise is off."}),
            }
        }

    RETURN_TYPES = ("MODEL", "CONDITIONING", "MINIMAX_SESSION", "LATENT")
    RETURN_NAMES = ("model", "conditioning", "session", "masked_latent")
    FUNCTION = "apply_cache"
    CATEGORY = "MiniMaxH3/PrefixStream"

    def apply_cache(
        self,
        model: Any,
        conditioning: Any,
        cache_config: Optional[KVCacheConfig] = None,
        context_latent: Optional[Dict[str, Any]] = None,
        target_latent: Optional[Dict[str, Any]] = None,
        identity_latent: Optional[Dict[str, Any]] = None,
        continuation_model: Optional[Any] = None,
        vae: Optional[Any] = None,
    ) -> Tuple[Any, Any, LongVideoSession, Optional[Dict[str, Any]]]:
        cfg = cache_config or KVCacheConfig()
        sess = LongVideoSession(cfg)
        ctx_target = context_latent
        if cfg.reference_noise and ctx_target is not None:
            if not cfg.is_native_masked_av_mode():
                raise ValueError("Reference-frame noise requires Native Masked AV mode")
            if vae is None:
                raise ValueError("With reference_noise on, connect the H3 video VAE to the Applier's vae input")
            if int(ctx_target.get("minimax_video_start_step", 0)) != 0:
                raise ValueError("Reference-frame noise needs the previous segment's full latent; use the sampler's full output, not the trimmed latent")
        if ctx_target is not None and continuation_model is not None:
            model = continuation_model

        # Unpack video and audio from latents (supports ComfyUI NestedTensor from H3ContinuousLoadLatent)
        v_ctx, a_ctx_from_latent = _unpack_latent(ctx_target)
        a_ctx = a_ctx_from_latent
        anchor = None
        if identity_latent is not None:
            anchor = identity_latent.get(ANCHOR_KEY)
            if anchor is None:
                anchor, _ = _unpack_latent(identity_latent)
            if anchor is None or anchor.ndim != 5:
                raise ValueError("identity_latent requires an H3 video latent [B, C, T, H, W]")
            anchor = anchor[:, :, :1].clone()
        conditioning, reference_state = prepare_identity_references(conditioning, ctx_target, anchor)
        if target_latent is not None:
            target_latent = dict(target_latent)
            target_latent.pop(ANCHOR_KEY, None)
            target_latent["minimax_video_start_step"] = 0
            target_latent["minimax_audio_start_tick"] = 0
            target_latent.update(reference_state)

        def safe_native_result(reason: Optional[Exception] = None):
            """Run the compatibility path when a native AV mask cannot be built."""
            if reason is not None:
                logger.warning(
                    "[Native Masked AV] %s Falling back to Safe Native for this clip; "
                    "use at least 5 source frames and a target longer than 5 frames to enable native masks.",
                    reason,
                )
            patched_model, out_cond = sess.prepare_next_clip(
                model_patcher=model,
                conditioning=conditioning,
                previous_video_latent=v_ctx,
                previous_audio_latent=a_ctx,
                anchor_video_latent=None,
                source_start_step=int(ctx_target.get("minimax_video_start_step", 0)) if ctx_target else 0,
            )
            return (patched_model, out_cond, sess, target_latent)

        if cfg.is_native_masked_av_mode():
            if ctx_target is None:
                sess.last_rolling_steps = 0
                sess.last_rolling_frames = 0
                sess.is_current_clip_trimmed = False
                logger.info("[Native Masked AV] Initial clip: target latent passes through without a protected prefix.")
                return (model, conditioning, sess, target_latent)
            if target_latent is None:
                raise ValueError(
                    "Native Masked AV mode requires target_latent from MiniMaxH3ReferenceToVideo. "
                    "Connect the applier's masked_latent output to the sampler latent input."
                )
            if v_ctx is None or a_ctx_from_latent is None:
                raise ValueError("Native Masked AV requires a previous latent containing both video and audio streams")
            target_video, target_audio = _unpack_latent(target_latent)
            if target_video is None or target_audio is None:
                raise ValueError("Native Masked AV requires a target latent containing both video and audio streams")
            logger.info(
                "[Native Masked AV] Source %d video steps/%d frames, target %d video steps/%d frames.",
                v_ctx.shape[2], latent_steps_to_pixel_frames(v_ctx.shape[2]),
                target_video.shape[2], latent_steps_to_pixel_frames(target_video.shape[2]),
            )
            _require_native_masked_av_support()
            sess.is_current_clip_trimmed = False
            try:
                out_v, out_a, video_mask, audio_mask, plan = apply_native_masked_av(
                    target_video=target_video,
                    target_audio=target_audio,
                    source_video=v_ctx,
                    source_audio=a_ctx_from_latent,
                    context_frames=cfg.rolling_frames,
                    audio_tail_carryover=cfg.audio_tail_carryover,
                    audio_feather_ticks=0 if cfg.reference_noise else cfg.audio_feather_ticks,
                    source_start_step=int(ctx_target.get("minimax_video_start_step", 0)),
                    source_audio_start_tick=int(ctx_target.get("minimax_audio_start_tick", 0)),
                    video_context_denoise=cfg.video_context_denoise,
                )
            except ValueError as exc:
                if cfg.reference_noise:
                    raise
                geometry_errors = (
                    "at least 5 source frames",
                    "consume the whole target",
                    "has no phase-aligned",
                )
                if any(text in str(exc) for text in geometry_errors):
                    return safe_native_result(exc)
                raise
            if cfg.reference_noise:
                prefix = encode_noisy_prefix(vae, v_ctx, plan)
                out_v[:, :, :plan["context_steps"]] = prefix.to(out_v)
                logger.info("Reference noise: %d frames, cosine 0.4 to final pixel frame 0, paired-encode delta; inherited audio unchanged.",
                            plan["actual_context_frames"])
            out_cond = _drop_head_keyframes(conditioning, int(plan["actual_context_frames"]))
            if cfg.audio_continuation_mode == "Native Audio Guide":
                # Use the same native condition consumed by MiniMaxH3AddGuide.
                # Freeze only video: audio rows keep their stream timestep.
                guide = a_ctx_from_latent[..., plan["audio_start_tick"]:plan["audio_end_tick"]].clone()
                out_a = target_audio.clone()
                audio_mask = torch.ones_like(audio_mask)
                guided = []
                for embedding, extra in out_cond:
                    updated = dict(extra)
                    updated["minimax_keyframes"] = list(updated.get("minimax_keyframes") or []) + [
                        {"resolved_frame_index": 0, "audio_latent": guide}
                    ]
                    guided.append([embedding, updated])
                out_cond = guided
                logger.info("[Native Audio Guide] Conditioning on %d inherited audio ticks; target audio is generated normally.",
                            plan["audio_steps"])
            masked_latent = pack_av_latent(out_v, out_a, target_latent)
            masked_latent["noise_mask"] = _pack_nested_streams(video_mask, audio_mask)
            masked_latent["minimax_prefix_frames"] = int(plan["actual_context_frames"])
            sess.last_rolling_steps = int(plan["context_steps"])
            sess.last_rolling_frames = int(plan["actual_context_frames"])
            logger.info(
                "[Native Masked AV] Protected %d video frames; audio context %d ticks (%s); source latent %d:%d.",
                sess.last_rolling_frames,
                plan["audio_steps"],
                cfg.audio_continuation_mode,
                plan["start_t"],
                plan["end_t"],
            )
            return (model, out_cond, sess, masked_latent)

        # Safe Native fallback: inject grid-aligned keyframe conditioning only.
        return safe_native_result()


class MiniMaxTrimPrefixLatentNode:
    """Automatically trims redundant prefix overlap frames from video and audio.
    
    SUPPORTED MODES:
    1. Pixel & Waveform Space (RECOMMENDED): Connect decoded 'images' and 'audio'.
       Trims decoded frames without another VAE encode/decode pass.
    2. Latent Space: Connect 'latent'. Trims raw latent steps.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "trim_frames": ("INT", {
                    "default": 0, "min": 0, "max": 124, "step": 1,
                    "tooltip": "Number of leading overlap frames to trim (e.g. 22). If set to 0 and a session/config is connected, it is detected automatically"
                }),
            },
            "optional": {
                "images": ("IMAGE", {"tooltip": "[Strongly recommended] Fully decoded frames. Trims in pixel space, completely avoiding VAE flicker and color shifts!"}),
                "audio": ("AUDIO", {"tooltip": "[Strongly recommended] Decoded audio. Sample-accurate millisecond trimming keeps audio and video in sync"}),
                "latent": ("LATENT", {"tooltip": "Raw sampled latent (optional; no need to trim the latent if images/audio are connected)"}),
                "session": ("MINIMAX_SESSION",),
                "cache_config": ("MINIMAX_CACHE_CONFIG",),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0}),
                "match_tail": ("BOOLEAN", {"default": True, "tooltip": "Strict tail duration alignment: removes the accumulated ~8 ms grid-rounding error between H3's 40Hz audio and 24fps video"}),
                "video_latent": ("LATENT",),  # Backward compatibility alias
            }
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "LATENT")
    RETURN_NAMES = ("trimmed_images", "trimmed_audio", "trimmed_latent")
    FUNCTION = "trim"
    CATEGORY = "MiniMaxH3/PrefixStream"

    def trim(
        self,
        trim_frames: int = 0,
        images: Optional[torch.Tensor] = None,
        audio: Optional[Dict[str, Any]] = None,
        latent: Optional[Dict[str, Any]] = None,
        video_latent: Optional[Dict[str, Any]] = None,
        session: Optional[LongVideoSession] = None,
        cache_config: Optional[KVCacheConfig] = None,
        fps: float = 24.0,
        match_tail: bool = True,
        **kwargs
    ) -> Tuple[Optional[torch.Tensor], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        # 1. Determine trim frame count
        actual_trim_frames = trim_frames
        if actual_trim_frames <= 0:
            if session is not None:
                # Strictly respect session: 0 for initial clip, >0 for continuation clips
                actual_trim_frames = session.last_rolling_frames
            elif cache_config is not None:
                # Protect initial clip from accidental trimming when session is not connected:
                # Only continuation clips contain 'noise_mask' in target_latent
                target_latent = latent if latent is not None else video_latent
                has_noise_mask = bool(target_latent is not None and isinstance(target_latent, dict) and "noise_mask" in target_latent)
                if has_noise_mask:
                    actual_trim_frames = int(target_latent.get("minimax_prefix_frames", cache_config.rolling_frames))
                else:
                    logger.info("[Trim AV] No session connected and no noise_mask in latent; preserving full initial clip (0 trim frames).")
                    actual_trim_frames = 0


        # 2. Pixel & audio waveform trimming (Golden Standard)
        out_images = None
        out_audio = None
        if images is not None:
            out_images, out_audio = trim_images_and_audio(
                images=images,
                audio=audio,
                trim_frames=actual_trim_frames,
                fps=fps,
                match_tail=match_tail
            )
            logger.info(
                "[Trim AV] Cleanly trimmed %d leading frames in pixel space. Output: %d frames (~%.2fs). Zero VAE flicker.",
                actual_trim_frames, out_images.shape[0], out_images.shape[0] / float(fps)
            )
        elif audio is not None:
            normalized = _standardize_audio_dict(audio)
            if normalized is not None:
                sr = int(normalized.get("sample_rate", 32000))
                head = max(0, round(actual_trim_frames / fps * sr))
                out_audio = dict(normalized, waveform=normalized["waveform"][..., head:])
                if head > 0:
                    out_audio.pop("minimax_audio_context", None)
                    if head <= normalized["waveform"].shape[-1]:
                        out_audio["minimax_audio_context"] = normalized["waveform"][..., :head]

        if actual_trim_frames > 0 and session is not None:
            session.is_current_clip_trimmed = True

        # 3. Latent trimming (fallback / passthrough)
        out_latent = None
        target_latent = latent if latent is not None else video_latent
        if target_latent is not None:
            trim_steps = 0
            if actual_trim_frames > 0:
                trim_steps = pixel_frames_to_latent_steps(actual_trim_frames)

            v, a_from_latent = _unpack_latent(target_latent)
            if v is None:
                v = target_latent.get("samples")

            if v is not None:
                source_step = int(target_latent.get("minimax_video_start_step", 0))
                if actual_trim_frames > 0:
                    bounds = latent_boundaries(v.shape[2], source_step)
                    trim_steps = next((i for i, end in enumerate(bounds) if end >= actual_trim_frames), v.shape[2])
                if trim_steps > 0:
                    trimmed_v = v[:, :, trim_steps:]
                else:
                    trimmed_v = v
                trimmed_a = None
                if a_from_latent is not None:
                    if trim_steps > 0:
                        end_frame = latent_boundaries(source_step + trim_steps)[-1]
                        audio_origin = int(target_latent.get("minimax_audio_start_tick", 0))
                        audio_trim_steps = min(max(0, round(end_frame * 40.0 / 24.0) - audio_origin), a_from_latent.shape[-1])
                        trimmed_a = trim_audio_latents(a_from_latent, audio_trim_steps)
                    else:
                        trimmed_a = a_from_latent
                out_latent = pack_av_latent(trimmed_v, trimmed_a, original_dict=target_latent)
                if trim_steps > 0:
                    out_latent["minimax_video_start_step"] = int(target_latent.get("minimax_video_start_step", 0)) + min(trim_steps, v.shape[2])
                    out_latent["minimax_audio_start_tick"] = int(target_latent.get("minimax_audio_start_tick", 0)) + (audio_trim_steps if a_from_latent is not None else 0)
                    out_latent.pop("noise_mask", None)
                    out_latent["minimax_prefix_frames"] = 0
            else:
                out_latent = target_latent

        if out_images is None:
            out_images = images if images is not None else torch.empty((0, 768, 1344, 3), dtype=torch.float32)
        if out_audio is None:
            out_audio = audio

        return (out_images, out_audio, out_latent)



class MiniMaxLongVideoStitcherNode:
    """Seamlessly stitches previous long video and current newly generated clip in pixel & waveform space.

    Applies:
    1. Zero-VAE-distortion pixel-space joining with luminance gain matching and smooth cosine S-curve crossfade.
    2. Waveform-space sample-accurate audio concatenation with complementary cosine overlap gains.
    3. Handles initial clip mode gracefully when prev_images or prev_audio is empty or None.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "trim_frames": ("INT", {
                    "default": 0, "min": 0, "max": 192, "step": 1,
                    "tooltip": "Number of prefix frames to trim from the current segment before stitching. If 0 and a session/config is connected, it is obtained automatically"
                }),
                "crossfade_frames": ("INT", {
                    "default": 4, "min": 0, "max": 30, "step": 1,
                    "tooltip": "Number of frames for the cosine S-curve blend across the video overlap seam (recommended 2-6)"
                }),
                "luminance_match": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Automatically detects and smoothly corrects global brightness differences between adjacent segments, preventing seam flashes"
                }),
                "luminance_fade_frames": ("INT", {
                    "default": 16, "min": 1, "max": 60, "step": 1,
                    "tooltip": "Number of frames over which the brightness gain eases back to the native brightness"
                }),
                "crossfade_ms": ("FLOAT", {
                    "default": 15.0, "min": 0.0, "max": 500.0, "step": 1.0,
                    "tooltip": "Audio seam cosine fade duration (ms). Crossfades when the overlap context is kept; otherwise fades out/in on both sides of the seam, preserving audio-video duration."
                }),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0}),
            },
            "optional": {
                "prev_images": ("IMAGE", {"tooltip": "Previously accumulated long-video frames. Can be left empty for the first segment"}),
                "curr_images": ("IMAGE", {"tooltip": "Currently generated segment frames (from VAEDecode or TrimPrefix)"}),
                "prev_audio": ("AUDIO", {"tooltip": "Previously accumulated audio stream. Can be left empty for the first segment"}),
                "curr_audio": ("AUDIO", {"tooltip": "Currently generated audio stream (from VAEDecodeAudio or TrimPrefix)"}),
                "session": ("MINIMAX_SESSION",),
                "cache_config": ("MINIMAX_CACHE_CONFIG",),
            }
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "INT")
    RETURN_NAMES = ("stitched_images", "stitched_audio", "total_frames")
    FUNCTION = "stitch"
    CATEGORY = "MiniMaxH3/PrefixStream"

    def stitch(
        self,
        trim_frames: int = 0,
        crossfade_frames: int = 4,
        luminance_match: bool = True,
        luminance_fade_frames: int = 16,
        crossfade_ms: float = 15.0,
        fps: float = 24.0,
        prev_images: Optional[torch.Tensor] = None,
        curr_images: Optional[torch.Tensor] = None,
        prev_audio: Optional[Dict[str, Any]] = None,
        curr_audio: Optional[Dict[str, Any]] = None,
        session: Optional[LongVideoSession] = None,
        cache_config: Optional[KVCacheConfig] = None,
        **kwargs
    ) -> Tuple[Optional[torch.Tensor], Optional[Dict[str, Any]], int]:
        # Determine trim frames for curr_images/audio
        actual_trim_frames = trim_frames
        if actual_trim_frames <= 0:
            if session is not None and getattr(session, "is_current_clip_trimmed", False):
                logger.info(
                    "[Long Video Stitcher] Input clip was already trimmed upstream by MiniMaxTrimPrefixLatent. "
                    "Skipping duplicate trimming (0 trim frames) to prevent audio/video loss."
                )
                actual_trim_frames = 0
            elif session is not None:
                actual_trim_frames = session.last_rolling_frames
            elif cache_config is not None and prev_images is not None and prev_images.shape[0] > 0:
                actual_trim_frames = cache_config.rolling_frames

        # Standardize inputs
        prev_img_std = _standardize_image_tensor(prev_images)
        curr_img_std = _standardize_image_tensor(curr_images)
        prev_aud_std = _standardize_audio_dict(prev_audio)
        curr_aud_std = _standardize_audio_dict(curr_audio)

        out_images = None
        if curr_img_std is not None and curr_img_std.shape[0] > 0:
            out_images = stitch_video_images(
                prev_images=prev_img_std,
                curr_images=curr_img_std,
                trim_frames=actual_trim_frames,
                crossfade_frames=crossfade_frames,
                luminance_match=luminance_match,
                luminance_fade_frames=luminance_fade_frames,
            )
        elif prev_img_std is not None:
            out_images = prev_img_std
        else:
            out_images = torch.empty((0, 768, 1344, 3), dtype=torch.float32)

        curr_total_f = curr_img_std.shape[0] if curr_img_std is not None else 0
        out_audio = None
        if curr_aud_std is not None:
            out_audio = stitch_audio_waveforms(
                prev_audio=prev_aud_std,
                curr_audio=curr_aud_std,
                curr_total_frames=curr_total_f,
                trim_frames=actual_trim_frames,
                crossfade_ms=crossfade_ms,
                fps=fps,
            )
        else:
            out_audio = prev_aud_std

        total_f = int(out_images.shape[0]) if out_images is not None else 0
        logger.info(
            "[Long Video Stitcher] Seamlessly stitched. Total video: %d frames (~%.2fs).",
            total_f, total_f / float(fps)
        )
        return (out_images, out_audio, total_f)


class MiniMaxCacheMonitorNode:
    """Provides operational telemetry for the current continuation session."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "session": ("MINIMAX_SESSION",),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("telemetry_report",)
    FUNCTION = "report"
    CATEGORY = "MiniMaxH3/PrefixStream"

    def report(self, session: LongVideoSession) -> Tuple[str]:
        native_masked = session.config.is_native_masked_av_mode()
        status_str = "Native Masked AV" if native_masked else "Safe Native fallback"
        report_str = (
            f"=== MiniMax H3 Continuation Telemetry ===\n"
            f"Mode: {status_str}\n"
            f"Current Clip: #{session.current_clip_index}\n"
            f"Configured Protected Context: {session.config.rolling_frames} frames\n"
            f"Last Protected Context: {session.last_rolling_frames} frames ({session.last_rolling_steps} latent steps)\n"
            f"Accumulated Clips: {len(session.accumulated_video_latents)}"
        )
        return (report_str,)


class MiniMaxSaveLatentNode:
    """Saves the complete joint MiniMax H3 AV latent to safetensors for seamless continuation.
    
    Guarantees 100% independent, standalone operation without requiring external continuation suites.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {"tooltip": "Sampler output joint AV latent to save."}),
                "filename_prefix": ("STRING", {
                    "default": "minimax_h3/clip",
                    "tooltip": "Subfolder and filename prefix in ComfyUI output directory."
                }),
                "clip_index": ("INT", {
                    "default": 1, "min": 0, "max": 99999, "step": 1,
                    "tooltip": "Fixed chain slot (1, 2, 3...). 0 = auto-incrementing."
                }),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("saved_path", "latent_info")
    OUTPUT_NODE = True
    FUNCTION = "save"
    CATEGORY = "MiniMaxH3/PrefixStream"

    def save(
        self,
        latent: Dict[str, Any],
        filename_prefix: str = "minimax_h3/clip",
        clip_index: int = 1,
        **kwargs
    ) -> Tuple[str, str]:
        if latent is None:
            raise ValueError("MiniMaxSaveLatent: 'latent' input is required.")

        video, audio = _unpack_latent(latent)
        if video is None:
            raise ValueError("MiniMaxSaveLatent: latent contains no video samples.")

        video_cpu = video.detach().cpu().contiguous()
        audio_cpu = audio.detach().cpu().contiguous() if audio is not None else None

        try:
            import folder_paths
            base_dir = folder_paths.get_output_directory()
        except Exception:
            base_dir = "output"

        target_dir = os.path.join(base_dir, os.path.dirname(filename_prefix))
        os.makedirs(target_dir, exist_ok=True)

        base_name = os.path.basename(filename_prefix)
        if clip_index > 0:
            filename = f"{base_name}_{clip_index:05d}.safetensors"
        else:
            filename = f"{base_name}_temp.safetensors"
        full_path = os.path.join(target_dir, filename)

        tensors = {"video": video_cpu}
        if audio_cpu is not None:
            tensors["audio"] = audio_cpu
        state_tensors, state_metadata = encode_state(latent)
        tensors.update(state_tensors)

        frame_count = latent_steps_to_pixel_frames(video_cpu.shape[2])

        if st_save is not None:
            st_save(
                tensors,
                full_path,
                metadata={
                    "format": "minimax_h3_av_latent",
                    "frame_count": str(frame_count),
                    "clip_index": str(clip_index),
                    "video_shape": json.dumps(list(video_cpu.shape)),
                    "audio_shape": json.dumps(list(audio_cpu.shape)) if audio_cpu is not None else "none",
                    **state_metadata,
                }
            )
        else:
            tensors["minimax_metadata"] = state_metadata
            torch.save(tensors, full_path)

        info_str = f"{frame_count} frames | Video {tuple(video_cpu.shape)}"
        if audio_cpu is not None:
            info_str += f" | Audio {tuple(audio_cpu.shape)}"
        logger.info("[Save Latent] Successfully saved %s -> %s", info_str, full_path)
        return (full_path, info_str)


class MiniMaxLoadLatentNode:
    """Loads a saved MiniMax H3 joint AV latent for continuation and long-video stitching.
    
    Guarantees 100% independent, standalone operation: compatible with any saved H3 safetensors latent.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent_path": ("STRING", {
                    "default": "minimax_h3/clip",
                    "tooltip": "Folder or filepath relative to ComfyUI output, or absolute path."
                }),
                "clip_index": ("INT", {
                    "default": 1, "min": 0, "max": 99999, "step": 1,
                    "tooltip": "Clip index to load (e.g. 1 to continue Clip 2). 0 = latest file."
                }),
            }
        }

    RETURN_TYPES = ("LATENT", "STRING", "STRING")
    RETURN_NAMES = ("latent", "loaded_path", "latent_info")
    FUNCTION = "load"
    CATEGORY = "MiniMaxH3/PrefixStream"

    def load(
        self,
        latent_path: str = "minimax_h3/clip",
        clip_index: int = 1
    ) -> Tuple[Dict[str, Any], str, str]:
        try:
            import folder_paths
            base_dir = folder_paths.get_output_directory()
        except Exception:
            base_dir = "output"

        p = (latent_path or "").strip().strip('"').strip("'")
        if not os.path.isabs(p):
            full_target = os.path.join(base_dir, p)
        else:
            full_target = p

        if os.path.isfile(full_target):
            target_file = full_target
        else:
            parent_dir = os.path.dirname(full_target)
            base_name = os.path.basename(full_target)
            if os.path.isdir(parent_dir):
                if clip_index > 0:
                    candidates = [f for f in os.listdir(parent_dir) if f.startswith(base_name) and f.endswith(".safetensors")]
                    matched = [f for f in candidates if f"_{clip_index:05d}" in f or f"_{clip_index}." in f or f"_{clip_index}_" in f]
                    if matched:
                        target_file = os.path.join(parent_dir, matched[0])
                    else:
                        target_file = os.path.join(parent_dir, f"{base_name}_{clip_index:05d}.safetensors")
                else:
                    candidates = [os.path.join(parent_dir, f) for f in os.listdir(parent_dir) if f.endswith(".safetensors")]
                    if candidates:
                        target_file = max(candidates, key=os.path.getmtime)
                    else:
                        target_file = full_target
            else:
                target_file = full_target

        if not os.path.exists(target_file):
            raise FileNotFoundError(f"MiniMaxLoadLatent: file not found at '{target_file}'")

        if st_load is not None:
            tensors = st_load(target_file, device="cpu")
            with safe_open(target_file, framework="pt", device="cpu") as stored:
                state_metadata = stored.metadata() or {}
        else:
            try:
                tensors = torch.load(target_file, map_location="cpu")
            except RuntimeError as exc:
                if "safetensors is not installed" in str(exc):
                    with open(target_file, "rb") as f:
                        tensors = torch.load(f, map_location="cpu")
                else:
                    raise

        if "video" not in tensors:
            raise ValueError(f"MiniMaxLoadLatent: '{target_file}' does not contain 'video' tensor.")

        video = tensors["video"]
        audio = tensors.get("audio", None)

        out_latent = pack_av_latent(video, audio)
        out_latent.update(decode_state(tensors, state_metadata if st_load is not None else tensors.get("minimax_metadata", {})))
        frame_count = latent_steps_to_pixel_frames(video.shape[2])
        info_str = f"{frame_count} frames | Video {tuple(video.shape)}"
        if audio is not None:
            info_str += f" | Audio {tuple(audio.shape)}"

        logger.info("[Load Latent] Successfully loaded %s (%s)", target_file, info_str)
        return (out_latent, target_file, info_str)


class MiniMaxClipBinSaverNode:
    """Saves a unified MiniMax H3 AV Latent into the Clip Bin media pool with keyframes, preview card, and rich metadata."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {"tooltip": "[Core audio-video latent] Native joint audio-video Latent output by the sampler (supports MiniMax H3's official NestedTensor, containing the full video and audio latent spaces)"}),
                "project_name": ("STRING", {
                    "default": "Default_Project",
                    "tooltip": "[Project / clip bin name] Project library this shot is archived into (e.g. SciFi_Short, Ad_Scene_1). Assets are fully isolated between projects, so multiple stories can be managed independently"
                }),
                "shot_tag": ("STRING", {
                    "default": "Auto",
                    "tooltip": "[Shot tag / note] Shot number or short action description (e.g. 'Shot 1', 'Hero looks back', 'Wide empty shot'). With 'Auto', the system numbers shots automatically from the number of existing shots in the project: Shot 1, Shot 2..."
                }),
                "rating": ("INT", {
                    "default": 4, "min": 1, "max": 5, "step": 1,
                    "tooltip": "[Shot star rating] Quality rating of 1-5 stars. When loading with Clip Bin Picker later, you can filter out rejected shots by star rating in one click and chain only high-rated shots"
                }),
            },
            "optional": {
                "images": ("IMAGE", {"tooltip": "[Rendered frames] Decoded frames of the current segment (from VAEDecode or TrimPrefix). Once connected, the system automatically captures the real first and last frames and generates high-resolution side-by-side thumbnail cards!"}),
                "audio": ("AUDIO", {"tooltip": "[Audio stream] Audio of the current segment (from TrimPrefix or VAEDecodeAudio). Muxed in as the audio track when an MP4 is encoded and saved automatically"}),
                "prompt": ("STRING", {"default": "", "tooltip": "[Positive prompt of this segment] Connect the input text (Input Text/Prompt). Saved automatically into meta.json so the shot's story and chaining reference can be reviewed later"}),
                "parent_clip_id": ("STRING", {"default": "", "tooltip": "[Parent shot lineage ID] Connect the clip_id output by the previous segment's Clip Bin Picker. Used to record multi-version branch history and lineage clearly in the metadata"}),
                "video_file_name": (any_type, {"default": "", "tooltip": "[Associated composite video name] Connect the Filenames output of the node that composes and saves the current segment (VHS_VideoCombine), or type the associated MP4 file name manually; the system archives that video into the asset package automatically"}),
                "save_video": ("BOOLEAN", {"default": True, "tooltip": "[Archive full video] Whether to archive or encode a full MP4 video file inside the asset package. When on, the Clip Bin Picker gallery supports live hover preview playback and an audio-video popup!"}),
            }
        }

    RETURN_TYPES = ("STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("clip_id", "preview_image", "bin_path")
    OUTPUT_NODE = True
    FUNCTION = "save_clip"
    CATEGORY = "MiniMaxH3/ClipBin"

    def save_clip(
        self,
        latent: Dict[str, Any],
        project_name: str = "Default_Project",
        shot_tag: str = "Auto",
        rating: int = 4,
        images: Optional[torch.Tensor] = None,
        audio: Optional[Dict[str, Any]] = None,
        prompt: str = "",
        parent_clip_id: str = "",
        video_file_name: Any = "",
        save_video: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        if latent is None:
            raise ValueError("MiniMaxClipBinSaver: 'latent' input is required.")

        video, audio_lat = _unpack_latent(latent)
        if video is None:
            raise ValueError("MiniMaxClipBinSaver: latent contains no video samples.")

        images = _standardize_image_tensor(images)
        audio = _standardize_audio_dict(audio)

        actual_shot = (shot_tag or "").strip()
        if actual_shot.startswith("Auto") or not actual_shot:
            idx = load_project_index(project_name)
            actual_shot = f"Shot {len(idx.get('clips', [])) + 1}"

        # Handle video_file_name if passed as list/tuple from VHS_VideoCombine Filenames
        resolved_video_name = ""
        def _extract_filename(val: Any) -> str:
            if isinstance(val, (list, tuple)):
                if not val:
                    return ""
                # Prioritize video extensions in list/tuple
                for item in val:
                    if isinstance(item, (list, tuple)):
                        extracted = _extract_filename(item)
                        if extracted and any(extracted.lower().endswith(e) for e in (".mp4", ".webm", ".mov", ".mkv")):
                            return extracted
                    elif isinstance(item, str) and any(item.lower().endswith(e) for e in (".mp4", ".webm", ".mov", ".mkv")):
                        return item.strip()
                return _extract_filename(val[-1])
            s = str(val).strip()
            return s if s.lower() not in ("true", "false", "none") else ""

        if video_file_name is not None:
            resolved_video_name = _extract_filename(video_file_name)
            # If it's a full path, keep basename for friendly display
            if resolved_video_name:
                resolved_video_name = os.path.basename(resolved_video_name)

        meta_obj, clip_dir, preview_pil = save_clip_asset(
            video_tensor=video,
            audio_tensor=audio_lat,
            images=images,
            project_name=project_name,
            shot_tag=actual_shot,
            prompt=prompt if isinstance(prompt, str) else str(prompt),
            rating=rating,
            parent_clip_id=parent_clip_id if isinstance(parent_clip_id, str) else str(parent_clip_id),
            associated_video_path=resolved_video_name,
            raw_video_source=video_file_name,
            audio_dict=audio,
            save_video=save_video,
            continuation_state=latent,
        )

        preview_tensor = pil_to_tensor(preview_pil)

        try:
            import folder_paths
            base_dir = folder_paths.get_output_directory()
            subfolder = os.path.relpath(clip_dir, base_dir)
        except Exception:
            subfolder = ""

        ui_images = [{
            "filename": "preview.png",
            "subfolder": subfolder,
            "type": "output"
        }]

        logger.info("[Clip Bin Saver] Stored clip '%s' in '%s' (%s frames | ⭐%s | tag: %s | video: '%s')",
                    meta_obj.clip_id, project_name, meta_obj.frames, meta_obj.rating, actual_shot, resolved_video_name)

        return {
            "ui": {"images": ui_images},
            "result": (meta_obj.clip_id, preview_tensor, clip_dir)
        }


class MiniMaxClipBinPickerNode:
    """Visually browses, filters, and loads clips from the Clip Bin with instant tail-frame output."""

    @classmethod
    def INPUT_TYPES(cls):
        projects = list_projects()
        default_proj = projects[0] if projects else "Default_Project"
        return {
            "required": {
                "project_name": ("STRING", {
                    "default": default_proj,
                    "tooltip": "[Select project library] Name of the project folder to read assets from (e.g. Default_Project). Existing project names are listed in the ComfyUI console"
                }),
                "mode": ([
                    "Auto",
                    "Force Initial",
                    "Strict Chaining"
                ], {
                    "default": "Auto",
                    "tooltip": "[Run mode]\n• Auto (strongly recommended): if the project library is empty, generates a brand-new first segment; later runs automatically continue from the previous segment, with no rewiring or manual steps!\n• Force Initial: forces a new first segment and ignores all existing assets in the library.\n• Strict Chaining: strict chaining mode; raises an error if the library has no shots"
                }),
                "filter_rating": ([
                    "All (1-5 ⭐)",
                    "⭐⭐⭐+ (3+ ⭐)",
                    "⭐⭐⭐⭐+ (4+ ⭐)",
                    "⭐⭐⭐⭐⭐ (5 ⭐)"
                ], {
                    "default": "All (1-5 ⭐)",
                    "tooltip": "[Star filter] Only loads shots rated at or above this level (e.g. filter out 1-3 star test rejects and continue only from satisfactory 4- or 5-star shots)"
                }),
                "clip_selection": ("STRING", {
                    "default": "latest",
                    "tooltip": "[Shot selector]\n• 'latest' (default): automatically picks the most recently generated good shot for seamless continuation\n• 'initial' (tree root): in Auto mode, generates from scratch with no history context\n• a clip_id (e.g. clip_20260908...): jumps or goes back to that exact historical shot to start a new branch\n• a shot name: matches by shot tag name"
                }),
            },
            "optional": {
                "custom_clip_path": ("STRING", {
                    "default": "",
                    "tooltip": "[Custom path override] Optional advanced setting. Enter an absolute path to load a Clip Bin shot folder from any directory on disk"
                }),
                "view_mode": ([
                    "Deck",
                    "Tree"
                ], {
                    "default": "Deck",
                    "tooltip": "[Display mode] Horizontally scrolling card stream or branch lineage topology tree (can also be switched with one click at the top of the node UI)"
                }),
            }
        }

    RETURN_TYPES = ("LATENT", "IMAGE", "IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("latent", "tail_frame", "first_frame", "prompt", "clip_id")
    FUNCTION = "pick_clip"
    CATEGORY = "MiniMaxH3/ClipBin"


    def pick_clip(
        self,
        project_name: str = "Default_Project",
        mode: str = "Auto",
        filter_rating: str = "All (1-5 ⭐)",
        clip_selection: str = "latest",
        custom_clip_path: str = "",
        view_mode: str = "Deck",
        **kwargs
    ) -> Dict[str, Any]:
        p_name = (project_name or "Default_Project").strip()
        custom_p = (custom_clip_path or "").strip().strip('"').strip("'")

        if custom_p and os.path.isdir(custom_p):
            target_clip_dir = custom_p
            p_name = os.path.basename(os.path.dirname(custom_p)) or p_name
            target_clip_id = os.path.basename(custom_p)
        else:
            idx = load_project_index(p_name)
            clips = idx.get("clips", [])

            # Explicit root selection must not resolve to the latest saved clip.
            selected_initial = (clip_selection or "").strip().lower() == "initial"
            if selected_initial and mode.startswith("Strict Chaining"):
                raise ValueError("Strict Chaining requires a clip; choose Auto or Force Initial to generate a new root.")
            is_initial_mode = mode.startswith("Force Initial") or (
                mode.startswith("Auto") and (selected_initial or not clips)
            )

            if is_initial_mode:
                logger.info("[Clip Bin Picker] Operating in Initial Generation mode for project '%s' (Zero prior context).", p_name)
                card = create_placeholder_card("✨ Initial Clip Mode", f"Project: {p_name} | Ready for First Clip (No Context)")
                placeholder_tensor = pil_to_tensor(card)
                return {
                    "ui": {"images": []},
                    "result": (None, placeholder_tensor, placeholder_tensor, "", "[INITIAL_GENERATION]")
                }

            if not clips:
                raise ValueError(f"MiniMaxClipBinPicker: No clips found in project '{p_name}'. "
                                 f"Switch mode to 'Auto' to generate the first clip.")

            # Parse star rating filter
            min_stars = 1
            if filter_rating.startswith("⭐⭐⭐⭐⭐"):
                min_stars = 5
            elif filter_rating.startswith("⭐⭐⭐⭐"):
                min_stars = 4
            elif filter_rating.startswith("⭐⭐⭐"):
                min_stars = 3

            filtered = [c for c in clips if c.get("rating", 3) >= min_stars]
            if not filtered:
                logger.warning("[Clip Bin Picker] No clips match rating >= %s in '%s', falling back to all clips.",
                               min_stars, p_name)
                filtered = clips

            sel = (clip_selection or "latest").strip()
            if sel.lower() in ("latest", "", "0", "auto", "default"):
                target_clip = filtered[0]
                target_clip_id = target_clip["clip_id"]
            else:
                # Substring / exact match
                matched = [c for c in clips if sel in c.get("clip_id", "") or sel in c.get("shot_tag", "")]
                if matched:
                    target_clip_id = matched[0]["clip_id"]
                else:
                    target_clip_id = sel

        video, audio, tail_tensor, first_tensor, meta_dict = load_clip_asset(p_name, target_clip_id)
        out_latent = pack_av_latent(video, audio)
        out_latent.update(decode_state(meta_dict, meta_dict))

        prompt_str = meta_dict.get("prompt", "")
        frames = meta_dict.get("frames", latent_steps_to_pixel_frames(video.shape[2]))
        logger.info("[Clip Bin Picker] Loaded clip '%s' (%s frames | ⭐%s | tag: '%s')",
                    target_clip_id, frames, meta_dict.get("rating", 3), meta_dict.get("shot_tag", ""))

        return {
            "ui": {"images": []},
            "result": (out_latent, tail_tensor, first_tensor, prompt_str, target_clip_id)
        }




class MiniMaxClipBinTreePickerNode(MiniMaxClipBinPickerNode):
    """Visual Tree & DAG Lineage Graph Picker for MiniMax Clip Bin.
    
    Identical pipeline compatibility with MiniMaxClipBinPickerNode, but defaults to
    an interactive branching DAG tree view for exploring non-linear story branches.
    """

    @classmethod
    def INPUT_TYPES(cls):
        types = super().INPUT_TYPES()
        import copy
        types = copy.deepcopy(types)
        types["optional"]["view_mode"] = ([
            "Tree",
            "Deck"
        ], {
            "default": "Tree",
            "tooltip": "[Display mode] Branch lineage topology tree or horizontally scrolling card stream (can also be switched with one click at the top of the node UI)"
        })
        return types

    CATEGORY = "MiniMaxH3/ClipBin"


class MiniMaxSafeVAEDecodeNode:
    """Safe VAE Video Decoder that gracefully handles None in Initial Clip Mode.
    
    When samples is None (e.g. initial generation with zero prior context),
    it safely returns an empty IMAGE tensor instead of crashing with TypeError.
    When samples is present, it delegates to vae.decode() with full fidelity.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
            },
            "optional": {
                "samples": ("LATENT",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "MiniMaxH3/ClipBin"

    def decode(self, vae: Any, samples: Optional[Dict[str, Any]] = None) -> Tuple[torch.Tensor]:
        if samples is None:
            logger.info("[Safe VAE Decode] No previous video latent provided (Initial Clip Mode). Passing through empty.")
            return (torch.empty((0, 768, 1344, 3), dtype=torch.float32),)

        v, _ = _unpack_latent(samples)
        if v is None:
            raw_s = samples.get("samples")
            if raw_s is None:
                return (torch.empty((0, 768, 1344, 3), dtype=torch.float32),)
            v = raw_s

        try:
            images = vae.decode(v)
            images = _standardize_image_tensor(images)
            return (images,)
        except Exception as e:
            raise RuntimeError(f"Video VAE decode failed for shape {getattr(v, 'shape', None)}") from e


class MiniMaxSafeVAEDecodeAudioNode:
    """Safe VAE Audio Decoder that gracefully handles None in Initial Clip Mode.
    
    When samples is None (e.g. initial generation with zero prior context),
    it safely returns an empty AUDIO dict instead of crashing with TypeError.
    When samples is present, it delegates to vae.decode() with full audio fidelity.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
            },
            "optional": {
                "samples": ("LATENT",),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "decode"
    CATEGORY = "MiniMaxH3/ClipBin"

    def decode(self, vae: Any, samples: Optional[Dict[str, Any]] = None) -> Tuple[Optional[Dict[str, Any]]]:
        if samples is None:
            logger.info("[Safe VAE Decode Audio] No previous audio latent provided (Initial Clip Mode). Passing through None.")
            return (None,)

        _, a = _unpack_latent(samples)
        if a is None:
            # Check if samples itself is an audio latent or dictionary
            raw_s = samples.get("samples")
            if raw_s is not None and hasattr(raw_s, "ndim") and raw_s.ndim <= 4:
                a = raw_s
            else:
                logger.info("[Safe VAE Decode Audio] No audio stream found in latent. Passing through None.")
                return (None,)

        try:
            audio = vae.decode(a)
            if isinstance(audio, torch.Tensor):
                # ComfyUI VAE.decode returns [batch, samples, channels].
                # AUDIO consumers require [batch, channels, samples].
                audio = audio.movedim(-1, 1)
                std = torch.std(audio, dim=[1, 2], keepdim=True) * 5.0
                audio = audio / std.clamp_min(1.0)
                sr = samples.get("sample_rate", getattr(vae, "audio_sample_rate_output",
                                 getattr(vae, "audio_sample_rate", 32000)))
                audio = {"waveform": audio, "sample_rate": int(sr)}
            else:
                audio = _standardize_audio_dict(audio)
            return (audio,)
        except Exception as e:
            raise RuntimeError(f"Audio VAE decode failed for shape {getattr(a, 'shape', None)}") from e


class MiniMaxVideoChunkSlicerNode:
    """Intelligent frame & audio slicer for long video editing (>15s).

    Supports:
    1. Direct on-demand video file streaming (Lazy Chunk Decoding) - Zero RAM/VRAM explosion!
    2. Optional connected images Tensor (100% backward compatible).
    3. Built-in target resolution scaling and force_fps locking.
    4. Emits slice_context so downstream reassembler seamlessly replaces original frames.
    """
    @classmethod
    def INPUT_TYPES(cls):
        video_files = get_input_video_files()
        return {
            "required": {
                "video_file": (video_files,),
                "project_name": ("STRING", {"default": "Video_Edit_Project"}),
                "chunk_length": ("INT", {"default": 124, "min": 16, "max": 2048, "step": 1}),
                "chunk_index": ("INT", {"default": 0, "min": 0, "max": 9999, "step": 1}),
                "target_width": ("INT", {"default": 0, "min": 0, "max": 7680, "step": 8}),
                "target_height": ("INT", {"default": 0, "min": 0, "max": 4320, "step": 8}),
                "force_fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.01}),
                "slice_mode": ([
                    "Auto Chunk Grid",
                    "Custom Range",
                    "Next Unedited",
                ],),
                "custom_start_frame": ("INT", {"default": 0, "min": 0, "max": 999999, "step": 1}),
                "custom_end_frame": ("INT", {"default": 124, "min": 1, "max": 999999, "step": 1}),
                "auto_advance": ([
                    "None",
                    "Next Chunk",
                    "Next Unedited",
                ], {"default": "None"}),
                "prev_ref_frames_count": ("INT", {"default": 16, "min": 1, "max": 128, "step": 1}),
                "first_chunk_ref_mode": ([
                    "Current Chunk First Frame",
                    "Black / Zero Frame",
                ], {"default": "Current Chunk First Frame"}),
            },
            "optional": {
                "images": ("IMAGE",),
                "audio": ("AUDIO",),
                "fps": ("FLOAT", {"forceInput": True}),
                "optional_first_frame_ref": ("IMAGE",),
                "optional_prev_chunk_result": ("IMAGE",),
            }
        }

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs):
        # Allow backward-compatibility with saved workflows that had shifted widget indices
        return True

    RETURN_TYPES = (
        "IMAGE",
        "AUDIO",
        "SLICE_CONTEXT",
        "VHS_VIDEOINFO",
        "IMAGE",
        "FLOAT",
        "INT",
        "STRING",
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "IMAGE",
    )
    RETURN_NAMES = (
        "chunk_images",
        "chunk_audio",
        "slice_context",
        "video_info",
        "timeline_preview",
        "fps",
        "frame_count",
        "slice_info",
        "prev_last_frame",
        "prev_ref_frames",
        "prev_edited_last_frame",
        "prev_orig_last_frame",
        "prev_edited_ref_frames",
        "prev_orig_ref_frames",
    )
    FUNCTION = "slice_chunk"
    CATEGORY = "MiniMaxH3/VideoEdit"

    def slice_chunk(
        self,
        video_file: str,
        project_name: str,
        chunk_length: int = 124,
        chunk_index: int = 0,
        target_width: int = 0,
        target_height: int = 0,
        force_fps: float = 24.0,
        slice_mode: str = "Auto Chunk Grid",
        custom_start_frame: int = 0,
        custom_end_frame: int = 124,
        auto_advance: Any = "None",
        prev_ref_frames_count: int = 16,
        first_chunk_ref_mode: str = "Current Chunk First Frame",
        images: Optional[torch.Tensor] = None,
        audio: Optional[Dict[str, Any]] = None,
        fps: Optional[Any] = None,
        optional_first_frame_ref: Optional[torch.Tensor] = None,
        optional_prev_chunk_result: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        # Sanitize auto_advance (gracefully handle legacy workflows where 24 was stored)
        valid_modes = [
            "None",
            "Next Chunk",
            "Next Unedited",
        ]
        if not isinstance(auto_advance, str) or auto_advance not in valid_modes:
            auto_advance = "None"

        try:
            prev_ref_frames_count = max(1, int(prev_ref_frames_count))
        except Exception:
            prev_ref_frames_count = 16

        valid_first_modes = [
            "Current Chunk First Frame",
            "Black / Zero Frame",
        ]
        if not isinstance(first_chunk_ref_mode, str) or first_chunk_ref_mode not in valid_first_modes:
            first_chunk_ref_mode = "Current Chunk First Frame"

        # Robust FPS resolution
        effective_fps = 24.0
        try:
            if fps is not None and str(fps).strip() != "" and float(fps) > 0:
                effective_fps = float(fps)
            elif force_fps is not None and float(force_fps) > 0:
                effective_fps = float(force_fps)
        except (ValueError, TypeError):
            try:
                effective_fps = float(force_fps) if force_fps else 24.0
            except Exception:
                effective_fps = 24.0
        (
            chunk_imgs,
            chunk_aud,
            ctx,
            info,
            prev_last_frame,
            prev_ref_frames,
            prev_edited_last_frame,
            prev_orig_last_frame,
            prev_edited_ref_frames,
            prev_orig_ref_frames,
        ) = slice_video_and_audio(
            project_name=project_name,
            video_file=video_file,
            images=images,
            audio=audio,
            fps=effective_fps,
            chunk_length=chunk_length,
            chunk_index=chunk_index,
            slice_mode=slice_mode,
            custom_start_frame=custom_start_frame,
            custom_end_frame=custom_end_frame,
            target_width=target_width,
            target_height=target_height,
            prev_ref_frames_count=prev_ref_frames_count,
            first_chunk_ref_mode=first_chunk_ref_mode,
            optional_first_frame_ref=optional_first_frame_ref,
            optional_prev_chunk_result=optional_prev_chunk_result,
            return_ref_frames=True,
        )
        ctx["auto_advance"] = auto_advance
        session = get_or_create_timeline_session(project_name)
        preview_card = render_timeline_indicator_image(
            session=session,
            active_chunk_idx=ctx["chunk_index"],
            active_start=ctx["start_frame"],
            active_end=ctx["end_frame"],
        )

        # Construct standard VHS_VIDEOINFO compatible dictionary for downstream nodes (e.g. VHS_VideoInfo)
        total_f = session.meta.get("total_frames", chunk_imgs.shape[0])
        src_w = session.meta.get("width", chunk_imgs.shape[2])
        src_h = session.meta.get("height", chunk_imgs.shape[1])
        src_fps = float(session.meta.get("fps", effective_fps))
        cur_f = int(chunk_imgs.shape[0])
        cur_w = int(chunk_imgs.shape[2])
        cur_h = int(chunk_imgs.shape[1])

        video_info = {
            "source_fps": src_fps,
            "source_frame_count": total_f,
            "source_duration": round(total_f / src_fps, 4) if src_fps > 0 else 0.0,
            "source_width": src_w,
            "source_height": src_h,
            "loaded_fps": float(effective_fps),
            "loaded_frame_count": cur_f,
            "loaded_duration": round(cur_f / effective_fps, 4) if effective_fps > 0 else 0.0,
            "loaded_width": cur_w,
            "loaded_height": cur_h,
        }

        return (
            chunk_imgs,
            chunk_aud,
            ctx,
            video_info,
            preview_card,
            float(effective_fps),
            cur_f,
            info,
            prev_last_frame,
            prev_ref_frames,
            prev_edited_last_frame,
            prev_orig_last_frame,
            prev_edited_ref_frames,
            prev_orig_ref_frames,
        )


class MiniMaxVideoPatchReassemblerNode:
    """Seamless in-place video patch reassembler & timeline progress tracker.

    Takes generated/edited clip and automatically replaces original frames in master video.
    Detects unedited gaps, supports seam micro-blending, and exports assembled long video.
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "edited_images": ("IMAGE",),
                "slice_context": ("SLICE_CONTEXT",),
                "seam_blend_frames": ("INT", {"default": 2, "min": 0, "max": 16, "step": 1}),
                "output_mode": ([
                    "Full Assembled Video",
                    "Current Patch Only",
                ],),
                "save_to_session": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "edited_audio": ("AUDIO",),
            }
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "BOOLEAN", "STRING")
    RETURN_NAMES = ("output_images", "output_audio", "is_all_completed", "timeline_summary")
    FUNCTION = "reassemble_patch"
    CATEGORY = "MiniMaxH3/VideoEdit"

    def reassemble_patch(
        self,
        edited_images: torch.Tensor,
        slice_context: Dict[str, Any],
        seam_blend_frames: int = 2,
        output_mode: str = "Full Assembled Video",
        save_to_session: bool = True,
        edited_audio: Optional[Dict[str, Any]] = None,
    ):
        project_name = slice_context.get("project_name", "Video_Edit_Project")
        chunk_index = slice_context.get("chunk_index", 0)
        start_frame = slice_context.get("start_frame", 0)
        end_frame = slice_context.get("end_frame", edited_images.shape[0])

        session = get_or_create_timeline_session(project_name)

        if save_to_session:
            session.patch_chunk(
                chunk_index=chunk_index,
                start_frame=start_frame,
                end_frame=end_frame,
                edited_images=edited_images,
                edited_audio=edited_audio,
                seam_blend_frames=seam_blend_frames,
            )

        # Decide output
        if "Current Patch Only" in output_mode:
            out_imgs = edited_images
            raw_aud = edited_audio or (session.master_audio if session.master_audio else None)
        else:
            # Output master assembled frames
            out_imgs = session.get_assembled_frames()
            raw_aud = session.master_audio

        fps = float(session.meta.get("fps", 24.0))
        dur_samples = int(round(out_imgs.shape[0] / fps * 44100))
        out_aud = standardize_audio_dict(raw_aud, default_sr=44100, fallback_samples=dur_samples)

        is_all_done = bool(session.meta.get("is_fully_assembled", False))
        cov_pct = session.meta.get("coverage_ratio", 0.0) * 100
        total_frames = session.meta.get("total_frames", out_imgs.shape[0])
        fps = session.meta.get("fps", 24.0)
        gaps = session.meta.get("gaps", [])

        if is_all_done:
            status_text = (
                f"✅ [All done 100%] Project '{project_name}' has all {total_frames} frames "
                f"({total_frames/fps:.2f}s) replaced and assembled, nothing missing!"
            )
        else:
            gap_desc = ", ".join(f"#{g['chunk_index']}({g['start_frame']}~{g['end_frame']} frames)" for g in gaps[:3])
            if len(gaps) > 3:
                gap_desc += f"... {len(gaps)} in total"
            status_text = (
                f"⚡ [Assembly progress: {cov_pct:.1f}%] Project '{project_name}' successfully patched Chunk #{chunk_index}!"
                f"\n⚠️ Unfinished/missed segments: {gap_desc}"
            )

        return (out_imgs, out_aud, is_all_done, status_text)


NODE_CLASS_MAPPINGS = {
    "MiniMaxDiskVideoStream": MiniMaxDiskVideoStreamNode,
    "MiniMaxPrefixCacheConfig": MiniMaxPrefixCacheConfigNode,
    "MiniMaxPrefixCacheApplier": MiniMaxPrefixCacheApplierNode,
    "MiniMaxTrimPrefix": MiniMaxTrimPrefixLatentNode,
    "MiniMaxTrimPrefixLatent": MiniMaxTrimPrefixLatentNode,
    "MiniMaxLongVideoStitcher": MiniMaxLongVideoStitcherNode,
    "MiniMaxCacheMonitor": MiniMaxCacheMonitorNode,
    "MiniMaxSaveLatent": MiniMaxSaveLatentNode,
    "MiniMaxLoadLatent": MiniMaxLoadLatentNode,
    "MiniMaxClipBinSaver": MiniMaxClipBinSaverNode,
    "MiniMaxClipBinPicker": MiniMaxClipBinPickerNode,
    "MiniMaxClipBinTreePicker": MiniMaxClipBinTreePickerNode,
    "MiniMaxSafeVAEDecode": MiniMaxSafeVAEDecodeNode,
    "MiniMaxSafeVAEDecodeAudio": MiniMaxSafeVAEDecodeAudioNode,
    "MiniMaxVideoChunkSlicer": MiniMaxVideoChunkSlicerNode,
    "MiniMaxVideoPatchReassembler": MiniMaxVideoPatchReassemblerNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxDiskVideoStream": "MiniMax H3 Disk Video Stream",
    "MiniMaxPrefixCacheConfig": "MiniMax H3 Continuation Config",
    "MiniMaxPrefixCacheApplier": "MiniMax H3 Continuation Applier",
    "MiniMaxTrimPrefix": "MiniMax H3 Trim Prefix (AV Master, Zero Flicker)",
    "MiniMaxTrimPrefixLatent": "MiniMax H3 Trim Prefix Latent (AV Master)",
    "MiniMaxLongVideoStitcher": "MiniMax H3 Long Video Stitcher (AV Seamless)",
    "MiniMaxCacheMonitor": "MiniMax H3 Cache Telemetry Monitor",
    "MiniMaxSaveLatent": "MiniMax H3 Save AV Latent (Standalone)",
    "MiniMaxLoadLatent": "MiniMax H3 Load AV Latent (Standalone)",
    "MiniMaxClipBinSaver": "MiniMax H3 Clip Bin Saver (Media Pool)",
    "MiniMaxClipBinPicker": "MiniMax H3 Clip Bin Picker (Gallery Loader)",
    "MiniMaxClipBinTreePicker": "MiniMax H3 Clip Bin Tree Picker (Lineage Graph)",
    "MiniMaxSafeVAEDecode": "MiniMax H3 Safe VAE Decode (Video)",
    "MiniMaxSafeVAEDecodeAudio": "MiniMax H3 Safe VAE Decode (Audio)",
    "MiniMaxVideoChunkSlicer": "🎬 MiniMax Video Chunk Slicer",
    "MiniMaxVideoPatchReassembler": "🧩 MiniMax Video Patch Reassembler",
}


