# ComfyUI-MiniMaxH3-PrefixStream User Guide

This plugin organizes multi-clip MiniMax H3 generation into a stable long-video continuation workflow. After each generation, the clip can be archived to the visual **Clip Bin** media library; next time, pick any historical shot from the gallery as context to continue generating or to create a new branch.

The default scheme is **Native Masked AV**: the canonical tail of the previous clip's audio-visual latent is copied to the head of the next clip, and ComfyUI's native video/audio denoise masks protect each stream separately. `Safe Native` is the compatibility fallback for short clips or setups without native AV-mask support.

---

## 1. Installation and Prerequisites

1. Place this repository in ComfyUI's `custom_nodes` directory:

   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream.git
   cd ComfyUI-MiniMaxH3-PrefixStream
   pip install -r requirements.txt
   ```

2. Use a recent ComfyUI build that includes MiniMax H3 audio-visual mask support. `Native Masked AV` depends on ComfyUI's H3 AV-mask implementation; if the runtime reports missing support, update ComfyUI first, then fully restart the backend.
3. Restart ComfyUI and force-refresh the frontend in the browser with `Ctrl + F5`. The nodes are under the `MiniMaxH3/PrefixStream` and `MiniMaxH3/ClipBin` categories.

---

## 2. Core Concepts

```text
Previous full AV latent → take the canonical tail as context
                                  │
New H3 target latent ─────────────┼→ Continuation Applier
                                  │       │
                                  │       ▼
                                  │   Native H3 sampling
                                  │       │
                                  │       ▼
                             Decode → Trim Prefix removes the overlapping head → save / compose
```

- **Context**: the full joint audio-visual `LATENT` output by the previous clip's sampler. MiniMax H3 packs video and audio into the same pink latent port, so you do not need to split them into two wires.
- **Target**: the target `LATENT` for the new clip, created by the native H3 workflow, usually from `MiniMaxH3ReferenceToVideo`.
- **Overlapping prefix**: to preserve continuity, the head of the next clip keeps the previous clip's context. After sampling, use `MiniMax H3 Trim Prefix` to cut this part off before saving the final clip or compositing externally.
- **Clip Bin**: stores a clip's latent, preview images, shot tag, rating, prompt, and parent shot ID. It is a visual selector for continuation sources, not a video stitcher.

---

## 3. Node Reference

### 1. `MiniMax H3 Continuation Config`

This is the only configuration node where you choose the continuation strategy.

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `cache_mode` | `Native Masked AV (Recommended)` | Default scheme. Uses ComfyUI's native video/audio masks to protect the context copied to the head of the target. `Safe Native (Fallback)` is for compatibility workflows or cases where native masks are unavailable. |
| `continuation_frames` | `39` | Supports `5/22/39/56/.../192`, in steps of 17 frames. 22 frames corresponds to 7 video latent steps and 37 audio ticks, matching the official nodes' continuation scheme; 39 frames corresponds to 12 and 65. |

Start with the default `Native Masked AV + 39`. A longer context gives more continuity reference, but the target clip must be long enough to hold it.

### 2. `MiniMax H3 Continuation Applier`

Insert it into the native H3 model, conditioning, and sampling-latent chain.

| Slot | How to connect |
| :--- | :--- |
| `model` | Native H3 model output. |
| `conditioning` | Native positive conditioning output, e.g. the positive conditioning from `MiniMaxH3ReferenceToVideo`. |
| `cache_config` | Connect `MiniMax H3 Continuation Config`. |
| `context_latent` | The previous clip's full H3 joint audio-visual latent; leave empty for the first clip. You can connect the Clip Bin Picker's `latent` output. |
| `target_latent` | The new clip's native H3 target latent, usually from `MiniMaxH3ReferenceToVideo`. |
| `vae` | Connect the H3 video VAE only when Config's `reference_noise` is on. Unused when it is off. |
| `continuation_model` | Optional. A model used only for continuation clips, e.g. a model with a correction LoRA loaded through the native LoRA node; the first clip still uses `model`. |
| `identity_latent` | Optional fixed-appearance reference: the latent of the original image encoded by the H3 VAE, or the full latent of the first clip (only its first frame is used). Older assets can have their original reference reconnected here. |

Output connections:

The legacy Applier's `anchor_latent`, `context_video_latent`, `anchor_video_latent`, `context_audio`, and input-side `session` have been removed. When you refresh the frontend and load a workflow, these old slots are cleaned up automatically; historical audio parameters are also set uniformly in Config. The output-side `session` is kept for trimming and monitoring.

- `model`, `conditioning`: connect back into the native sampling chain.
- `masked_latent`: connect to the sampler's `latent_image` input.
- `session`: connect to `MiniMax H3 Trim Prefix`; you can also connect it to `MiniMax H3 Cache Telemetry Monitor` to see the context actually protected this time.

For the first clip, with no `context_latent`, the node passes the target latent through directly and creates no protected prefix. If the source or target clip is too short for Native Masked AV, the node automatically falls back to `Safe Native` and logs the reason in the ComfyUI console.

**Reference noise switch**: Config's `reference_noise` is off by default. When on, every tier follows a cosine ramp from 0.4 down to 0 at the last frame, according to the actual length. The 5-frame tier is roughly `0.4 / 0.3414 / 0.2 / 0.0586 / 0`; longer tiers such as 22 frames also leave only the last frame noise-free, and no longer force the old latent of the last 5 frames to be written back. The temporal VAE mixes information across neighboring frames, so this only guarantees that the last frame is noise-free before encoding; it is not a guarantee that the final generated frames are noise-free.

Noise injection now uses paired encoding: `output context = original context latent + encode(noisy pixels) - encode(clean pixels)`. The repeated encoding of the clean context by the same VAE is subtracted as a baseline, which avoids directly replacing the original latent with a re-encoded one. If the injected noise is zero and the encoding is deterministic, the two encodings are equal and the output stays the original latent; this property does not mean that an image-quality improvement has been verified.

With `Native Masked AV`, connect the H3 video VAE to the Applier's `vae`, and use the previous clip's full sampler output as `context_latent`. Each continuation adds one decode of the historical clip and two encodes of the selected context, so it takes longer than the previous single encode. The log records the actual latent change and the RMS of the original signal, to help check whether the pixel noise was largely filtered out by the VAE. The first clip has no history, so no noise is injected and no VAE is needed. Noise injection on trimmed latents is not currently supported. The original character references, the historical latent, and the video freezing logic are unchanged.

**Audio hand-over**: the new default for `audio_feather_ticks` is 0. When reference noise is on, even if an older workflow saved 2, the audio prefix is fully hard-protected so the audio at the hand-over is not regenerated. The Stitcher uses a cosine crossfade whose weights sum to 1, preventing same-source overlapping audio from being boosted and clipped. H3 still generates the following audio and video jointly, so the video context may influence the newly generated audio; these protections do not guarantee that later audio is identical to what it would be with noise off. If you need the original audio unchanged, use the original audio track directly at the final assembly stage.

As long as the source clip has at least 5 frames and the target is longer than 5 frames, the node shortens the overlap and keeps the native mask, rather than falling back to keyframe guidance because there are fewer than 39 frames. A 5-frame target has no new content to continue, and still takes the compatibility path.

### 22-frame latent continuation compared with the official nodes

For a 124-frame clip, the official node combination takes the last 7 steps of the previous clip's video and the last 37 ticks of its audio, and places them before step 7 and tick 37 of the target respectively; the denoise masks of these two prefixes are 0 and the rest are 1. With `Native Masked AV`, `continuation_frames=22`, `Match Video Handover`, and `audio_feather_ticks=0`, the plugin reproduces this set of tensor operations. The 39-frame option and the defaults of older workflows are kept.

Previously the plugin only accepted `39/90/141/...`, where audio and video durations need no rounding, so short clips could fall back to a keyframe-guidance-only Safe Native; that mode does not freeze the prefix in the generated region and cannot provide the same protection. All H3 grids are now supported, and the phase-alignment formula of the compatibility path, the actual-length trimming at session commit, and the issue where rounding each end of a short audio context separately could copy one extra tick have been fixed.

The mask only protects the copied context; it cannot guarantee that newly generated regions will not drift in identity, texture, or color. For motion transfer, keep connecting the original character reference image and the original motion/depth reference for the corresponding time range in every round; relying only on the previous generated clip passes the previous round's deviation on as the next round's condition. This is generation feedback error and has nothing to do with KV-cache quantization: neither mode currently enables the DiT KV cache.

For the next round's `context_latent`, connect the sampler's full AV output. Decode fully first, then trim the IMAGE/AUDIO for the final clip, avoiding the feedback loss of decoding and re-encoding. `Trim Prefix` now records the trimmed video cycle position and the absolute audio offset; this state is saved and loaded with standalone AV files and the Clip Bin, and the continuation applier uses it to pick the true tail. Older files that were already trimmed but lack this metadata cannot recover the original phase; use the full source latent instead. When a raw latent is trimmed repeatedly, the trim rounds up to the actual latent boundary and the audio is trimmed at that same boundary, so the length may differ from an exact trim in pixel space.

### Pin the original references to reduce round-by-round error propagation

The whole set of native `minimax_refs` image references is now kept and carried as `minimax_identity_refs` along with the sampled latent, standalone AV files, and the Clip Bin. When the current conditioning already provides image references, they are left as they are and the saved reference set is updated; only when none are provided is the previous clip's saved image reference restored. This recovers missing multi-view appearance information without forcibly appending old references when you deliberately change the character or scene.

If skin spots or flat-background mottling still intensify round after round, you can use Config's experimental parameter `video_context_denoise` (default 0) to run a small prefix-correction comparison; it changes the native video prefix mask, may harm continuity, and must not be treated as a verified image-quality fix. For the cause analysis, how to connect a correction model, and local frequency-band diagnostics, see [Skin and Background Mottling Analysis](DEGRADATION_ANALYSIS.md).

`identity_latent` means explicitly adding an image reference; identical content is not added twice. The first frame, or first-frame keyframe, of a generated clip is no longer converted to a `ref_img` by default: that would change the conditioning structure and could treat existing mottling as a new appearance reference. A single `minimax_identity_anchor` in an old file can still be read, but its origin is unclear, so it is not injected automatically; connect `identity_latent` explicitly if you need it. For ref2va workflows that already keep the original image references unchanged every round, do not expect improvement from adding references repeatedly. Motion and depth references still need to be updated for the current time range.

The regression tests cover tensor equivalence with the official 22-frame scheme, continuation equivalence between full and trimmed sources, repeated trimming, multi-image reference restoration, current references taking priority, and state round-trips through standalone files and the Clip Bin. `tests/check_native_continuation.py` checks prefix protection using the native H3 mask, output velocity scaling, Flow conversion, and a four-step Euler; the network's internal output is a test stand-in and no H3 weights are loaded. The actual size of any image-quality improvement still needs confirmation by real multi-clip generation comparisons.

### 3. `MiniMax H3 Trim Prefix (AV Master, Zero Flicker)`

After a continuation clip is sampled, use it to remove the duplicated head. Trimming in **decoded image and audio waveform space** is recommended, as it avoids the flicker or color shift that another VAE decode would cause.

| Input | Recommendation |
| :--- | :--- |
| `images` | Connect the fully decoded frames of the current clip. |
| `audio` | Connect the fully decoded audio of the current clip. |
| `session` | Connect the Continuation Applier's `session` output; with `trim_frames=0`, the actual protected frame count of this run is used automatically. |
| `trim_frames` | Keep `0` for automatic trimming; fill it in manually only when using the node standalone, without a session. |
| `latent` | Optional. Connect it only when you need to trim the latent; do not use it as a substitute for pixel/audio trimming. |

The outputs `trimmed_images` and `trimmed_audio` are for saving or passing to a video composition node. `trimmed_latent` has content only when `latent` was provided.

### 4. `MiniMax H3 Clip Bin Saver (Media Pool)`

Archives a generation result into the project's Clip Bin for later visual selection and hand-off.

- Required: `latent`, `project_name`, `shot_tag`, `rating`.
- `shot_tag` is a free-text label, e.g. "Rainy night entrance" or "Take 2"; leaving `Auto` generates automatic numbering such as `Shot 1`, `Shot 2`.
- Connecting `images` and optionally `audio` is recommended, so the Clip Bin can generate first/last preview cards and automatically encode a packaged video.
- `video_file_name`: connect the Filenames output of a composition/save node (such as `VHS_VideoCombine`), and the actually generated MP4 is automatically copied into that shot's asset package.
- `save_video`: defaults to `True`. When on, a passed-in video file name is archived automatically; if none is passed but `images` is connected, `video.mp4` is encoded automatically, making the asset package a truly self-contained media pool holding the latent and the finished audio-visual output.
- Optionally connect `prompt` and `parent_clip_id` to record the prompt and the multi-branch lineage.

For the next clip to continue properly, save the sampler's **full** joint AV latent; the preview images can use the trimmed `trimmed_images`.

### 5. `MiniMax H3 Clip Bin Picker (Gallery Loader)`

Browses and loads clips from the Clip Bin as a gallery, with full audio-visual interaction.

- `project_name`: choose the project's Clip Bin.
- `mode`: `Auto` acts as a first clip when the bin is empty and hands off automatically when it has assets. `Force Initial` forces a new first clip; `Strict Chaining` raises an error directly when no usable source exists.
- `filter_rating`: filter candidate shots by star rating.
- `clip_selection`: use `latest` to automatically select the newest clip, or fill in `clip_id` / `shot_tag` to select a specific historical shot.
- **New dynamic audio-visual interaction**:
  - **Hover-to-Play**: moving the mouse onto a card that has a video automatically plays a muted looping preview, and restores it when the mouse leaves;
  - **Full-featured audio-visual popup (Modal Player)**: click the `▶ MP4` badge on a card or the play button in the middle of the image (or double-click the card) to open a playback popup with sound control, a draggable timeline, the full prompt and shot parameters, and a one-click "Set as current continuation source";
- Connect the `latent` output to the Continuation Applier's `context_latent`; `tail_frame`, `first_frame`, and `prompt` can serve as reference or prompt material for the next clip; connect `clip_id` to the next Clip Bin Saver's `parent_clip_id`.

### 6. Other helper nodes

| Node | Purpose |
| :--- | :--- |
| `MiniMax H3 Cache Telemetry Monitor` | Reads `session` and outputs the current mode, clip index, and actual protected frame count. |
| `MiniMax H3 Save AV Latent (Standalone)` | Saves the full H3 joint AV latent as safetensors. |
| `MiniMax H3 Load AV Latent (Standalone)` | Loads a joint AV latent from a historical safetensors file. |
| `MiniMax H3 Safe VAE Decode (Video)` | Can safely handle an empty context latent in first-clip mode. |
| `MiniMax H3 Safe VAE Decode (Audio)` | Can safely handle an empty context latent in first-clip mode. |

---

## 4. Recommended Workflow

### First clip

1. Keep your existing MiniMax H3 model, prompt, target latent, sampling, and decoding nodes.
2. Set `Continuation Config` to `Native Masked AV (Recommended)` and `39`.
3. Leave the `Continuation Applier`'s `context_latent` empty; connect the native target latent to `target_latent`, then connect `masked_latent` to the sampler.
4. After sampling, decode the full images and audio; connect them and the `session` to `Trim Prefix`. The first clip has no overlap, so the trim node leaves the content unchanged.
5. Connect the sampler's full latent and the trimmed preview images to `Clip Bin Saver` to save the first clip.

### Continue with the next clip or create a branch

1. In `Clip Bin Picker`, choose the project, the rating filter, and the shot to continue from; `latest` selects the newest clip automatically.
2. Connect the Picker's `latent` to the Applier's `context_latent`, and `clip_id` to the Saver's `parent_clip_id`.
3. Keep using the native H3 workflow to produce a new `target_latent`, and connect it to the Applier's `target_latent`.
4. After sampling, decode the same way as for the first clip, then use Trim Prefix to cut the overlapping head automatically according to `session`.
5. Archive the new clip. You can then continue from any historical clip again, so branches are possible rather than only linear continuation.

For the final video composition, use your existing ComfyUI video composition nodes or an editing application; this plugin is responsible for outputting, for each clip, content with the overlapping head already removed and audio and video in sync.

---

## 5. FAQ

### Why does the config node have only two options?

The interface is deliberately simplified. Creators only need to decide the continuation scheme and the visible video context length; legacy implementation details such as cache dtype, device, and anchor frames are no longer exposed.

### Why is `shot_tag` a text box?

It is a free-form label for a shot, used for Clip Bin search and storyboard notes rather than a fixed number. If you do not need to fill it in, just leave `Auto`.

### Why does Native Masked AV report missing support?

Update ComfyUI to a version that includes MiniMax H3 AV-mask support, fully restart the backend, and refresh the browser with `Ctrl + F5`. Short source or target clips automatically use `Safe Native`.

### Why don't I need to connect the video and audio latents separately?

MiniMax H3 in ComfyUI uses a joint AV `LATENT` that packs video and audio together. The continuation applier node splits, processes, and repacks them internally; you only need to connect one latent port.

### How do I reduce VRAM usage?

Start with a `39`-frame context, then lower the resolution, target duration, or sampling steps as needed, and avoid loading models you do not use.

---

## 6. Acknowledgments and References

1. **[ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context)** by **[@NikoDemon80](https://github.com/NikoDemon80)**
   - For their exploration of and inspiration on MiniMax H3 keyframe anchoring, VAE spatiotemporal phase-grid alignment, audio-visual head trimming, and temporal scaling.
2. **[Herrgotts-H3-Infinite-Continuation-Suite](https://github.com/HerrgottMargott/Herrgotts-H3-Infinite-Continuation-Suite)** by **[@HerrgottMargott](https://github.com/HerrgottMargott)**
   - For the ideas on Native Masked AV, exact audio-visual context boundaries, and independent audio protection.


### 7. `MiniMax Video Chunk Slicer` (Long-Video Smart Slicing Workbench)

Built for segment-wise repainting, retouching, and hand-off editing of long videos (over 15 seconds, even multi-minute films). It features **on-demand lazy-loaded streaming slicing** (no VRAM/RAM blow-up) and provides **cross-clip visual continuity reference outputs**:

| Output port | Type | Description |
| :--- | :--- | :--- |
| `chunk_images` | `IMAGE` | The frame sequence of the current slice to be edited (shape `[B, H, W, 3]`). |
| `chunk_audio` | `AUDIO` | The audio waveform, aligned strictly at the sample level with the current slice. |
| `slice_context` | `SLICE_CONTEXT` | The temporal stitching context passed to the downstream `MiniMaxVideoPatchReassembler`. |
| `video_info` | `VHS_VIDEOINFO` | A video-spec dictionary compatible with VideoHelperSuite. |
| `timeline_preview` | `IMAGE` | A timeline progress-bar card that can be connected directly to `PreviewImage`. |
| `prev_last_frame` | `IMAGE` | **[Smart reference] Last frame of the previous clip**: a single image `[1, H, W, 3]`. Prefers the previous clip's edited result automatically and falls back smoothly to the original when it has not been edited (100% compatible with older workflows). |
| `prev_ref_frames` | `IMAGE` | **[Smart reference] Tail frame sequence of the previous clip**: a multi-frame sequence `[N, H, W, 3]`. Used for motion continuation or context-prefix constraints. |
| `prev_edited_last_frame` | `IMAGE` | **[New] Last frame of the previous clip's result (after model processing)**: strictly extracts the last frame of the previous clip's finished output **as generated by the model**! Intended as the first-frame reference for downstream image-to-video (I2V) or style transfer, keeping character outfits and art style fully continuous across hand-offs! Falls back gracefully for the first clip or when nothing has been written back yet. |
| `prev_orig_last_frame` | `IMAGE` | **[New] Last frame of the previous clip of the original video (unprocessed)**: strictly extracts the **tail frame of the original video's previous clip**, untouched by any model! Intended for ControlNet, skeleton poses, optical-flow matching, or original motion reference. |
| `prev_edited_ref_frames` | `IMAGE` | **[New] Tail frame sequence of the previous clip's result (after model processing)**: a multi-frame sequence `[N, H, W, 3]`. A multi-frame video hand-off reference after model editing. |
| `prev_orig_ref_frames` | `IMAGE` | **[New] Tail frame sequence of the previous clip of the original video (unprocessed)**: a multi-frame sequence `[N, H, W, 3]`. The original video's multi-frame motion and background sequence. |

**Key parameters and optional inputs:**
- `optional_prev_chunk_result` (optional input): if you obtained the previous clip's generated result in ComfyUI through an external cache or a standalone node, you can connect it to this port, and the slicer will prefer extracting the tail frame of this input as the result reference.
- `optional_first_frame_ref` (optional input): to specify an external custom first frame for the first clip (such as a particular character illustration or reference artwork), connect it to this port.
- `prev_ref_frames_count`: the number of frames when outputting the multi-frame reference sequence (default `16`).
- `first_chunk_ref_mode`: the fallback strategy when the first clip has no preceding clip:
  - `Current Chunk First Frame` (recommended): automatically takes the first frame of the current clip, so the first clip can also run through the image-to-video chain smoothly without manually switching branches.
  - `Black / Zero Frame`: outputs a black still frame.

---

## Disk-Backed Long Video (Low Memory)

The new `MiniMax H3 Disk Video Stream` node depends on FFmpeg being on PATH.

1. Connect the current clip's decoded `images` and `audio` to this node; you can connect `session` to trim the overlapping prefix automatically. If the input has already gone through Trim Prefix, leave session unconnected and keep trim_frames=0 to avoid trimming twice.
2. Keep the same `project_name` and `stream_name` for one piece of work. Every node execution appends the current clip; both the first clip and continuations only need the current clip passed in, with no need to accumulate an IMAGE.
3. Keep `export=False` during generation. When finished, use a node with the same names, disconnect images/audio, and set export=True to compose the final MP4; this only exports and does not append the last clip again.
4. Outputs include manifest_path (the clip manifest), video_path (set after a successful export), and total_frames. Files are located in output/minimax_h3_bins/<project>/.streams/<stream name>/.
5. Use a new stream_name for a new piece of work. The same name continues the existing clips; queueing the same images again also appends another copy.

This node joins clips with hard cuts and provides no cross-clip brightness matching or crossfade. When you need those, use the original Long Video Stitcher; the original node outputs the complete IMAGE, so its memory use still grows with total duration. Disk mode keeps only the current decoded clip, converts for encoding in batches of at most 8 frames, uses PCM for intermediate audio, and encodes to AAC uniformly at export. All clips must keep the same frame rate, even resolution, sample rate, and channel count, and audio must be either always present or always absent.

## Error Handling and Storage Constraints

- Audio stitching requires matching sample rate and channel count before and after; a mismatch raises an explicit error, so convert upstream first.
- Safe VAE Decode still returns an empty value for an unconnected first-clip context; an actual decode failure stops and shows the error rather than masquerading as an empty output.
- The asset directory does not accept path-style clip_ids or symlinked directories. The index uses a project-level lock and atomic replacement within one ComfyUI process; do not let multiple ComfyUI processes write to the same project at the same time.
- After updating, restart ComfyUI and press Ctrl+F5 in the browser to load the new Clip Bin script.
