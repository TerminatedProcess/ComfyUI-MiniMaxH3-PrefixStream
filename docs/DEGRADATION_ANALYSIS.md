# Skin Spots and Flat-Background Mottling: Causes and Verification Path

The reported symptom is spots appearing on skin and mottling appearing on flat-color backgrounds. This should first be checked as feedback accumulation of spatial texture error; the symptom alone is not enough to blame the VAE, quantization, or any single frequency band, and fixing the seam must not be mistaken for fixing the texture.

## How the error propagates

A local approximation helps: `next-clip error ≈ A × historical error + this round's new error`. Copying the latent avoids repeated VAE encoding, but the copied content may already contain mottling. A hard mask guarantees these values stay unchanged; it does not make the model recognize and remove them. Whether `A` amplifies the error depends on the model, the conditioning, and the sampling, and must be verified with multi-clip generation.

Pinning the original image mainly supplements the long-term appearance conditioning; it cannot guarantee that the skin or background detail at every location is restored. In particular, when the current workflow already supplies the same original image every round, adding the same anchor again cannot be counted as a new image-quality fix.

[Self Forcing](https://arxiv.org/abs/2506.08009) and [Stable Video Infinity](https://arxiv.org/abs/2510.09212) treat the gap between clean training history and error-laden generated history as the core problem, and address it through training. This supports the direction that "errors in generated history need to be handled", but it does not mean the corresponding methods have been adapted to or verified on this plugin's H3 model.

## Item-by-item checks

| Candidate cause | Current evidence and limits | How to tell apart |
| --- | --- | --- |
| Historical mottling reused as conditioning | The plugin copies and freezes the generated tail; this is a definite data path, but the degree of amplification is unknown | Branch from the same clean clip and compare flat-color regions across 5 or more clips |
| Few-step distilled model adds texture bias each round | May combine with a history-distribution mismatch; not yet measured on the user's model | Fix the source clip, references, and seed, and compare models each run with its own recommended sampling configuration; do not casually add steps to a four-step LoRA and claim equivalence |
| Motion/depth references misaligned in time | The prefix and the references may call for different motion; this is not proven by the spots themselves | For a 124-frame clip with a 22-frame overlap, the next round's reference starts at frame 102, not 124; RGB, Depth, and Audio use the same window |
| Different VAE decoding context | An identical prefix latent does not guarantee identical pixels under a different decoding history | Compare the decoded output of the original clip's end with the frozen prefix of the new clip, and check whether the error is concentrated at the head only |
| Mottling from encoding or display | MP4 compression and scaling can alter flat regions | Compare the decoded PNG and the final MP4 of the same frame; if the PNG already has mottling, it cannot be attributed to video encoding alone |
| Brightness matching or sharpening amplifies mottling | The Stitcher applies gain/blending near the seam, which cannot explain all later texture | Compare the PNG before the Stitcher with its output; do a single-variable control with brightness matching off |
| Quantization amplifies small prediction bias | May affect model predictions, but no evidence confirms it as the current root cause | Compare model precision with all other parameters equal; the plugin does not enable the DiT KV cache, so this cannot be attributed to the plugin's FP8 KV |

## Verifiable experiment entry points in this round

### 1. Allow small corrections to the inherited prefix

Config adds `video_context_denoise`, default **0**, which keeps the original hard-freeze behavior.

- `0`: the video prefix mask is 0, fully protected.
- Greater than `0`: the video prefix uses a native soft mask with that value, and the rest of the new content stays 1. The audio mask is independent.
- H3 rounds masks up to a granularity of `1/256`; for example the token mask for `0.06` is actually `0.0625`.

This is an experiment that lets the model correct the historical conditioning, not an image-quality-verified despotting algorithm. You can run a single-variable comparison of `0 / 0.03 / 0.06`; which one is better cannot be promised in advance. A soft mask may also introduce seam differences, motion drift, or blur. The native sampler integration check verifies that it genuinely enters H3's mask and Euler sampling, so it is not a parameter without real effect.

### 2. Use a correction model only on continuation clips

The Applier adds an optional `continuation_model`: with no historical clip it keeps using `model`, and only when there is a `context_latent` does it use `continuation_model`. To connect it, produce the correction model with the native `LoraLoaderModelOnly`, then connect it to this slot; the Applier's model output must be connected into the actual sampling chain.

This provides an entry point for LoRAs trained against generated-history error. It does not modify the DiT, and it does not download or load weights automatically.

A member of the H3 community published the [H3 Anti-Burn LoRA](https://huggingface.co/Imagineer13/H3-Anti-Burn-LoRA), aimed at the phenomenon of skin texture getting coarser round after round during continuation. The author asks that it be used only on continuation clips, and reports both improvement and the possibility of over-smoothing. These are the author's experimental results and have not been verified on the user's current checkpoint, turbo setup, and workflow; it cannot be directly claimed to have solved this project's skin mottling.

### 3. Check whether local texture is intensifying

`tools/analyze_texture_drift.py` is added. It reads the original exported PNGs and measures the luminance and chrominance spatial-frequency-band energy of the same ROI, over wavelengths of `2–8`, `8–32`, and `32–128` pixels. It first removes the linear lighting gradient, then applies a Hann window and takes spectrum statistics.

```powershell
python tools/analyze_texture_drift.py clip1.png clip3.png clip5.png --roi 20 20 180 180
```

The coordinate order is `LEFT TOP RIGHT BOTTOM`. Prefer a still, flat-color background; for skin, use the same body part with a similar pose and lighting. Skin ROIs with a moving camera or misalignment are not suitable for direct comparison.

This tool does not filter, retouch, or output a quality score. Stronger mid-band energy may be mottling or may be natural detail; energy dropping in every band may also just mean the image became blurry. The judgment must combine manual inspection, edge detail, and motion continuity.

## Comparison order

Branch from the same clean full AV latent of the first clip and run at least 5 clips. All branches use the same per-clip seed sequence, prompts, reference windows, model, and sampling configuration; save the PNGs before the Stitcher and the full latents.

1. Baseline: native hard prefix, `video_context_denoise=0`, no correction model connected.
2. Change only the overlap length: compare 22 and 39 frames. A shorter overlap reduces the content inherited per round and also reduces the number of continuations needed for a fixed video length, but may lose continuity.
3. Fix a reasonably good length and compare only `video_context_denoise=0/0.03/0.06`.
4. Restore the hard prefix and add only the correction LoRA, first separating the effect of the LoRA itself. The applicable range and strength should follow the author's notes and be tested in practice.
5. Combine them only after each one is confirmed effective individually. The effect of changing several things together cannot be attributed to any single fix.

Preserve real skin texture, clothing folds, and contours; do not use a flatter background or smoother skin as the only criterion of success.

## Approaches not adopted for now

- Do not force the current latent's mean, variance, or low frequencies to match the first frame. Latent channels carry mixed semantics and are not RGB; changes in pose, composition, and lighting also change the statistics.
- Do not use Gaussian blur, sharpening, or retouching followed by re-encoding and continuation by default; these may hide mottling while losing detail or introducing new VAE feedback error.
- Do not copy attention frequency-domain separation directly. [FreqForcing](https://arxiv.org/abs/2607.27110) studies spectral drift and attention frequency-domain handling on other autoregressive video models; that does not equal low-pass filtering the H3 latent.
- Do not periodically reset into independent clips by default; it may reduce the dependence on history, but it breaks motion and shot continuity.

## Verified and unverified

Unit tests verify parameter passing, that the default hard mask is unchanged, that video and audio are independent, continuation-model routing, and the response of the frequency-band measurement to linear lighting and synthetic texture. The native runtime check uses the real H3 mask logic and four-step Euler, but the denoiser is a test stand-in.

A real multi-clip generation with H3 weights loaded has not been completed, and not enough long chains under identical conditions have been obtained to prove how much the skin mottling improves. This round therefore delivers experiments and diagnostic capability aimed at the symptom, not the conclusion that "long-video degradation is cured".

## Implementation convergence: reduce implicit conditioning changes first

Further inspection found that automatically converting a generated first frame, or first-frame keyframe, into a separate image reference lacks image-quality evidence and changes native H3's conditioning layout and temporal coordinates. It cannot be treated as a reliable anti-degradation mechanism, and this default behavior has now been removed.

The implementation keeps only three responsibilities:

1. **Prefix geometry and native masks**: copy the AV tail exactly and save the cycle phase. Hard protection by default, with no frequency-domain modification, normalization, or implicit re-encoding.
2. **Complete transfer of native image references**: save all user-supplied native image references, not just the first. A newly supplied current reference takes priority; when absent, the historical reference set is restored; only an explicit `identity_latent` adds a new reference. Known native ref2va conditioning is left as it is.
3. **Explicit, independent experiments**: the soft prefix and the continuation correction model remain comparison entries that are off by default, and are not bundled with the native path.

The reference-management logic is centralized in `engine/continuation_state.py`; the nodes only call into it and pass data along, and keep no global model cache. Multi-image references are saved as independent tensors in safetensors plus a small JSON manifest, to avoid losing multi-view information; old single-anchor files can still be read, but no guess is made about whether they are original images or generated frames.

The native runtime check now also runs `MiniMaxH3Model.forward`'s output-mask scaling and `CONST.calculate_denoised`'s Flow conversion, then goes into the real `KSamplerX0Inpaint` and Euler; only the network's `_forward` is a fixed-velocity test stand-in. A soft mask is not "correction strength in the same proportion", so 0.06 must not be interpreted as a calibrated 6% image-quality fix.

This direction reduces the chances of the plugin introducing extra conditioning-distribution changes and establishes a reproducible native baseline; it still cannot replace training a model against generated-history error, and has not been shown to eliminate skin mottling.

## Revision after the 22-frame noise injection showed little benefit

The user reported that the actual configuration was noise injection on with a 22-frame context. Inspection found that the previous version restored the two latent steps corresponding to the last 5 frames to their historical original values; this restores them together with the existing texture bias and may cancel the intervention closest to the hand-over. It protects the hand-over, but cannot be treated as a verified anti-degradation strategy.

The current version uniformly ramps over the whole context from 0.4 by cosine down to 0 at the last frame, leaving only the last frame before encoding noise-free, and no longer forces the old latent of the last 5 frames back. This guarantee applies only to the input pixels; the temporal VAE mixes neighboring frames, so it cannot promise that the newly generated frames are free of mottling.

Directly replacing the original z with `E(noisy D(z))` also carried the VAE's normal decode/encode error into the next round. The current version uses a paired difference:

```text
x = clean context selected from the full decode D(z)
Δz = E(x with ramped noise) - E(x)
new context = original corresponding latent + Δz
```

When no noise is injected and the encoding is deterministic, Δz is 0, so even if the VAE's clean round-trip is biased, the output stays the original latent. This is a property the tests can verify. It only separates the baseline encoding error from the encoding change caused by noise; it is not a derived guarantee of despotting or long-term stability, and the noise response itself may still cause color or detail changes.

The implementation adds one historical decode and two context encodes, with no new UI parameters. The log records the RMS of Δz and of the original latent, to check the actual magnitude of the intervention; the size of the RMS is not a quality score. Starting from the same clean first clip, compare noise injection off and on, saving the intermediate PNGs, latents, and audio, and observe the skin, flat backgrounds, motion continuity, and sound over at least several continuations.

The regression tests cover all frame-count tiers, zero noise cancelling the encoding baseline, the 22-frame tail no longer being overwritten by old values, and the original references and audio protection. The image-quality benefit under real network weights has not been verified, and the number of tests cannot substitute for the user's generation results.

## Why video noise injection may affect the sound

The code adds noise only to the video pixels/latent; the audio latent receives no random noise. But H3 is a joint audio-visual model, and the new audio prediction reads the changed video context, so there is no guarantee that the new audio stays entirely unchanged when the conditioning changes.

Two further confirmable seam risks were also fixed:

- The previous audio feathering released part of the audio at the boundary to be regenerated. The new default is now 0, and when reference noise is on the audio prefix is also forcibly hard-protected.
- The previous equal-power fade, on identical, in-phase overlapping sound, gave a weight sum of up to sqrt(2), adding about 3 dB of peak and possibly triggering later clipping. It is now a cosine fade whose weight sum is constantly 1; the tests use same-source high-amplitude signals and sine waves to verify no gain, no clipping, and no change in duration.

These two risks do not mean the source of the noise in the user's recording has been confirmed. If the decoded audio of the new clip already has noise before entering the Stitcher, fixing the stitching gain cannot solve it. To preserve the original sound strictly, the final video should use the original audio track directly, rather than requiring the jointly generated audio to stay identical sample by sample.

## Overall sound distortion and muddiness in continuation clips

The user further confirmed that the overall quality of voices, music, or sound effects degrades, not just pops at the seam. Changing the default to 39 frames cannot be considered a solution to this problem. The short history of 5 frames / 8 ticks and duration rounding are additional limitations; 39 frames / 65 ticks removes the duration rounding of that tier, but does not prove that the quality of new audio recovers after the history is frozen.

The user's current report is native 20 steps with `reference_noise` off, with audio quality degraded in both Masked Prefix and Native Audio Guide. So this problem should not be attributed to enabling video noise injection, nor can an assumption about Turbo/few steps replace the investigation. Both modes bring in the generated historical audio; the shared path still needs isolated verification.

Checking the current data path: the historical audio latent is copied directly, without a decode-and-re-encode; the default Masked Prefix sets the audio mask of the copied region to 0 and the new region to 1; Native Audio Guide instead uses the same historical window as an independent audio guidance condition, with the target audio mask all 1. What both paths change is the conditioning the model receives and the way it is denoised; the prefix values staying unchanged alone cannot establish that the new audio quality is acceptable. The native audio scale and the separate sigma schedules of video and audio also take part in the frozen-region injection, so check the ComfyUI actually running, not only the plugin.

The Stitcher's default fade window is 15 ms; when there is overlapping context, the new clip's main body is only trimmed/joined, with no filtering, resampling, or normalization. A regression with stereo high-frequency synthetic signals at both the 5 and 39-frame tiers was added, verifying that the main body is unchanged sample by sample. This rules out the explanation that the stitching function low-pass filters the whole main body; it cannot rule out the input audio, other export nodes, or distortion from the real model's generation.

Using the same full first-clip AV latent, prompt, reference images, seed, and sampling settings, compare in the following order:

1. Fix 39 frames, feather=0, Match Video Handover, separately save the lossless audio after the audio VAE decode and before Trim/Stitcher, and listen to the continuation main body. If it is already muddy at this point, look at the generation chain first; if it is clear, compare the final packaging and player path.
2. Keeping other settings, compare Masked Prefix with Native Audio Guide. The latter removes audio freezing at the code level, has no listening evidence on the user's current model yet, and stays an optional experiment.
3. If reference_noise is on, turn off only that option and compare again, to separate the effect of changed video conditioning on the joint audio prediction.
4. If using a Turbo/few-step LoRA, step skipping, or continuation_model, compare each against its corresponding base configuration. The example workflow containing a Turbo LoRA does not mean the user's current configuration is confirmed to use it; it cannot be directly identified as the root cause, and the recommended sampling parameters of different models must not be mixed and then attributed to a single setting.

The current Python environment has no importable ComfyUI runtime and has not loaded H3 weights to complete these generations and listening tests; having obtained the user configuration above, same-source audio results and the actual ComfyUI version are still needed to confirm the root cause. The existing unit tests and stand-in denoiser tests prove the data path, not the audio quality.
