import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

/**
 * MiniMax H3 Video Timeline & Smart Chunk Slicer - High Performance & Clean UI Edition.
 *
 * Solves:
 * 1. Double yellow box confusion: Removed overlapping rangeOverlay layer; single clear chunk highlight.
 * 2. Canvas stutter/lag: Removed heavy setDirtyCanvas and global mousemove listeners, added seek-locks.
 * 3. Instant video preview: Smooth local playback with frame-stepping and loop-chunk capabilities.
 */

// Inject CSS stylesheet
const styleId = "minimax-video-timeline-styles";
if (!document.getElementById(styleId)) {
    const link = document.createElement("link");
    link.id = styleId;
    link.rel = "stylesheet";
    link.type = "text/css";
    link.href = new URL("./video_timeline.css", import.meta.url).href;
    document.head.appendChild(link);
}

function formatTime(seconds) {
    const s = Math.max(0, seconds || 0);
    const m = Math.floor(s / 60);
    const sec = Math.floor(s % 60);
    const ms = Math.floor((s % 1) * 10);
    return `${String(m).padStart(2, '0')}:${String(sec).padStart(2, '0')}.${ms}`;
}

app.registerExtension({
    name: "MiniMaxH3.VideoTimeline",

    async beforeRegisterNodeDef(nodeType, nodeData, appInstance) {
        if (nodeData.name === "MiniMaxVideoChunkSlicer" || nodeData.name === "MiniMaxVideoPatchReassembler") {
            const onNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
                setupTimelineWidget(this, nodeData.name);
                return r;
            };

            const onConfigure = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function () {
                const r = onConfigure ? onConfigure.apply(this, arguments) : undefined;
                this._isConfigured = true;
                // Auto-heal legacy widget values (e.g. if 24 was saved for auto_advance)
                const autoAdv = this.widgets?.find(w => w.name === "auto_advance");
                if (autoAdv) {
                    if (typeof autoAdv.value === "number" || (autoAdv.options?.values && !autoAdv.options.values.includes(autoAdv.value))) {
                        autoAdv.value = "None";
                    }
                }
                if (this._probeVideoImmediate) {
                    this._probeVideoImmediate();
                }
                return r;
            };

            const onConnectionsChange = nodeType.prototype.onConnectionsChange;
            nodeType.prototype.onConnectionsChange = function () {
                const r = onConnectionsChange ? onConnectionsChange.apply(this, arguments) : undefined;
                if (this._refreshTimeline) {
                    this._refreshTimeline();
                }
                return r;
            };

            const onExecuted = nodeType.prototype.onExecuted;
            nodeType.prototype.onExecuted = function (message) {
                const r = onExecuted ? onExecuted.apply(this, arguments) : undefined;
                if (this._onExecutedHook) {
                    this._onExecutedHook(message);
                }
                if (this._refreshTimeline) {
                    this._refreshTimeline();
                }
                return r;
            };
        }
    }
});

function setupTimelineWidget(node, nodeTypeName) {
    // Singleton guard to prevent duplicate widgets and memory leaks
    if (node._timelineInitialized) return;
    node._timelineInitialized = true;

    // Auto-heal legacy widget values
    const autoAdvWidget = node.widgets?.find(w => w.name === "auto_advance");
    if (autoAdvWidget) {
        if (typeof autoAdvWidget.value === "number" || (autoAdvWidget.options?.values && !autoAdvWidget.options.values.includes(autoAdvWidget.value))) {
            autoAdvWidget.value = "None";
        }
    }

    const isSlicer = (nodeTypeName === "MiniMaxVideoChunkSlicer");

    // Container DOM
    const container = document.createElement("div");
    container.className = "minimax-timeline-container";

    // 1. Header
    const header = document.createElement("div");
    header.className = "minimax-timeline-header";

    const titleGroup = document.createElement("div");
    titleGroup.className = "minimax-timeline-title-group";
    titleGroup.innerHTML = `
        <span>${isSlicer ? "🎬 Video Chunk Slicer Workbench" : "🧩 Patch Reassembly Timeline"}</span>
        <span class="minimax-timeline-project-badge" id="project-badge">No Video</span>
        <span class="minimax-timeline-stats-badge" id="stats-badge">0%</span>
    `;

    const btnBar = document.createElement("div");
    btnBar.className = "minimax-timeline-btn-bar";

    if (isSlicer) {
        const nextBtn = document.createElement("button");
        nextBtn.className = "minimax-timeline-btn primary";
        nextBtn.innerHTML = "⏭️ Next Chunk";
        nextBtn.title = "Switch to and jump to the next chunk";
        nextBtn.onclick = (e) => {
            e.stopPropagation();
            advanceChunk(1);
        };
        btnBar.appendChild(nextBtn);

        const nextUneditedBtn = document.createElement("button");
        nextUneditedBtn.className = "minimax-timeline-btn";
        nextUneditedBtn.innerHTML = "🎯 Next Unedited";
        nextUneditedBtn.title = "Find and jump to the next chunk that is unedited or missed";
        nextUneditedBtn.onclick = (e) => {
            e.stopPropagation();
            jumpToNextUnedited();
        };
        btnBar.appendChild(nextUneditedBtn);
    } else {
        const exportBtn = document.createElement("button");
        exportBtn.className = "minimax-timeline-btn primary";
        exportBtn.innerHTML = "🎬 Export Full MP4";
        exportBtn.title = "Encode the patched and stitched long video and audio directly to an H.264 MP4 file in the output directory";
        exportBtn.onclick = async (e) => {
            e.stopPropagation();
            await exportMasterVideo(exportBtn);
        };
        btnBar.appendChild(exportBtn);

        const resetChunkBtn = document.createElement("button");
        resetChunkBtn.className = "minimax-timeline-btn";
        resetChunkBtn.innerHTML = "↩️ Reset Current Chunk";
        resetChunkBtn.title = "Mark the current chunk as unedited so it can be regenerated";
        resetChunkBtn.onclick = async (e) => {
            e.stopPropagation();
            await resetActiveChunk();
        };
        btnBar.appendChild(resetChunkBtn);
    }

    const refreshBtn = document.createElement("button");
    refreshBtn.className = "minimax-timeline-btn";
    refreshBtn.innerHTML = "🔄";
    refreshBtn.title = "Re-detect and sync the video and timeline state";
    refreshBtn.onclick = (e) => {
        e.stopPropagation();
        probeVideo(true);
    };
    btnBar.appendChild(refreshBtn);

    header.appendChild(titleGroup);
    header.appendChild(btnBar);
    container.appendChild(header);

    // Progress Bar Strip
    const progressTrack = document.createElement("div");
    progressTrack.className = "minimax-progress-track";
    progressTrack.innerHTML = `<div class="minimax-progress-fill" id="progress-fill" style="width: 0%;"></div>`;
    container.appendChild(progressTrack);

    // Quick Resolution & Length Presets Bar (for Slicer)
    if (isSlicer) {
        const presetBar = document.createElement("div");
        presetBar.className = "minimax-preset-capsules";
        presetBar.innerHTML = `
            <span style="color:#64748b;font-weight:600;font-size:10px;">⚡ Presets:</span>
            <button class="preset-capsule primary" data-w="1344" data-h="768" data-len="124" title="MiniMax official default (1344x768 / 124 frames / 16:9)">🌟 MiniMax Default (1344x768)</button>
            <button class="preset-capsule" data-w="1280" data-h="720" data-len="124" title="Standard 720p widescreen (1280x720)">720p</button>
            <button class="preset-capsule" data-w="1920" data-h="1080" data-len="124" title="Full HD 1080p (1920x1080)">1080p</button>
            <button class="preset-capsule" data-w="0" data-h="0" title="Keep the original video resolution">Original</button>
        `;
        presetBar.querySelectorAll(".preset-capsule").forEach(btn => {
            btn.onclick = (e) => {
                e.stopPropagation();
                const tw = parseInt(btn.dataset.w, 10);
                const th = parseInt(btn.dataset.h, 10);
                const tlen = btn.dataset.len ? parseInt(btn.dataset.len, 10) : null;
                const wW = node.widgets?.find(w => w.name === "target_width");
                const hW = node.widgets?.find(w => w.name === "target_height");
                const lW = node.widgets?.find(w => w.name === "chunk_length");
                if (wW) { wW.value = tw; if (wW.callback) wW.callback(tw); }
                if (hW) { hW.value = th; if (hW.callback) hW.callback(th); }
                if (tlen && lW) { lW.value = tlen; if (lW.callback) lW.callback(tlen); }
                probeVideo(true);
            };
        });
        container.appendChild(presetBar);
    }

    // 2. Embedded Video Player Box (For Slicer)
    let videoEl = null;
    let loopSelectionEnabled = true;
    let isSeeking = false;

    if (isSlicer) {
        const playerBox = document.createElement("div");
        playerBox.className = "minimax-player-box";

        const viewport = document.createElement("div");
        viewport.className = "minimax-video-viewport";

        videoEl = document.createElement("video");
        videoEl.className = "minimax-timeline-video";
        videoEl.preload = "auto";
        videoEl.playsInline = true;
        videoEl.muted = false;

        const placeholder = document.createElement("div");
        placeholder.className = "minimax-video-placeholder";
        placeholder.innerHTML = "<span>🎞️ Select or upload a video to preview it here</span>";

        viewport.appendChild(videoEl);
        viewport.appendChild(placeholder);
        playerBox.appendChild(viewport);

        // Player Controls Bar
        const controls = document.createElement("div");
        controls.className = "minimax-player-controls";

        const leftGroup = document.createElement("div");
        leftGroup.className = "player-left-group";

        const playBtn = document.createElement("button");
        playBtn.className = "player-btn";
        playBtn.innerHTML = "▶ Play";
        playBtn.onclick = (e) => {
            e.stopPropagation();
            if (videoEl.paused) {
                videoEl.play();
                playBtn.innerHTML = "⏸ Pause";
            } else {
                videoEl.pause();
                playBtn.innerHTML = "▶ Play";
            }
        };

        const prevFrameBtn = document.createElement("button");
        prevFrameBtn.className = "player-btn";
        prevFrameBtn.innerHTML = "◀ -1F";
        prevFrameBtn.title = "Back 1 frame";
        prevFrameBtn.onclick = (e) => {
            e.stopPropagation();
            stepFrame(-1);
        };

        const nextFrameBtn = document.createElement("button");
        nextFrameBtn.className = "player-btn";
        nextFrameBtn.innerHTML = "+1F ▶";
        nextFrameBtn.title = "Forward 1 frame";
        nextFrameBtn.onclick = (e) => {
            e.stopPropagation();
            stepFrame(1);
        };

        const loopBtn = document.createElement("button");
        loopBtn.className = "player-btn active";
        loopBtn.innerHTML = "🔁 Loop chunk: On";
        loopBtn.title = "When on, playback loops back to the start frame at the end of the current chunk";
        loopBtn.onclick = (e) => {
            e.stopPropagation();
            loopSelectionEnabled = !loopSelectionEnabled;
            loopBtn.className = `player-btn ${loopSelectionEnabled ? 'active' : ''}`;
            loopBtn.innerHTML = loopSelectionEnabled ? "🔁 Loop chunk: On" : "🔁 Loop chunk: Off";
        };

        const markInBtn = document.createElement("button");
        markInBtn.className = "player-btn mark-btn";
        markInBtn.innerHTML = "[ In";
        markInBtn.title = "Set the current frame as the start of the custom range (snaps automatically near the previous chunk's edge)";
        markInBtn.onclick = (e) => {
            e.stopPropagation();
            markIn();
        };

        const markOutBtn = document.createElement("button");
        markOutBtn.className = "player-btn mark-btn";
        markOutBtn.innerHTML = "] Out";
        markOutBtn.title = "Set the current frame as the end of the custom range";
        markOutBtn.onclick = (e) => {
            e.stopPropagation();
            markOut();
        };

        const snapBtn = document.createElement("button");
        snapBtn.className = "player-btn snap-btn";
        snapBtn.innerHTML = "🧲 Snap to Previous";
        snapBtn.title = "Snap the start frame exactly to the end frame of the previous edited segment, avoiding gaps or repeats";
        snapBtn.onclick = (e) => {
            e.stopPropagation();
            snapToPreviousEnd();
        };

        leftGroup.appendChild(playBtn);
        leftGroup.appendChild(prevFrameBtn);
        leftGroup.appendChild(nextFrameBtn);
        leftGroup.appendChild(loopBtn);
        leftGroup.appendChild(markInBtn);
        leftGroup.appendChild(markOutBtn);
        leftGroup.appendChild(snapBtn);

        const rightGroup = document.createElement("div");
        rightGroup.className = "player-right-group";

        const timecode = document.createElement("div");
        timecode.className = "minimax-timecode-badge";
        timecode.id = "player-timecode";
        timecode.innerText = "00:00.0 / 00:00.0 | Frame 0";

        rightGroup.appendChild(timecode);
        controls.appendChild(leftGroup);
        controls.appendChild(rightGroup);
        playerBox.appendChild(controls);
        container.appendChild(playerBox);

        // Preset Length Capsules (H3 Golden Grid Lengths)
        const capsuleBar = document.createElement("div");
        capsuleBar.className = "minimax-preset-capsules";
        capsuleBar.innerHTML = `
            <span>H3 length presets:</span>
            <span class="preset-capsule" data-len="39">⚡ 39 frames (1.6s)</span>
            <span class="preset-capsule" data-len="90">⚡ 90 frames (3.75s)</span>
            <span class="preset-capsule" data-len="124">⚡ 124 frames (5.16s)</span>
            <span class="preset-capsule" data-len="141">⚡ 141 frames (5.87s)</span>
        `;
        capsuleBar.querySelectorAll(".preset-capsule").forEach(cap => {
            cap.onclick = (e) => {
                e.stopPropagation();
                const targetLen = parseInt(cap.getAttribute("data-len"), 10);
                applyChunkLength(targetLen);
            };
        });
        container.appendChild(capsuleBar);
    }

    // 3. Main Track & Clean Chunk Grid (No overlapping rangeOverlay!)
    const trackWrap = document.createElement("div");
    trackWrap.className = "minimax-timeline-track-wrap";

    const ruler = document.createElement("div");
    ruler.className = "minimax-timeline-ruler";
    ruler.innerHTML = `<span>00:00 (Frame 0)</span><span id="ruler-end">00:00 (Frame 0)</span>`;

    const blocksBar = document.createElement("div");
    blocksBar.className = "minimax-timeline-blocks-bar";

    // Smooth real-time playhead needle
    const playhead = document.createElement("div");
    playhead.className = "minimax-playhead";
    playhead.id = "timeline-playhead";
    blocksBar.appendChild(playhead);

    trackWrap.appendChild(ruler);
    trackWrap.appendChild(blocksBar);
    container.appendChild(trackWrap);

    // 4. Footer Legend & Current Selection Details
    const footer = document.createElement("div");
    footer.className = "minimax-timeline-footer";
    footer.innerHTML = `
        <div class="minimax-timeline-legend">
            <div class="legend-item"><div class="legend-dot completed"></div>Completed</div>
            <div class="legend-item"><div class="legend-dot active"></div>Current</div>
            <div class="legend-item"><div class="legend-dot unprocessed"></div>Unedited</div>
            <div class="legend-item"><div class="legend-dot gap"></div>⚠️ Missed</div>
        </div>
        <div class="minimax-timeline-details" id="timeline-details">Loading status...</div>
    `;
    container.appendChild(footer);

    // Register widget with ComfyUI
    node.addDOMWidget("timeline_ui", "custom", container, {
        getValue() { return ""; },
        setValue(v) { }
    });

    node.setSize([Math.max(node.size[0] || 520, 560), Math.max(node.size[1] || 480, 520)]);

    let cachedMeta = null;
    let isProbing = false;

    // ================= Optimized Video Player & Seeking =================
    if (videoEl) {
        videoEl.addEventListener("seeking", () => { isSeeking = true; });
        videoEl.addEventListener("seeked", () => { isSeeking = false; });

        videoEl.ontimeupdate = () => {
            const timecodeEl = container.querySelector("#player-timecode");
            const fps = cachedMeta?.fps || 24.0;
            const curSec = videoEl.currentTime;
            const curFrame = Math.round(curSec * fps);
            const totalSec = videoEl.duration || (cachedMeta?.total_frames ? cachedMeta.total_frames / fps : 0);

            if (timecodeEl) {
                timecodeEl.innerText = `${formatTime(curSec)} / ${formatTime(totalSec)} | Frame: ${curFrame}`;
            }

            // Update playhead position smoothly
            if (totalSec > 0) {
                const pct = Math.min(100, Math.max(0, (curSec / totalSec) * 100));
                playhead.style.left = `${pct}%`;
            }

            // Loop active chunk boundary guard (with isSeeking lock to prevent CPU freeze)
            if (loopSelectionEnabled && cachedMeta && !isSeeking) {
                const { startFrame, endFrame } = getActiveWindow();
                const startSec = startFrame / fps;
                const endSec = endFrame / fps;
                if (curSec >= endSec - 0.04 || curSec < startSec - 0.5) {
                    isSeeking = true;
                    videoEl.currentTime = startSec;
                }
            }
        };

        videoEl.onended = () => {
            const playBtn = container.querySelector(".player-left-group .player-btn");
            if (playBtn) playBtn.innerHTML = "▶ Play";
        };
    }

    function stepFrame(delta) {
        if (!videoEl || isSeeking) return;
        const fps = cachedMeta?.fps || 24.0;
        isSeeking = true;
        videoEl.currentTime = Math.max(0, videoEl.currentTime + (delta / fps));
    }

    function showSnapToast(msg) {
        const oldToast = container.querySelector(".minimax-snap-toast");
        if (oldToast) oldToast.remove();
        const toast = document.createElement("div");
        toast.className = "minimax-snap-toast";
        toast.innerText = msg;
        container.appendChild(toast);
        setTimeout(() => { if (toast.parentNode) toast.remove(); }, 2500);
    }

    function snapToPreviousEnd() {
        const startWidget = node.widgets?.find(w => w.name === "custom_start_frame");
        const endWidget = node.widgets?.find(w => w.name === "custom_end_frame");
        const modeWidget = node.widgets?.find(w => w.name === "slice_mode");
        const chunkLenWidget = node.widgets?.find(w => w.name === "chunk_length");
        const totalFrames = cachedMeta?.total_frames || 99999;
        const defSpan = parseInt(chunkLenWidget?.value || 120, 10);

        // Find highest completed frame from cachedMeta.chunks
        const completedChunks = (cachedMeta?.chunks || []).filter(c => c.status === "completed");
        let snapFrame = 0;
        if (completedChunks.length > 0) {
            snapFrame = Math.max(...completedChunks.map(c => c.end_frame));
        } else if (startWidget && endWidget) {
            const curEf = parseInt(endWidget.value || 0, 10);
            if (curEf > 0) snapFrame = curEf;
        }

        snapFrame = Math.max(0, Math.min(snapFrame, totalFrames - 1));
        const newEnd = Math.min(totalFrames, snapFrame + defSpan);

        if (modeWidget && !modeWidget.value?.includes("Custom Range")) {
            modeWidget.value = "Custom Range";
            if (modeWidget.callback) modeWidget.callback(modeWidget.value);
        }
        if (startWidget) {
            startWidget.value = snapFrame;
            if (startWidget.callback) startWidget.callback(snapFrame);
        }
        if (endWidget) {
            endWidget.value = newEnd;
            if (endWidget.callback) endWidget.callback(newEnd);
        }

        if (videoEl && cachedMeta) {
            const fps = cachedMeta.fps || 24.0;
            videoEl.currentTime = snapFrame / fps;
        }

        showSnapToast(`🧲 Snapped to end of previous chunk (frame ${snapFrame}, selection ${snapFrame}~${newEnd})`);
        renderTimeline();
    }

    function markIn() {
        if (!videoEl) return;
        const fps = cachedMeta?.fps || 24.0;
        let curFrame = Math.round(videoEl.currentTime * fps);
        const totalFrames = cachedMeta?.total_frames || 99999;

        // Smart snap: if within 3 frames of any completed chunk's end frame, snap exactly to it!
        const completedChunks = (cachedMeta?.chunks || []).filter(c => c.status === "completed");
        let didSnap = false;
        for (const c of completedChunks) {
            if (Math.abs(curFrame - c.end_frame) <= 3) {
                curFrame = c.end_frame;
                didSnap = true;
                break;
            }
        }

        curFrame = Math.max(0, Math.min(curFrame, totalFrames - 1));

        const startWidget = node.widgets?.find(w => w.name === "custom_start_frame");
        const endWidget = node.widgets?.find(w => w.name === "custom_end_frame");
        const modeWidget = node.widgets?.find(w => w.name === "slice_mode");
        const chunkLenWidget = node.widgets?.find(w => w.name === "chunk_length");
        const defSpan = parseInt(chunkLenWidget?.value || 120, 10);

        if (modeWidget && !modeWidget.value?.includes("Custom Range")) {
            modeWidget.value = "Custom Range";
            if (modeWidget.callback) modeWidget.callback(modeWidget.value);
        }
        if (startWidget) {
            startWidget.value = curFrame;
            if (startWidget.callback) startWidget.callback(curFrame);
        }
        if (endWidget && parseInt(endWidget.value || 0, 10) <= curFrame) {
            const newEnd = Math.min(totalFrames, curFrame + defSpan);
            endWidget.value = newEnd;
            if (endWidget.callback) endWidget.callback(newEnd);
        }

        showSnapToast(didSnap ? `🧲 Auto-snapped to end of previous chunk (frame ${curFrame})` : `📍 In point set: frame ${curFrame}`);
        renderTimeline();
    }

    function markOut() {
        if (!videoEl) return;
        const fps = cachedMeta?.fps || 24.0;
        let curFrame = Math.round(videoEl.currentTime * fps);
        const totalFrames = cachedMeta?.total_frames || 99999;

        const startWidget = node.widgets?.find(w => w.name === "custom_start_frame");
        const endWidget = node.widgets?.find(w => w.name === "custom_end_frame");
        const modeWidget = node.widgets?.find(w => w.name === "slice_mode");

        const curStart = parseInt(startWidget?.value || 0, 10);
        curFrame = Math.max(curStart + 1, Math.min(curFrame, totalFrames));

        if (modeWidget && !modeWidget.value?.includes("Custom Range")) {
            modeWidget.value = "Custom Range";
            if (modeWidget.callback) modeWidget.callback(modeWidget.value);
        }
        if (endWidget) {
            endWidget.value = curFrame;
            if (endWidget.callback) endWidget.callback(curFrame);
        }

        showSnapToast(`📍 Out point set: frame ${curFrame} (length: ${curFrame - curStart} frames)`);
        renderTimeline();
    }

    function getActiveWindow() {
        const chunkIndexWidget = node.widgets?.find(w => w.name === "chunk_index");
        const chunkLenWidget = node.widgets?.find(w => w.name === "chunk_length");
        const modeWidget = node.widgets?.find(w => w.name === "slice_mode");
        const startWidget = node.widgets?.find(w => w.name === "custom_start_frame");
        const endWidget = node.widgets?.find(w => w.name === "custom_end_frame");

        const isCustom = modeWidget?.value?.includes("Custom Range");
        if (isCustom && startWidget && endWidget) {
            const totalF = cachedMeta?.total_frames || 99999;
            const sf = Math.max(0, Math.min(parseInt(startWidget.value || 0, 10), totalF - 1));
            const ef = Math.max(sf + 1, Math.min(parseInt(endWidget.value || 124, 10), totalF));
            return { startFrame: sf, endFrame: ef };
        }

        const cIdx = parseInt(chunkIndexWidget?.value || 0, 10);
        const cLen = parseInt(chunkLenWidget?.value || 124, 10);
        const sf = cIdx * cLen;
        const totalF = cachedMeta?.total_frames || 99999;
        const ef = Math.min(totalF, sf + cLen);
        return { startFrame: sf, endFrame: ef };
    }

    function applyChunkLength(targetLen) {
        const modeWidget = node.widgets?.find(w => w.name === "slice_mode");
        if (modeWidget?.value?.includes("Custom Range")) {
            const startWidget = node.widgets?.find(w => w.name === "custom_start_frame");
            const endWidget = node.widgets?.find(w => w.name === "custom_end_frame");
            const sf = parseInt(startWidget?.value || 0, 10);
            const totalF = cachedMeta?.total_frames || 99999;
            const newEf = Math.min(totalF, sf + targetLen);
            if (endWidget) {
                endWidget.value = newEf;
                if (endWidget.callback) endWidget.callback(newEf);
            }
            showSnapToast(`⚡ Custom range length set to ${targetLen} frames (${sf}~${newEf})`);
            renderTimeline();
            return;
        }

        const chunkLenWidget = node.widgets?.find(w => w.name === "chunk_length");
        if (chunkLenWidget) {
            chunkLenWidget.value = targetLen;
            if (chunkLenWidget.callback) chunkLenWidget.callback(targetLen);
        }
        probeVideo(true);
    }

    let selectedChunkIdx = 0;

    function getResolvedProjectName() {
        const projectWidget = node.widgets?.find(w => w.name === "project_name");
        if (projectWidget?.value) return projectWidget.value;
        if (!isSlicer) {
            const ctxInput = node.inputs?.find(inp => inp.name === "slice_context");
            if (ctxInput && ctxInput.link != null && app.graph?.links) {
                const link = app.graph.links[ctxInput.link];
                if (link) {
                    const originNode = app.graph.getNodeById(link.origin_id);
                    const p = originNode?.widgets?.find(w => w.name === "project_name")?.value;
                    if (p) return p;
                }
            }
            if (app.graph?._nodes) {
                const slicerNode = app.graph._nodes.find(n => n.type === "MiniMaxVideoChunkSlicer");
                const p = slicerNode?.widgets?.find(w => w.name === "project_name")?.value;
                if (p) return p;
            }
        }
        return "Video_Edit_Project";
    }

    let currentProbeSeq = 0;

    // ================= Probe Video & Sync with Server =================
    async function probeVideo(force = false) {
        if (isProbing && !force) return;
        isProbing = true;
        const probeSeq = ++currentProbeSeq;

        if (!isSlicer) {
            // Reassembler node: Trace upstream Slicer connected via slice_context or graph
            const projectName = getResolvedProjectName();
            const details = container.querySelector("#timeline-details");
            const projectBadge = container.querySelector("#project-badge");

            const ctxInput = node.inputs?.find(inp => inp.name === "slice_context");
            const isConnected = (ctxInput && ctxInput.link != null);

            try {
                const res = await api.fetchApi(`/minimax/timeline/state?project=${encodeURIComponent(projectName)}`);
                if (res.ok) {
                    const data = await res.json();
                    if (probeSeq !== currentProbeSeq) return;
                    if (data.success && data.meta && data.meta.total_frames > 0) {
                        cachedMeta = data.meta;
                        renderTimeline();
                    } else {
                        if (projectBadge) projectBadge.innerText = projectName;
                        if (details) {
                            details.innerHTML = isConnected
                                ? `<span>⏳ Project [${projectName}] connected; stitching progress per chunk is shown automatically after a run</span>`
                                : `<span>🔗 Connect the Slicer's slice_context to this node</span>`;
                        }
                    }
                }
            } catch (err) {
                console.debug("[Reassembler Widget] Fetch state failed:", err);
            } finally {
                if (probeSeq === currentProbeSeq) {
                    isProbing = false;
                }
            }
            return;
        }

        const videoWidget = node.widgets?.find(w => w.name === "video_file");
        const projectWidget = node.widgets?.find(w => w.name === "project_name");
        const chunkLenWidget = node.widgets?.find(w => w.name === "chunk_length");
        const fpsWidget = node.widgets?.find(w => w.name === "force_fps");
        const widthWidget = node.widgets?.find(w => w.name === "target_width");
        const heightWidget = node.widgets?.find(w => w.name === "target_height");

        const videoName = videoWidget?.value;
        const projectName = projectWidget?.value || "Video_Edit_Project";

        if (!videoName || videoName === "none") {
            const placeholder = container.querySelector(".minimax-video-placeholder");
            if (placeholder) {
                placeholder.style.display = "flex";
                placeholder.innerHTML = "<span>🎞️ Select a video file in the dropdown above</span>";
            }
            isProbing = false;
            return;
        }

        const params = new URLSearchParams({
            video: videoName,
            project: projectName,
            chunk_length: chunkLenWidget?.value || 124,
            force_fps: fpsWidget?.value || 24.0,
            target_width: widthWidget?.value || 0,
            target_height: heightWidget?.value || 0,
        });

        try {
            const res = await api.fetchApi(`/minimax/timeline/probe_video?${params.toString()}`);
            if (res.ok) {
                const data = await res.json();
                if (probeSeq !== currentProbeSeq) return;
                if (data.success) {
                    cachedMeta = data.meta;
                    if (videoEl && data.video_url) {
                        const placeholder = container.querySelector(".minimax-video-placeholder");
                        if (placeholder) placeholder.style.display = "none";
                        const fullTarget = data.video_url.startsWith("http") ? data.video_url : (window.location.origin + data.video_url);
                        if (videoEl.src !== fullTarget) {
                            videoEl.src = data.video_url;
                            videoEl.load();
                        }
                    }
                    renderTimeline();
                }
            }
        } catch (err) {
            console.debug("[Timeline Widget] Probe video failed:", err);
        } finally {
            if (probeSeq === currentProbeSeq) {
                isProbing = false;
            }
        }
    }

    function renderTimeline() {
        if (!cachedMeta) return;

        // Auto-heal / resync if cachedMeta is stale compared to current node widget values
        if (isSlicer) {
            const chunkLenWidget = node.widgets?.find(w => w.name === "chunk_length");
            const projectWidget = node.widgets?.find(w => w.name === "project_name");
            const curChunkLen = chunkLenWidget ? parseInt(chunkLenWidget.value || 124, 10) : 124;
            const curProject = projectWidget ? (projectWidget.value || "Video_Edit_Project") : "Video_Edit_Project";

            if (cachedMeta.chunk_length !== curChunkLen || (cachedMeta.project_name && cachedMeta.project_name !== curProject)) {
                probeVideo(true);
                return;
            }
        }

        const projectBadge = container.querySelector("#project-badge");
        const statsBadge = container.querySelector("#stats-badge");
        const rulerEnd = container.querySelector("#ruler-end");
        const details = container.querySelector("#timeline-details");

        const totalFrames = cachedMeta.total_frames || 0;
        const fps = cachedMeta.fps || 24.0;
        const totalSec = totalFrames > 0 ? (totalFrames / fps) : 0;
        const covRatio = cachedMeta.coverage_ratio || 0.0;
        const covPct = Math.round(covRatio * 100);
        const gaps = cachedMeta.gaps || [];
        const chunks = cachedMeta.chunks || [];

        const srcFile = cachedMeta.source_video_path ? cachedMeta.source_video_path.split(/[\\/]/).pop() : (cachedMeta.project_name || "Video");
        if (projectBadge) projectBadge.innerText = srcFile;
        if (statsBadge) {
            statsBadge.innerText = `${covPct}% assembled`;
            statsBadge.className = `minimax-timeline-stats-badge ${cachedMeta.is_fully_assembled ? 'all-done' : (gaps.length > 0 && covPct > 0 ? 'has-gap' : '')}`;
        }
        const progressFill = container.querySelector("#progress-fill");
        if (progressFill) {
            progressFill.style.width = `${covPct}%`;
            progressFill.className = `minimax-progress-fill ${covPct >= 100 ? 'done' : (gaps.length > 0 && covPct > 0 ? 'gap' : '')}`;
        }
        if (rulerEnd) {
            rulerEnd.innerText = `${formatTime(totalSec)} (Frame ${totalFrames})`;
        }

        // Active chunk index & mode
        const chunkIndexWidget = node.widgets?.find(w => w.name === "chunk_index");
        const activeIdx = chunkIndexWidget ? parseInt(chunkIndexWidget.value || 0, 10) : selectedChunkIdx;
        const modeWidget = node.widgets?.find(w => w.name === "slice_mode");
        const isCustomRange = (isSlicer && modeWidget?.value?.includes("Custom Range"));

        // Clean old rendered items in blocksBar except playhead
        const children = Array.from(blocksBar.children);
        children.forEach(child => {
            if (child.id !== "timeline-playhead") {
                child.remove();
            }
        });

        if (totalFrames <= 0) return;

        if (isCustomRange) {
            // ================= Custom Range Mode Rendering =================
            blocksBar.className = "minimax-timeline-blocks-bar custom-range-mode";

            // 1. Background unedited track
            const bgTrack = document.createElement("div");
            bgTrack.className = "minimax-custom-track-bg";
            blocksBar.appendChild(bgTrack);

            // 2. Render all completed chunks proportionally
            const completedChunks = chunks.filter(c => c.status === "completed");
            completedChunks.forEach(c => {
                const sf = Math.max(0, Math.min(c.start_frame, totalFrames));
                const ef = Math.max(sf, Math.min(c.end_frame, totalFrames));
                const leftPct = (sf / totalFrames) * 100;
                const widthPct = Math.max(0.6, ((ef - sf) / totalFrames) * 100);

                const cBlock = document.createElement("div");
                cBlock.className = "minimax-custom-completed-block";
                cBlock.style.left = `${leftPct}%`;
                cBlock.style.width = `${widthPct}%`;
                cBlock.innerText = `#${c.chunk_index}`;
                cBlock.title = `Completed chunk #${c.chunk_index} (frames ${sf}~${ef}, ${formatTime(sf/fps)}~${formatTime(ef/fps)})\nClick to play this chunk above`;
                cBlock.onclick = (e) => {
                    e.stopPropagation();
                    if (videoEl) {
                        isSeeking = true;
                        videoEl.currentTime = sf / fps;
                        videoEl.play();
                    }
                };
                blocksBar.appendChild(cBlock);
            });

            // 3. Render gaps if any
            gaps.forEach(g => {
                const sf = Math.max(0, Math.min(g.start_frame, totalFrames));
                const ef = Math.max(sf, Math.min(g.end_frame, totalFrames));
                const leftPct = (sf / totalFrames) * 100;
                const widthPct = Math.max(0.4, ((ef - sf) / totalFrames) * 100);

                const gBlock = document.createElement("div");
                gBlock.className = "minimax-custom-gap-block";
                gBlock.style.left = `${leftPct}%`;
                gBlock.style.width = `${widthPct}%`;
                gBlock.title = `⚠️ Unfinished/missed range (frames ${sf}~${ef})`;
                blocksBar.appendChild(gBlock);
            });

            // 4. Render Active Custom Selection Band
            const startWidget = node.widgets?.find(w => w.name === "custom_start_frame");
            const endWidget = node.widgets?.find(w => w.name === "custom_end_frame");
            const curSf = Math.max(0, Math.min(parseInt(startWidget?.value || 0, 10), totalFrames - 1));
            const curEf = Math.max(curSf + 1, Math.min(parseInt(endWidget?.value || 50, 10), totalFrames));
            const selLeftPct = (curSf / totalFrames) * 100;
            const selWidthPct = Math.max(0.8, ((curEf - curSf) / totalFrames) * 100);
            const dur = (curEf - curSf) / fps;

            const selBand = document.createElement("div");
            selBand.className = "minimax-custom-selection-band";
            selBand.style.left = `${selLeftPct}%`;
            selBand.style.width = `${selWidthPct}%`;
            selBand.innerHTML = `
                <div class="selection-label">🎯 Custom range ${curSf}~${curEf}</div>
                <div class="selection-sub">${dur.toFixed(2)}s (${formatTime(curSf/fps)}~${formatTime(curEf/fps)})</div>
            `;
            blocksBar.appendChild(selBand);

            // Check if curSf is magnetically snapped to previous end
            const isSnapped = completedChunks.some(c => c.end_frame === curSf) || curSf === 0;

            if (details) {
                const snapBadge = isSnapped ? " | 🧲 Snapped" : "";
                details.innerText = `🎯 Custom range: frames ${curSf}~${curEf} (${formatTime(curSf/fps)}~${formatTime(curEf/fps)}) | Length: ${curEf - curSf} frames (${dur.toFixed(2)}s)${snapBadge} | Assembly: ${covPct}%`;
            }

        } else {
            // ================= Classic Auto Chunk Grid Rendering =================
            blocksBar.className = "minimax-timeline-blocks-bar";

            if (chunks.length === 0) return;

            const completedIndices = new Set(chunks.filter(c => c.status === "completed").map(c => c.chunk_index));
            const maxCompleted = completedIndices.size > 0 ? Math.max(...completedIndices) : -1;

            chunks.forEach((c) => {
                const block = document.createElement("div");
                const cIdx = c.chunk_index;
                const isCompleted = (c.status === "completed");
                const isActive = (cIdx === activeIdx);
                const isGap = (!isCompleted && cIdx < maxCompleted);

                let statusClass = "status-unprocessed";
                if (isCompleted) statusClass = "status-completed";
                else if (isGap) statusClass = "status-gap";
                if (isActive) statusClass += " status-active";

                block.className = `minimax-chunk-block ${statusClass}`;
                const stTime = formatTime(c.start_frame / fps);
                const edTime = formatTime(c.end_frame / fps);

                block.innerHTML = `
                    <div class="chunk-label">#${cIdx}</div>
                    <div class="chunk-time">${stTime}</div>
                `;

                block.title = `Chunk #${cIdx} (frames ${c.start_frame}~${c.end_frame}, ${stTime}~${edTime})\nClick to select and play this chunk above`;

                block.onclick = (e) => {
                    e.stopPropagation();
                    selectedChunkIdx = cIdx;
                    if (chunkIndexWidget) {
                        chunkIndexWidget.value = cIdx;
                        if (chunkIndexWidget.callback) chunkIndexWidget.callback(cIdx);
                    }
                    const mWidget = node.widgets?.find(w => w.name === "slice_mode");
                    if (mWidget) {
                        mWidget.value = "Auto Chunk Grid";
                    }
                    if (videoEl) {
                        isSeeking = true;
                        videoEl.currentTime = c.start_frame / fps;
                        videoEl.play();
                    }
                    renderTimeline();
                };

                blocksBar.appendChild(block);
            });

            // Update footer details info
            if (details) {
                if (isSlicer) {
                    const activeChunk = chunks.find(c => c.chunk_index === activeIdx);
                    const { startFrame: actSf, endFrame: actEf } = getActiveWindow();
                    const sf = activeChunk ? activeChunk.start_frame : actSf;
                    const ef = activeChunk ? activeChunk.end_frame : actEf;
                    const dur = (ef - sf) / fps;
                    details.innerText = `Selected #${activeIdx}: frames ${sf}~${ef} (${formatTime(sf/fps)}~${formatTime(ef/fps)}) | Length: ${ef - sf} frames (${dur.toFixed(2)}s)`;
                } else {
                    const doneCount = completedIndices.size;
                    const totalCount = chunks.length;
                    if (covPct >= 100) {
                        details.innerHTML = `<span style="color:#10b981;font-weight:bold;">🎉 Full-length video is 100% stitched! All chunks are in place. Click [🎬 Export Full MP4] at the top right.</span>`;
                    } else {
                        const activeChunk = chunks.find(c => c.chunk_index === activeIdx);
                        const selInfo = activeChunk ? ` | Selected #${activeIdx} (${activeChunk.status === 'completed' ? 'patched' : 'not patched'})` : '';
                        details.innerText = `Assembly progress: ${covPct}% (${doneCount}/${totalCount} chunks stitched)${selInfo}`;
                    }
                }
            }
        }
    }

    async function exportMasterVideo(targetBtn) {
        const projectName = getResolvedProjectName();
        const origHtml = targetBtn.innerHTML;
        targetBtn.innerHTML = "⏳ Encoding export...";
        targetBtn.disabled = true;

        try {
            const res = await api.fetchApi("/minimax/timeline/export_video", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ project: projectName, crf: 18, preset: "fast" })
            });
            const data = await res.json();
            if (data.success) {
                alert(`🎉 Done! The full long video was exported successfully!\n\n` +
                      `📁 File name: ${data.file_name}\n` +
                      `⏱️ Duration: ${data.duration} s (${data.total_frames} frames @ ${data.fps}fps)\n` +
                      `📐 Resolution: ${data.width}x${data.height}\n` +
                      `💾 File size: ${data.file_size_mb} MB\n` +
                      `🎵 Includes audio: ${data.has_audio ? 'Yes' : 'No'}\n\n` +
                      `Saved to the ComfyUI output directory:\n${data.file_path}`);
            } else {
                alert(`⚠️ Export failed: ${data.error || "Unknown error"}`);
            }
        } catch (err) {
            alert(`⚠️ Export request error: ${err.message}`);
        } finally {
            targetBtn.innerHTML = origHtml;
            targetBtn.disabled = false;
        }
    }

    function advanceChunk(delta = 1) {
        const modeWidget = node.widgets?.find(w => w.name === "slice_mode");
        if (modeWidget?.value?.includes("Custom Range")) {
            const startWidget = node.widgets?.find(w => w.name === "custom_start_frame");
            const endWidget = node.widgets?.find(w => w.name === "custom_end_frame");
            const chunkIndexWidget = node.widgets?.find(w => w.name === "chunk_index");
            const totalFrames = cachedMeta?.total_frames || 99999;
            const curSf = parseInt(startWidget?.value || 0, 10);
            const curEf = parseInt(endWidget?.value || 120, 10);
            const span = Math.max(16, curEf - curSf);

            const nextSf = Math.min(totalFrames - 1, curEf);
            const nextEf = Math.min(totalFrames, nextSf + span);

            if (startWidget) {
                startWidget.value = nextSf;
                if (startWidget.callback) startWidget.callback(nextSf);
            }
            if (endWidget) {
                endWidget.value = nextEf;
                if (endWidget.callback) endWidget.callback(nextEf);
            }
            if (chunkIndexWidget) {
                const nextIdx = parseInt(chunkIndexWidget.value || 0, 10) + 1;
                chunkIndexWidget.value = nextIdx;
                if (chunkIndexWidget.callback) chunkIndexWidget.callback(nextIdx);
            }

            if (videoEl && cachedMeta) {
                isSeeking = true;
                videoEl.currentTime = nextSf / (cachedMeta.fps || 24.0);
                videoEl.play();
            }
            showSnapToast(`⏭️ Custom range advanced: ${nextSf}~${nextEf}`);
            renderTimeline();
            return;
        }

        const chunkIndexWidget = node.widgets?.find(w => w.name === "chunk_index");
        if (!chunkIndexWidget) return;
        const totalChunks = cachedMeta?.total_chunks || 999;
        let nextVal = parseInt(chunkIndexWidget.value || 0, 10) + delta;
        if (nextVal >= totalChunks) nextVal = 0;
        chunkIndexWidget.value = Math.max(0, nextVal);
        if (chunkIndexWidget.callback) chunkIndexWidget.callback(chunkIndexWidget.value);

        if (modeWidget) modeWidget.value = "Auto Chunk Grid";

        const { startFrame } = getActiveWindow();
        if (videoEl && cachedMeta) {
            isSeeking = true;
            videoEl.currentTime = startFrame / (cachedMeta.fps || 24.0);
            videoEl.play();
        }
        renderTimeline();
    }

    function jumpToNextUnedited() {
        const chunkIndexWidget = node.widgets?.find(w => w.name === "chunk_index");
        if (!chunkIndexWidget || !cachedMeta) return;

        const chunks = cachedMeta.chunks || [];
        const activeIdx = parseInt(chunkIndexWidget.value || 0, 10);

        let target = chunks.find(c => c.chunk_index > activeIdx && c.status !== "completed");
        if (!target) {
            target = chunks.find(c => c.status !== "completed");
        }

        if (target) {
            chunkIndexWidget.value = target.chunk_index;
            if (chunkIndexWidget.callback) chunkIndexWidget.callback(target.chunk_index);
            const modeWidget = node.widgets?.find(w => w.name === "slice_mode");
            if (modeWidget) modeWidget.value = "Auto Chunk Grid";
            if (videoEl) {
                isSeeking = true;
                videoEl.currentTime = target.start_frame / (cachedMeta.fps || 24.0);
                videoEl.play();
            }
            renderTimeline();
        } else {
            alert("🎉 All chunks are edited! No unfinished or missed chunks.");
        }
    }

    async function resetActiveChunk() {
        const projectName = getResolvedProjectName();
        const chunkIndexWidget = node.widgets?.find(w => w.name === "chunk_index");
        const activeIdx = chunkIndexWidget ? parseInt(chunkIndexWidget.value || 0, 10) : selectedChunkIdx;

        if (!confirm(`Reset the edit state of chunk #${activeIdx}?`)) return;

        try {
            const res = await api.fetchApi("/minimax/timeline/reset_chunk", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ project: projectName, chunk_index: activeIdx })
            });
            if (res.ok) {
                probeVideo(true);
            }
        } catch (err) {
            console.error("[Timeline Widget] Reset failed:", err);
        }
    }

    node._onExecutedHook = (message) => {
        if (isSlicer) {
            const autoAdv = node.widgets?.find(w => w.name === "auto_advance")?.value || "";
            if (autoAdv.includes("Next Chunk")) {
                console.log("[MiniMax Timeline] Auto-advancing chunk index (+1)...");
                advanceChunk(1);
            } else if (autoAdv.includes("Next Unedited")) {
                console.log("[MiniMax Timeline] Auto-jumping to next unedited chunk...");
                jumpToNextUnedited();
            }
        }
    };

    // Attach callbacks to relevant ComfyUI widgets (lightweight, zero setDirtyCanvas!)
    ["video_file", "project_name", "chunk_length", "chunk_index", "slice_mode", "custom_start_frame", "custom_end_frame", "force_fps", "target_width", "target_height", "auto_advance"].forEach(wName => {
        const w = node.widgets?.find(w => w.name === wName);
        if (w) {
            const origCb = w.callback;
            w.callback = function () {
                if (origCb) origCb.apply(this, arguments);
                if (wName === "video_file" || wName === "project_name" || wName === "chunk_length" || wName === "force_fps" || wName === "target_width" || wName === "target_height") {
                    probeVideo(true);
                } else {
                    renderTimeline();
                }
            };
        }
    });

    node._refreshTimeline = () => probeVideo(true);
    node._probeVideoImmediate = () => probeVideo(true);

    // Initial probe for newly created interactive nodes (if not configured by graph load)
    setTimeout(() => {
        if (!node._isConfigured) {
            probeVideo(true);
        }
    }, 250);
}
