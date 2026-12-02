import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { openAudioCppSetup } from "./audio_cpp_setup.js";

const TARGET = "AudioCppEngineNode";
const ENDPOINT = "/api/tts-audio-suite/audio-cpp-capabilities";
const STATUS_ENDPOINT = "/api/tts-audio-suite/audio-cpp-status";
const PANEL_HEIGHT = 264;
const PANEL_MIN_WIDTH = 360;
const PANEL_BOTTOM_PADDING = 14;
const PANEL_LAYOUT_HEIGHT = PANEL_HEIGHT + PANEL_BOTTOM_PADDING;
const JOB_FILTERS = [
    {
        id: "all",
        label: "All",
        suiteTask: null,
        title: "Show every audio.cpp family integrated with the Suite.",
    },
    {
        id: "tts",
        label: "TTS",
        suiteTask: "tts",
        title: "Show families wired to TTS Text and TTS SRT.",
    },
    {
        id: "asr",
        label: "ASR",
        suiteTask: "asr",
        title: "Show families wired to ASR Transcribe.",
    },
    {
        id: "vc",
        label: "VC",
        suiteTask: "voice_conversion",
        title: "Show families wired to the Voice Changer.",
    },
];
const REQUEST_ADVANCED_WIDGETS = [
    "temperature", "top_p", "top_k", "repetition_penalty",
    "max_tokens", "max_steps", "num_inference_steps", "guidance_scale",
    "advanced_json",
];
const OWNED_ADVANCED_WIDGETS = [
    "auto_download_model", "show_server_console",
];
let manifestPromise;
let backendWidgetDefinitions = [];

function manifest() {
    manifestPromise ??= api.fetchApi(ENDPOINT).then((response) => {
        if (!response.ok) throw new Error(`Capability request failed (${response.status})`);
        return response.json();
    });
    return manifestPromise;
}

function widget(node, name) {
    return (node.widgets || []).find((item) => item.name === name);
}

function hideWidget(item) {
    if (!item || item.__ttsAudioCppHidden) return;
    item.__ttsAudioCppOriginalType = item.type;
    item.__ttsAudioCppOriginalComputeSize = item.computeSize;
    item.type = "hidden";
    item.hidden = true;
    item.computeSize = () => [0, -4];
    if (item.element) item.element.style.display = "none";
    item.__ttsAudioCppHidden = true;
}

function showWidget(item) {
    if (!item || !item.__ttsAudioCppHidden) return;
    item.type = item.__ttsAudioCppOriginalType;
    item.computeSize = item.__ttsAudioCppOriginalComputeSize;
    item.hidden = false;
    if (item.element) item.element.style.display = "";
    item.__ttsAudioCppHidden = false;
}

function setWidgetVisible(node, name, visible) {
    const item = widget(node, name);
    if (visible) showWidget(item);
    else hideWidget(item);
}

function resizeNodeToContent(node) {
    if (node.__ttsAudioCppResizeFrame) cancelAnimationFrame(node.__ttsAudioCppResizeFrame);
    node.__ttsAudioCppResizeFrame = requestAnimationFrame(() => {
        node.__ttsAudioCppResizeFrame = 0;
        const computed = node.computeSize();
        const width = Math.max(Number(node.size?.[0]) || 0, PANEL_MIN_WIDTH, Number(computed?.[0]) || 0);
        const height = Number(computed?.[1]) || Number(node.size?.[1]) || PANEL_LAYOUT_HEIGHT;
        if (Math.abs(width - node.size[0]) > 0.5 || Math.abs(height - node.size[1]) > 0.5) {
            node.setSize([width, height]);
        }
        app.graph?.setDirtyCanvas(true, true);
    });
}

function applyWidgetVisibility(node, capability) {
    if (!capability) return;
    const advanced = Boolean(node.__ttsAudioCppAdvancedOpen);
    const mode = String(widget(node, "connection_mode")?.value || "auto");
    const backend = String(widget(node, "backend")?.value || "auto");
    const external = mode === "external_server";
    const existingBinary = mode === "existing_binary";
    const suiteTasks = new Set(capability.suite_tasks || []);
    const upstreamTasks = new Set(capability.upstream_tasks || []);

    setWidgetVisible(node, "package_id", !external);
    setWidgetVisible(node, "task", external || upstreamTasks.size > 1 || advanced);
    setWidgetVisible(node, "backend", !external);
    setWidgetVisible(node, "device", !external && backend !== "cpu" && advanced);
    setWidgetVisible(node, "threads", !external && (backend === "cpu" || advanced));
    setWidgetVisible(node, "language", suiteTasks.has("tts") || suiteTasks.has("asr"));
    setWidgetVisible(node, "server_url", false);
    setWidgetVisible(node, "binary_path", false);
    setWidgetVisible(node, "auto_download_runtime", false);
    setWidgetVisible(node, "model_path", existingBinary || (!external && advanced));
    setWidgetVisible(node, "model_id", external);
    setWidgetVisible(node, "voice_id", Boolean(capability.built_in_voices));
    setWidgetVisible(node, "instruct", Boolean(capability.voice_design));
    for (const name of REQUEST_ADVANCED_WIDGETS) setWidgetVisible(node, name, advanced);
    for (const name of OWNED_ADVANCED_WIDGETS) setWidgetVisible(node, name, !external && advanced);

    const toggle = widget(node, "audio_cpp_advanced_toggle");
    if (toggle) {
        toggle.label = advanced ? "▾ Hide advanced settings" : "▸ Show advanced settings";
    }
    resizeNodeToContent(node);
}

function addAdvancedToggle(node) {
    const toggle = node.addWidget("button", "▸ Show advanced settings", null, () => {
        node.__ttsAudioCppAdvancedOpen = !node.__ttsAudioCppAdvancedOpen;
        applyWidgetVisibility(node, node.__ttsAudioCppCapability);
    });
    toggle.name = "audio_cpp_advanced_toggle";
    toggle.label = "▸ Show advanced settings";
    toggle.options ??= {};
    toggle.options.tooltip = "Show uncommon runtime paths, device tuning, sampling overrides, download controls, server debugging, and raw request JSON.";
    toggle.options.serialize = false;
    toggle.tooltip = toggle.options.tooltip;
    toggle.serialize = false;
    toggle.serializeValue = () => undefined;
    return toggle;
}

function formatBytes(bytes) {
    const value = Number(bytes);
    if (!Number.isFinite(value) || value <= 0) return "unavailable";
    if (value >= 1073741824) return `${(value / 1073741824).toFixed(2)} GB`;
    return `${(value / 1048576).toFixed(1)} MB`;
}

function formatOriginalRelease(release) {
    const raw = String(release?.date || "").trim();
    if (!raw) return "";
    const match = /^(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?$/.exec(raw);
    if (!match) return raw;
    const [, year, month, day] = match;
    if (!month || release?.precision === "year") return year;
    const exactDay = day && release?.precision === "day";
    const parsed = new Date(Date.UTC(Number(year), Number(month) - 1, exactDay ? Number(day) : 1));
    return parsed.toLocaleDateString("en-US", {
        month: "short",
        year: "numeric",
        ...(exactDay ? { day: "numeric" } : {}),
        timeZone: "UTC",
    });
}

function originalReleaseTooltip(release) {
    if (!release) return "";
    const precision = String(release.precision || "unknown");
    const confidence = String(release.confidence || "unknown");
    const source = String(release.source_url || "");
    const notes = String(release.notes || "").trim();
    return [
        release.source_type === "hf_commit_proxy"
            ? "Date inferred from upstream publication history; exact release date unconfirmed."
            : "Original upstream release, not the Audio.cpp package date.",
        `Date precision: ${precision}. Confidence: ${confidence}.`,
        source ? `Source: ${source}` : "",
        notes,
    ].filter(Boolean).join(" ");
}

function makeOriginalReleaseDetail(release, isPackageRelease) {
    const formatted = formatOriginalRelease(release);
    if (!formatted) return null;
    const detail = document.createElement("div");
    detail.className = "tts-acpp-detail tts-acpp-release";
    const dateKind = release.source_type === "hf_commit_proxy" ? "date estimate" : "release";
    detail.textContent = `Original ${isPackageRelease ? "model" : "family"} ${dateKind}: ${formatted}`;
    detail.title = originalReleaseTooltip(release);
    if (/^https?:\/\//.test(release.source_url || "")) {
        const source = document.createElement("a");
        source.href = release.source_url;
        source.target = "_blank";
        source.rel = "noopener noreferrer";
        source.textContent = "Source ↗";
        source.setAttribute("aria-label", "Original release date source");
        detail.append(" · ", source);
    }
    return detail;
}

function syncPackageChoices(node, data, capability) {
    const packageWidget = widget(node, "package_id");
    if (!packageWidget || !capability) return null;
    const allowed = ["auto", ...(capability.packages || [])];
    packageWidget.options ??= {};
    packageWidget.options.values = allowed;
    if (!allowed.includes(String(packageWidget.value))) packageWidget.value = "auto";
    const resolvedId = packageWidget.value === "auto"
        ? capability.recommended_package_id
        : String(packageWidget.value);
    return data.packages?.[resolvedId] || null;
}

function syncTaskChoices(node, capability) {
    const taskWidget = widget(node, "task");
    if (!taskWidget || !capability) return;
    const allowed = ["auto", ...(capability.upstream_tasks || [])];
    taskWidget.options ??= {};
    taskWidget.options.values = [...new Set(allowed)];
    if (!taskWidget.options.values.includes(String(taskWidget.value))) taskWidget.value = "auto";
}

function normalizedUrl(value) {
    return String(value || "").trim().replace(/\/$/, "");
}

function matchingStatus(node, sessions) {
    const family = String(widget(node, "family")?.value || "");
    const modelId = String(widget(node, "model_id")?.value || "").trim();
    const mode = String(widget(node, "connection_mode")?.value || "auto");
    const endpoint = normalizedUrl(widget(node, "server_url")?.value);
    return (sessions || []).find((session) => {
        if (modelId && session.model_id !== modelId) return false;
        if (mode === "external_server" && endpoint) {
            return !session.owned && normalizedUrl(session.endpoint) === endpoint;
        }
        return session.family === family && (mode === "external_server" ? !session.owned : true);
    });
}

function renderStatus(node, panel, sessions, failed = false) {
    const status = matchingStatus(node, sessions);
    const light = panel.querySelector(".tts-acpp-light");
    const label = panel.querySelector(".tts-acpp-status-text");
    const state = failed ? "error" : (status?.state || "unchecked");
    const labels = {
        unchecked: "Not checked",
        configured: "Server stopped",
        server_ready: "Server connected · model not confirmed",
        model_ready: "Server connected · model ready",
        error: "Status unavailable",
    };
    light.dataset.state = state;
    label.textContent = labels[state] || state;
    const memory = panel.querySelector(".tts-acpp-memory");
    const stop = panel.querySelector(".tts-acpp-stop");
    node.__ttsAudioCppSessionId = status?.session_id || "";
    if (status?.pid) {
        const privateGb = status.private_bytes ? ` · ${(status.private_bytes / 1073741824).toFixed(1)} GB private` : "";
        memory.textContent = `PID ${status.pid}${privateGb}`;
        memory.hidden = false;
    } else {
        memory.hidden = true;
    }
    stop.hidden = !(status?.owned && ["server_ready", "model_ready"].includes(status.state));
}

async function refreshStatus(node, panel) {
    try {
        const response = await api.fetchApi(STATUS_ENDPOINT);
        if (!response.ok) throw new Error(`Status request failed (${response.status})`);
        const data = await response.json();
        renderStatus(node, panel, data.sessions);
    } catch (_error) {
        renderStatus(node, panel, [], true);
    }
}

function inputIsSpeaker(input) {
    return /^speaker\d+$/.test(String(input?.name || ""));
}

function removeUnusedSpeakerInputs(node, maximum) {
    for (let index = (node.inputs || []).length - 1; index >= 0; index -= 1) {
        const input = node.inputs[index];
        const number = Number(String(input?.name || "").replace("speaker", ""));
        if (inputIsSpeaker(input) && input.link == null && number > maximum) node.removeInput(index);
    }
}

function syncSpeakers(node, capability) {
    const native = capability?.native_multi_speaker || {};
    const maximum = native.supported ? Number(native.max_speakers || 1) : 1;
    removeUnusedSpeakerInputs(node, maximum);
    const speakers = (node.inputs || []).filter(inputIsSpeaker);
    if (maximum <= 1) {
        for (let index = (node.inputs || []).length - 1; index >= 0; index -= 1) {
            if (inputIsSpeaker(node.inputs[index]) && node.inputs[index].link == null) node.removeInput(index);
        }
        return;
    }
    speakers.forEach((input, index) => {
        input.name = `speaker${index + 2}`;
        input.label = `Speaker ${index + 2}`;
    });
    const last = speakers[speakers.length - 1];
    if (speakers.length < maximum - 1 && (!last || last.link != null)) {
        node.addInput(`speaker${speakers.length + 2}`, "*");
    }
}

function pill(text, tone = "info", title = "") {
    const element = document.createElement("span");
    element.textContent = text;
    element.className = `tts-acpp-pill ${tone}`;
    if (title) element.title = title;
    return element;
}

function appendAsrFeaturePills(container, capability) {
    const features = capability.asr_features || {};
    const declared = capability.upstream_capabilities?.asr || [];
    if (features.diarization === "native") {
        container.append(pill(
            "Diarization",
            "info",
            "Native speaker-attributed turns are available from this ASR family.",
        ));
    } else if (declared.includes("speaker_turns")) {
        container.append(pill("Speaker turns (upstream)", "info",
            "The Audio.cpp spec declares speaker turns. This route has not been verified in the Suite."));
    } else if (features.diarization === "none") {
        container.append(pill(
            "No diarization",
            "muted",
            "This ASR family does not return speaker identities.",
        ));
    } else {
        container.append(pill("Diarization unknown", "muted", "This family does not have verified diarization metadata."));
    }

    const timing = features.timing;
    if (timing === "native_word") {
        container.append(pill(
            "Word timestamps",
            "info",
            "Native word or token timestamps are available without a separate aligner.",
        ));
    } else if (timing === "native_segment") {
        container.append(pill(
            "Segment timestamps",
            "info",
            "Native timed transcript or speaker segments are available.",
        ));
    } else if (timing === "optional_forced_aligner") {
        container.append(pill(
            "Optional forced aligner",
            "info",
            "Word timestamps require the separate Qwen3 Forced Aligner model.",
        ));
    } else if (declared.includes("word_timestamps")) {
        container.append(pill("Word timing (upstream)", "info",
            "Audio.cpp declares word timestamps. Package requirements and Suite output are not verified."));
    } else if (timing === "none") {
        container.append(pill(
            "No timestamps",
            "muted",
            "This ASR family currently returns transcription text without timing alignment.",
        ));
    } else {
        container.append(pill("Timing unknown", "muted", "This family does not have verified timing metadata."));
    }
}

function setWidgetHeight(widget, height) {
    try { widget.height = height; } catch (_error) { /* getter-only on some builds */ }
    try { widget.computedHeight = height; } catch (_error) { /* getter-only on some builds */ }
}

function familyIdsForFilter(data, filterId) {
    const definition = JOB_FILTERS.find((item) => item.id === filterId) || JOB_FILTERS[0];
    return Object.values(data.families || {})
        .filter((capability) => (
            !definition.suiteTask
            || (capability.suite_tasks || []).includes(definition.suiteTask)
        ))
        .map((capability) => capability.id)
        .sort((left, right) => left.localeCompare(right));
}

function syncFamilyChoices(node, data, selectFallback = false) {
    const familyWidget = widget(node, "family");
    if (!familyWidget) return "";
    const filterId = node.__ttsAudioCppJobFilter || "all";
    const allowed = familyIdsForFilter(data, filterId);
    familyWidget.options ??= {};
    familyWidget.options.values = allowed;
    const current = String(familyWidget.value || "");
    if (!allowed.includes(current) && selectFallback) {
        const remembered = String(node.__ttsAudioCppFamiliesByJob?.[filterId] || "");
        familyWidget.value = allowed.includes(remembered) ? remembered : (allowed[0] || current);
    }
    return String(familyWidget.value || "");
}

function refreshJobFilterButtons(node, element) {
    const active = node.__ttsAudioCppJobFilter || "all";
    for (const button of element.querySelectorAll(".tts-acpp-job-button")) {
        const selected = button.dataset.job === active;
        button.classList.toggle("active", selected);
        button.setAttribute("aria-pressed", String(selected));
    }
}

function makeJobFilter(node, onChange) {
    node.__ttsAudioCppJobFilter = "all";
    node.__ttsAudioCppFamiliesByJob = {};
    const element = document.createElement("div");
    element.className = "tts-acpp-job-filter";
    element.innerHTML = `<style>
      .tts-acpp-job-filter{box-sizing:border-box;width:100%;height:30px;display:flex;align-items:center;gap:5px;padding:1px 4px;color:var(--descrip-text,#aaa);font:11px/1.2 sans-serif}
      .tts-acpp-job-label{flex:0 0 auto;margin-right:2px}
      .tts-acpp-job-button{flex:1 1 0;min-width:0;height:24px;padding:0 8px;border:1px solid var(--border-color,#555);border-radius:999px;background:color-mix(in srgb,var(--comfy-menu-bg,#202020) 82%,#50657a 18%);color:var(--descrip-text,#bbb);cursor:pointer;font:600 11px/1 sans-serif}
      .tts-acpp-job-button:hover{border-color:#718ba4;color:var(--input-text,#eee)}
      .tts-acpp-job-button.active{border-color:#4d9bea;background:color-mix(in srgb,#28638b 72%,var(--comfy-menu-bg,#202020));color:#e3f3ff;box-shadow:0 0 0 1px color-mix(in srgb,#4d9bea 25%,transparent) inset}
    </style><span class="tts-acpp-job-label">Models</span>`;
    for (const definition of JOB_FILTERS) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "tts-acpp-job-button";
        button.dataset.job = definition.id;
        button.textContent = definition.label;
        button.title = definition.title;
        button.addEventListener("click", () => {
            const previousFilter = node.__ttsAudioCppJobFilter || "all";
            const familyWidget = widget(node, "family");
            node.__ttsAudioCppFamiliesByJob[previousFilter] = String(familyWidget?.value || "");
            node.__ttsAudioCppJobFilter = definition.id;
            manifest().then((data) => {
                syncFamilyChoices(node, data, true);
                node.__ttsAudioCppFamiliesByJob[definition.id] = String(familyWidget?.value || "");
                refreshJobFilterButtons(node, element);
                onChange();
            });
        });
        element.append(button);
    }
    refreshJobFilterButtons(node, element);

    return element;
}

function makePanel(node) {
    const panel = document.createElement("div");
    panel.className = "tts-acpp-panel";
    panel.innerHTML = `<style>
      .tts-acpp-panel{box-sizing:border-box;width:100%;max-width:100%;height:${PANEL_HEIGHT}px;display:flex;flex-direction:column;overflow:hidden;margin:0;padding:9px 10px;border:1px solid var(--border-color,#454545);border-radius:7px;background:color-mix(in srgb,var(--comfy-menu-bg,#202020) 90%,#4d78a8 10%);color:var(--input-text,#ddd);font:12px/1.35 sans-serif}
      .tts-acpp-panel>.tts-acpp-head,.tts-acpp-panel>.tts-acpp-runtime,.tts-acpp-panel>.tts-acpp-job-filter{flex-shrink:0}
      .tts-acpp-content{flex:1 1 auto;min-height:0;overflow:auto;overscroll-behavior:contain;scrollbar-width:thin;scrollbar-gutter:stable;padding-right:4px;overflow-wrap:anywhere;user-select:text}
      .tts-acpp-content:focus-visible{outline:1px solid #4d9bea;outline-offset:-1px}
      .tts-acpp-head{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:5px 8px;margin-bottom:5px}.tts-acpp-title{font-weight:650;font-size:13px}.tts-acpp-status{display:flex;align-items:center;gap:5px;color:var(--descrip-text,#aaa);font-size:11px;white-space:nowrap}
      .tts-acpp-light{width:8px;height:8px;border-radius:50%;background:#777;box-shadow:0 0 0 2px color-mix(in srgb,#777 25%,transparent)}.tts-acpp-light[data-state="configured"]{background:#929ca4}.tts-acpp-light[data-state="server_ready"]{background:#4d9bea}.tts-acpp-light[data-state="model_ready"]{background:#48bf78;box-shadow:0 0 5px #48bf78}.tts-acpp-light[data-state="error"]{background:#d85b5b}
      .tts-acpp-runtime{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:4px 8px;margin:-1px 0 6px;color:var(--descrip-text,#aaa);font-size:11px}.tts-acpp-stop{border:1px solid #6d4b4b;border-radius:5px;background:#3d2929;color:#efc5c5;padding:2px 6px;cursor:pointer}.tts-acpp-stop:hover{background:#543232}
      .tts-acpp-pills{display:flex;flex-wrap:wrap;gap:4px;margin-bottom:6px}
      .tts-acpp-pill{padding:2px 7px;border:1px solid transparent;border-radius:999px;font-size:11px;line-height:1.35;white-space:nowrap}.tts-acpp-pill.warn{border-color:#806635;background:#5b4929;color:#ffe0a3}.tts-acpp-pill.good{border-color:#38684e;background:#294d3b;color:#bdebd2}.tts-acpp-pill.info{border-color:#365f7d;background:#29485f;color:#c8e7ff}.tts-acpp-pill.muted{border-color:#4d565f;background:#343b42;color:#b9c1c9}
      .tts-acpp-detail{color:var(--descrip-text,#b8b8b8);margin-top:2px}.tts-acpp-release{color:var(--input-text,#c5c5c5)}.tts-acpp-summary{margin-top:6px;color:var(--input-text,#ddd);white-space:pre-wrap}
    </style><div class="tts-acpp-head"><div class="tts-acpp-title">audio.cpp capabilities</div><div class="tts-acpp-status"><span class="tts-acpp-light" data-state="unchecked"></span><span class="tts-acpp-status-text">Not checked</span></div></div><div class="tts-acpp-runtime"><span class="tts-acpp-memory" hidden></span><button class="tts-acpp-stop" type="button" hidden>Stop owned server</button></div><div class="tts-acpp-content" tabindex="0" role="region" aria-label="Model details"><div class="tts-acpp-pills"></div><div class="tts-acpp-details"></div><div class="tts-acpp-summary"></div></div>`;
    const content = panel.querySelector(".tts-acpp-content");
    content.addEventListener("wheel", (event) => {
        if (!event.ctrlKey && content.scrollHeight > content.clientHeight) event.stopPropagation();
    }, { passive: true });
    const setupButton = document.createElement("button");
    setupButton.type = "button";
    setupButton.textContent = "Runtime setup";
    setupButton.title = "Install or repair the optional server through Manager.";
    setupButton.addEventListener("click", openAudioCppSetup);
    panel.querySelector(".tts-acpp-runtime").prepend(setupButton);
    panel.querySelector(".tts-acpp-stop").addEventListener("click", async () => {
        const sessionId = node.__ttsAudioCppSessionId;
        if (!sessionId) return;
        const response = await api.fetchApi("/api/tts-audio-suite/audio-cpp-stop", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ session_id: sessionId }),
        });
        if (!response.ok) {
            const data = await response.json().catch(() => ({}));
            throw new Error(data.error || `Stop failed (${response.status})`);
        }
        refreshStatus(node, panel);
    });
    const panelWidget = node.addDOMWidget("audio_cpp_capabilities", "div", panel, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => PANEL_LAYOUT_HEIGHT,
        getHeight: () => PANEL_LAYOUT_HEIGHT,
    });
    panelWidget.serialize = false;
    panelWidget.serializeValue = () => undefined;
    panelWidget.computeSize = (inputWidth) => {
        const width = Array.isArray(inputWidth) ? inputWidth[0] : inputWidth;
        return [Math.max(PANEL_MIN_WIDTH, Number(width) || PANEL_MIN_WIDTH), PANEL_LAYOUT_HEIGHT];
    };
    panelWidget.getHeight = () => PANEL_LAYOUT_HEIGHT;
    panelWidget.computeLayoutSize = () => ({
        minWidth: PANEL_MIN_WIDTH,
        minHeight: PANEL_LAYOUT_HEIGHT,
    });
    panelWidget.options ??= {};
    panelWidget.options.minNodeSize = [PANEL_MIN_WIDTH, PANEL_LAYOUT_HEIGHT];
    setWidgetHeight(panelWidget, PANEL_LAYOUT_HEIGHT);
    if (panelWidget.element) {
        panelWidget.element.style.boxSizing = "border-box";
        panelWidget.element.style.width = "100%";
        panelWidget.element.style.maxWidth = "100%";
        panelWidget.element.style.height = `${PANEL_HEIGHT}px`;
        panelWidget.element.style.minHeight = `${PANEL_HEIGHT}px`;
        panelWidget.element.style.overflow = "hidden";
    }
    return panel;
}

function render(node, panel, data, capability) {
    if (!capability) return;
    node.__ttsAudioCppCapability = capability;
    const chosenPackage = syncPackageChoices(node, data, capability);
    const selectedPackage = widget(node, "connection_mode")?.value === "external_server" ? null : chosenPackage;
    const packageMetadata = selectedPackage?.metadata || {};
    const upstream = capability.upstream_capabilities || {};
    const upstreamSpeech = new Set(["tts", "clon", "vdes"].flatMap((task) => upstream[task] || []));
    syncTaskChoices(node, capability);
    panel.querySelector(".tts-acpp-title").textContent = capability.display_name;
    const pills = panel.querySelector(".tts-acpp-pills");
    pills.replaceChildren();
    if (capability.suite_support === "untested") {
        pills.append(pill("Untested in Suite", "warn", "The installed Audio.cpp release provides this loader. Suite-specific behavior has not been verified."));
    }
    const suiteTasks = new Set(capability.suite_tasks || []);
    if (suiteTasks.has("tts")) pills.append(pill("TTS", "good", "Text-to-speech is wired to the Suite's Unified Text and SRT nodes."));
    if (suiteTasks.has("asr")) pills.append(pill("ASR", "good", "Speech recognition is wired to the Suite's Unified ASR node."));
    if (suiteTasks.has("voice_conversion")) pills.append(pill("Voice conversion", "good", "Voice conversion is wired to the Suite's Unified Voice Changer node."));
    if (suiteTasks.has("asr")) appendAsrFeaturePills(pills, capability);
    const voiceMode = packageMetadata.voice_mode;
    if (voiceMode === "clone" || (!voiceMode && suiteTasks.has("tts") && capability.reference_audio !== "none")) {
        pills.append(pill("Voice clone", "info", "Uses reference audio for voice cloning or conditioning."));
    }
    if (["required", "required_per_speaker"].includes(capability.reference_audio)) {
        pills.append(pill("Reference required", "warn", "Generation requires reference audio."));
    }
    if (capability.reference_transcript === "required") {
        pills.append(pill("Transcript required", "warn", "The transcript matching the reference audio is required."));
    }
    if (voiceMode === "built_in" || (!voiceMode && capability.built_in_voices)) {
        pills.append(pill("Built-in voices", "info", "Includes model-provided voices."));
    } else if (!voiceMode && upstreamSpeech.has("built_in_voices")) {
        pills.append(pill("Built-in voices (upstream)", "info", "Declared by the Audio.cpp family. Availability depends on the selected package."));
    }
    if (voiceMode === "design" || (!voiceMode && capability.voice_design)) {
        pills.append(pill("Voice design", "info", "Can synthesize from a written voice description."));
    }
    if (capability.inline_controls) pills.append(pill("Inline controls", "info", "Suite-standard inline controls are translated for this family."));
    if (capability.native_multi_speaker?.supported) {
        const fullySupported = capability.native_multi_speaker.suite_status === "supported";
        const title = fullySupported
            ? "Native multi-speaker generation is supported by the Suite."
            : "Native multi-speaker support is partial in the Suite; see the model summary for details.";
        pills.append(pill(`Up to ${capability.native_multi_speaker.max_speakers} speakers`, fullySupported ? "info" : "warn", title));
    } else if (upstreamSpeech.has("multi_speaker")) {
        pills.append(pill("Multi-speaker (upstream)", "info", "Audio.cpp declares multi-speaker synthesis; native Suite speaker inputs are not wired for this family."));
    }
    const details = panel.querySelector(".tts-acpp-details");
    details.replaceChildren();
    const addDetail = (text) => {
        const item = document.createElement("div");
        item.className = "tts-acpp-detail";
        item.textContent = text;
        details.append(item);
        return item;
    };
    const packageDetail = addDetail(`Package: ${selectedPackage?.display_name || "external server / unresolved"}`);
    if (selectedPackage?.description) packageDetail.title = selectedPackage.description;
    if (selectedPackage?.format) {
        addDetail(`Format: ${[selectedPackage.format, selectedPackage.precision].filter(Boolean).join(" · ")}`);
    }
    addDetail(selectedPackage?.can_download === false
        ? "Download: install manually"
        : `Estimated download: ${formatBytes(selectedPackage?.estimated_download_bytes)}`);
    if (selectedPackage?.gated) addDetail("Download access: accept the source repository’s terms first.");
    if (packageMetadata.license) addDetail(`Model license: ${packageMetadata.license}`);
    if (selectedPackage?.source_url?.startsWith("https://huggingface.co/")) {
        const link = document.createElement("a");
        link.href = selectedPackage.source_url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = "Package files ↗";
        addDetail("").append(link);
    }
    if (suiteTasks.has("tts") && (!voiceMode || voiceMode === "clone")) {
        const audio = capability.reference_audio === "none" && capability.suite_support === "untested"
            ? "not declared" : capability.reference_audio.replaceAll("_", " ");
        const transcript = capability.reference_transcript === "none" && capability.suite_support === "untested"
            ? (capability.upstream_reference_transcript || "unknown") : capability.reference_transcript;
        addDetail(`Reference audio: ${audio}`);
        addDetail(`Reference transcript: ${transcript}${capability.reference_transcript === "none" && ["optional", "required"].includes(transcript) ? " (upstream)" : ""}`);
    }
    if (suiteTasks.has("asr") || suiteTasks.has("tts")) {
        const languages = packageMetadata.languages || capability.languages;
        addDetail(`${packageMetadata.languages ? "Package languages" : "Family languages"}: ${languages?.join(", ") || "not declared"}`);
    }
    if (suiteTasks.has("voice_conversion")) {
        addDetail("Inputs: source audio + target reference audio");
    }
    addDetail(`Suite: ${(capability.suite_tasks || []).join(" · ")}`);
    if (capability.upstream_status) addDetail(`Audio.cpp status: ${capability.upstream_status}`);
    const declaredFeatures = Object.entries(upstream).filter(([, tags]) => tags.length)
        .map(([task, tags]) => `${task}: ${[...new Set(tags)].map((tag) => tag.replaceAll("_", " ")).join(", ")}`);
    if (declaredFeatures.length) addDetail(`Audio.cpp declares: ${declaredFeatures.join("; ")}`);
    const releaseDetail = makeOriginalReleaseDetail(
        packageMetadata.original_release || capability.original_release, Boolean(packageMetadata.original_release),
    );
    if (releaseDetail) details.insertBefore(releaseDetail, details.children[1] || null);
    else if (selectedPackage) addDetail("Original release: not verified");
    const descriptions = [packageMetadata.summary, selectedPackage?.description, capability.summary,
        capability.description].map((value) => value?.trim()).filter(Boolean);
    const summary = panel.querySelector(".tts-acpp-summary");
    summary.replaceChildren(...[...new Set(descriptions)].map((value) => {
        const paragraph = document.createElement("p");
        paragraph.style.margin = "0 0 0.5em";
        paragraph.textContent = value === capability.summary?.trim() || value === capability.description?.trim()
            ? `Family: ${value}` : value;
        return paragraph;
    }));
    const content = panel.querySelector(".tts-acpp-content");
    const selection = `${capability.id}/${selectedPackage?.id || ""}`;
    if (content.dataset.model !== selection) {
        content.dataset.model = selection;
        content.scrollTop = 0;
    }
    syncSpeakers(node, capability);
    applyWidgetVisibility(node, capability);
}

function hookWidgetCallback(node, name, callback) {
    const item = widget(node, name);
    if (!item || item.__ttsAudioCppCallbackHooked) return;
    item.__ttsAudioCppCallbackHooked = true;
    const original = item.callback;
    item.callback = (...args) => {
        const result = original?.apply(item, args);
        callback();
        return result;
    };
}

app.registerExtension({
    name: "TTS_Audio_Suite.AudioCppCapabilities",
    async beforeConfigureGraph(graphData) {
        const affected = (graphData.nodes || []).filter((node) => node.type === TARGET
            && Array.isArray(node.widgets_values) && node.widgets_values[1] == null);
        if (!affected.length) return;
        const data = await manifest();
        const families = new Set(Object.keys(data.families || {}));
        for (const node of affected) {
            const values = node.widgets_values;
            let familyIndex = 1;
            while (values[familyIndex] == null && familyIndex < values.length) familyIndex += 1;
            if (familyIndex <= 1 || !families.has(values[familyIndex])) continue;
            // Previous job-filter DOM widgets occupied an input slot. LiteGraph
            // saved their null placeholders while ComfyUI skipped them on load.
            values.splice(1, familyIndex - 1);
            backendWidgetDefinitions.forEach(([_name, definition], index) => {
                if (definition[0] === "BOOLEAN" && typeof values[index] !== "boolean") {
                    values[index] = definition[1]?.default ?? false;
                }
            });
        }
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if ((nodeData?.name || nodeData?.comfyClass) !== TARGET) return;
        backendWidgetDefinitions = Object.entries({ ...nodeData.input.required, ...nodeData.input.optional })
            .filter(([_name, definition]) => Array.isArray(definition[0]) || ["STRING", "INT", "FLOAT", "BOOLEAN"].includes(definition[0]));
        const original = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function() {
            const result = original?.apply(this, arguments);
            addAdvancedToggle(this);
            const panel = makePanel(this);
            const update = () => manifest().then((data) => {
                const familyId = syncFamilyChoices(this, data);
                this.__ttsAudioCppFamiliesByJob[this.__ttsAudioCppJobFilter || "all"] = familyId;
                render(this, panel, data, data.families?.[familyId]);
            }).catch((error) => {
                panel.querySelector(".tts-acpp-summary").textContent = error.message;
            });
            panel.querySelector(".tts-acpp-content").before(makeJobFilter(this, update));
            hookWidgetCallback(this, "family", update);
            hookWidgetCallback(this, "package_id", update);
            hookWidgetCallback(this, "task", update);
            hookWidgetCallback(this, "connection_mode", update);
            hookWidgetCallback(this, "backend", () => applyWidgetVisibility(this, this.__ttsAudioCppCapability));
            const refresh = () => refreshStatus(this, panel);
            this.__ttsAudioCppStatusRefresh = refresh;
            setTimeout(() => { update(); refresh(); }, 0);
            this.__ttsAudioCppStatusTimer = setInterval(refresh, 5000);
            return result;
        };
        const removed = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function() {
            clearInterval(this.__ttsAudioCppStatusTimer);
            if (this.__ttsAudioCppResizeFrame) cancelAnimationFrame(this.__ttsAudioCppResizeFrame);
            return removed?.apply(this, arguments);
        };
        const connectionChanged = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function(type, index) {
            const result = connectionChanged?.apply(this, arguments);
            if (inputIsSpeaker(this.inputs?.[index])) {
                const family = widget(this, "family")?.value;
                manifest().then((data) => syncSpeakers(this, data.families?.[family]));
            }
            return result;
        };
    },
    setup() {
        for (const eventName of ["executing", "executed", "execution_error"]) {
            api.addEventListener(eventName, () => {
                for (const node of app.graph?._nodes || []) node.__ttsAudioCppStatusRefresh?.();
            });
        }
    },
});
