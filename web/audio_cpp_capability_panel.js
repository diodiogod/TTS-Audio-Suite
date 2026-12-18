import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { openAudioCppSetup } from "./audio_cpp_setup.js";
import { createModelPanel, renderModelOverview } from "./audio_cpp_model_details.js";
import { activeModelFilterCount, modelInlineControls, openAudioCppModelFilters } from "./audio_cpp_model_filters.js";

const TARGET = "AudioCppEngineNode";
const ENDPOINT = "/api/tts-audio-suite/audio-cpp-capabilities";
const STATUS_ENDPOINT = "/api/tts-audio-suite/audio-cpp-status";
const PANEL_MIN_WIDTH = 360;
const PANEL_BOTTOM_PADDING = 14;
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
let bundledManifestUntil = 0;
let backendWidgetDefinitions = [];

function manifest() {
    if (bundledManifestUntil && Date.now() >= bundledManifestUntil) {
        bundledManifestUntil = 0;
        manifestPromise = undefined;
    }
    manifestPromise ??= api.fetchApi(ENDPOINT).then((response) => {
        if (!response.ok) throw new Error(`Capability request failed (${response.status})`);
        return response.json();
    }).then((data) => {
        // A busy runtime can temporarily return the bundled catalog. Reuse it
        // during a single UI interaction, but let later changes or Filters retry.
        if (data.catalog_source === "bundled") bundledManifestUntil = Date.now() + 1000;
        return data;
    }).catch((error) => {
        manifestPromise = undefined;
        throw error;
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
    const previousMin = node.__ttsAudioCppMinHeight ?? node.size[1];
    const extraHeight = Math.max(0, node.size[1] - previousMin);
    if (node.__ttsAudioCppResizeFrame) cancelAnimationFrame(node.__ttsAudioCppResizeFrame);
    node.__ttsAudioCppResizeFrame = requestAnimationFrame(() => {
        node.__ttsAudioCppResizeFrame = 0;
        const computed = node.computeSize();
        const width = Math.max(Number(node.size?.[0]) || 0, PANEL_MIN_WIDTH, Number(computed?.[0]) || 0);
        const minHeight = Number(computed?.[1]) || node.size[1];
        node.__ttsAudioCppMinHeight = minHeight;
        const height = minHeight + extraHeight;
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
    const nativeMode = !external && ["supported", "experimental"].includes(capability.native_multi_speaker?.suite_status);
    setWidgetVisible(node, "speaker_mode", nativeMode);
    const speakerMode = widget(node, "speaker_mode");
    if (!nativeMode && speakerMode) speakerMode.value = "Custom Character Switching";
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

function selectedPackageId(node, capability) {
    const selection = widget(node, "package_id")?.value;
    return selection === "auto" ? capability.recommended_package_id : selection;
}

function syncPackageChoices(node, data, capability) {
    const packageWidget = widget(node, "package_id");
    if (!packageWidget || !capability) return null;
    const allowed = ["auto", ...(capability.packages || [])];
    packageWidget.options ??= {};
    packageWidget.options.values = allowed;
    if (!allowed.includes(String(packageWidget.value))) packageWidget.value = "auto";
    return data.packages?.[selectedPackageId(node, capability)] || null;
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
        server_ready: "Server connected",
        model_ready: "Model ready",
        error: "Status unavailable",
    };
    light.dataset.state = state;
    label.textContent = labels[state] || state;
    label.title = {
        server_ready: "Server connected · model not confirmed",
        model_ready: "Server connected · model ready",
    }[state] || label.textContent;
    const memory = panel.querySelector(".tts-acpp-memory");
    const stop = panel.querySelector(".tts-acpp-stop");
    node.__ttsAudioCppSessionId = status?.session_id || "";
    if (status?.pid) {
        const privateGb = status.private_bytes ? ` · ${(status.private_bytes / 1073741824).toFixed(1)} GB private` : "";
        memory.textContent = `PID ${status.pid}${privateGb}`;
    }
    stop.hidden = !(status?.owned && ["server_ready", "model_ready"].includes(state));
    panel.querySelector(".tts-acpp-runtime").hidden = !status?.pid;
}

function packageStatusQuery(node) {
    const capability = node.__ttsAudioCppCapability;
    const mode = widget(node, "connection_mode")?.value || "auto";
    if (!capability || capability.id !== widget(node, "family")?.value
            || mode === "external_server" || String(widget(node, "model_path")?.value || "").trim()) return "";
    const packageId = selectedPackageId(node, capability);
    return capability.packages?.includes(packageId)
        ? new URLSearchParams({ package_id: packageId, connection_mode: mode }).toString()
        : "";
}

function setOnDiskBadge(panel, onDisk) {
    const badge = panel.querySelector(".tts-acpp-on-disk");
    const hidden = !onDisk;
    if (badge && badge.hidden !== hidden) badge.hidden = hidden;
}

async function refreshStatus(node, panel) {
    const query = packageStatusQuery(node);
    if (node.__ttsAudioCppDiskQuery !== query) {
        node.__ttsAudioCppDiskQuery = query;
        setOnDiskBadge(panel, false);
    }
    const token = node.__ttsAudioCppStatusToken = {};
    try {
        const response = await api.fetchApi(query ? `${STATUS_ENDPOINT}?${query}` : STATUS_ENDPOINT);
        if (!response.ok) throw new Error(`Status request failed (${response.status})`);
        const data = await response.json();
        if (token !== node.__ttsAudioCppStatusToken) return;
        renderStatus(node, panel, data.sessions);
        setOnDiskBadge(panel, Boolean(query && query === packageStatusQuery(node) && data.package_on_disk === true));
    } catch (_error) {
        if (token !== node.__ttsAudioCppStatusToken) return;
        renderStatus(node, panel, [], true);
        setOnDiskBadge(panel, false);
    }
}

function inputIsSpeaker(input) {
    return /^speaker(?:[2-9]|[1-9][0-9]+)$/.test(String(input?.name || ""));
}

function syncSpeakers(node, capability) {
    const native = capability?.native_multi_speaker || {};
    const linked = new Set((node.inputs || [])
        .filter((input) => inputIsSpeaker(input) && input.link != null).map((input) => input.name));
    let next = 2;
    while (linked.has(`speaker${next}`)) next += 1;
    const available = native.supported && (native.max_speakers == null || next <= native.max_speakers)
        ? `speaker${next}` : null;
    // Show one spare socket, and never renumber a connected voice when a gap opens.
    for (let index = (node.inputs || []).length - 1; index >= 0; index -= 1) {
        const input = node.inputs[index];
        if (inputIsSpeaker(input) && input.link == null && input.name !== available) node.removeInput(index);
    }
    if (available && !(node.inputs || []).some((input) => input.name === available)) {
        node.addInput(available, "*");
    }
    for (const input of (node.inputs || []).filter(inputIsSpeaker)) {
        input.label = `Speaker ${input.name.slice(7)}`;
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
            "Audio.cpp declares speaker turns; this has not been verified in the Suite."));
    } else if (features.diarization === "none") {
        container.append(pill("No diarization", "muted", "This family does not return speaker-attributed turns."));
    } else {
        container.append(pill("Diarization unknown", "muted", "Speaker-attributed turns have not been verified for this family."));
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
            "Needs aligner",
            "warn",
            "Word timestamps require the separate Qwen3 Forced Aligner model.",
        ));
    } else if (declared.includes("word_timestamps")) {
        container.append(pill("Word timing (upstream)", "info",
            "Audio.cpp declares word timestamps; package requirements and Suite output are not verified."));
    } else if (timing === "none") {
        container.append(pill(
            "No timestamps",
            "muted",
            "This ASR family currently returns transcription text without timing alignment.",
        ));
    } else {
        container.append(pill("Timing unknown", "muted", "Timestamp support has not been verified for this family."));
    }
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
    const filtersByJob = new Map();
    const browse = document.createElement("button");
    browse.type = "button";
    browse.className = "tts-acpp-browse";
    browse.title = "Find a package by name or capability without changing the current model.";
    browse.setAttribute("aria-haspopup", "dialog");
    const updateBrowseButton = () => {
        const filters = filtersByJob.get(node.__ttsAudioCppJobFilter);
        const count = filters ? activeModelFilterCount(filters) : 0;
        browse.textContent = count ? `Filters · ${count}` : "Filters";
        browse.classList.toggle("active", count > 0);
    };
    const element = document.createElement("div");
    element.className = "tts-acpp-job-filter";
    element.innerHTML = `<style>
      .tts-acpp-job-filter{box-sizing:border-box;width:100%;height:30px;display:flex;align-items:center;gap:5px;padding:1px 4px;color:var(--descrip-text,#aaa);font:11px/1.2 sans-serif}
      .tts-acpp-job-label{flex:0 0 auto;margin-right:2px}
      .tts-acpp-job-button{flex:1 1 0;min-width:0;height:24px;padding:0 8px;border:1px solid var(--border-color,#555);border-radius:999px;background:color-mix(in srgb,var(--comfy-menu-bg,#202020) 82%,#50657a 18%);color:var(--descrip-text,#bbb);cursor:pointer;font:600 11px/1 sans-serif}
      .tts-acpp-job-button:hover{border-color:#718ba4;color:var(--input-text,#eee)}
      .tts-acpp-job-button.active{border-color:#4d9bea;background:color-mix(in srgb,#28638b 72%,var(--comfy-menu-bg,#202020));color:#e3f3ff;box-shadow:0 0 0 1px color-mix(in srgb,#4d9bea 25%,transparent) inset}
      .tts-acpp-browse{flex:none;height:24px;white-space:nowrap;padding:0 6px;border:1px solid var(--border-color,#555);border-radius:5px;background:var(--comfy-input-bg,#252525);color:var(--input-text,#ddd);font:600 11px/1 sans-serif;cursor:pointer}
      .tts-acpp-browse:is(:hover,.active){border-color:#4d9bea;color:#c4e6ff}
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
                updateBrowseButton();
                onChange();
            });
        });
        element.append(button);
    }
    browse.onclick = async () => {
        browse.disabled = true;
        try {
            const data = await manifest();
            if (!element.isConnected) return;
            syncFamilyChoices(node, data);
            const job = JOB_FILTERS.find(({ id }) => id === node.__ttsAudioCppJobFilter) || JOB_FILTERS[0];
            if (!filtersByJob.has(job.id)) filtersByJob.set(job.id, { query: "", facets: {} });
            const familyWidget = widget(node, "family");
            const packageWidget = widget(node, "package_id");
            const capability = data.families?.[familyWidget?.value];
            const readOnlyReason = widget(node, "connection_mode")?.value === "external_server"
                ? "Browse only: choose the active model on your external server."
                : String(widget(node, "model_path")?.value || "").trim()
                  ? "Browse only: clear model_path before choosing a catalog package."
                  : "";
            node.__ttsAudioCppCloseFilters = openAudioCppModelFilters({
                data, job, filters: filtersByJob.get(job.id), readOnlyReason,
                currentPackageId: !readOnlyReason && capability ? selectedPackageId(node, capability) : "",
                onChange: updateBrowseButton,
                onClose: () => {
                    node.__ttsAudioCppCloseFilters = null;
                    if (browse.isConnected) browse.focus();
                },
                onPick: (family, model) => {
                    if (readOnlyReason || !familyWidget || !packageWidget) return false;
                    node.graph?.beforeChange?.();
                    familyWidget.value = family.id;
                    syncPackageChoices(node, data, family);
                    packageWidget.value = model.id;
                    syncTaskChoices(node, family);
                    node.graph?.afterChange?.();
                    onChange();
                },
            });
        } catch (error) {
            app.extensionManager.toast.add({ severity: "error", summary: "Audio.cpp model filters", detail: error.message });
        } finally {
            browse.disabled = false;
        }
    };
    element.append(browse);
    refreshJobFilterButtons(node, element);
    updateBrowseButton();

    return element;
}

function makePanel(node) {
    const host = document.createElement("div");
    const panel = createModelPanel();
    panel.querySelector(".tts-acpp-setup").addEventListener("click", openAudioCppSetup);
    const stop = panel.querySelector(".tts-acpp-stop");
    stop.addEventListener("click", async () => {
        const sessionId = node.__ttsAudioCppSessionId;
        if (stop.hidden || !sessionId) return;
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
    host.append(panel);
    let layoutHeight = PANEL_BOTTOM_PADDING;
    const getHeight = () => layoutHeight;
    const panelWidget = node.addDOMWidget("audio_cpp_capabilities", "div", host, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: getHeight,
        getHeight,
    });
    panelWidget.serialize = false;
    panelWidget.serializeValue = () => undefined;
    panelWidget.getHeight = getHeight;
    panelWidget.computeLayoutSize = () => ({
        minWidth: 0,
        minHeight: layoutHeight,
    });
    // LiteGraph adds combo-widget padding to computeLayoutSize().minWidth.
    // Apply the width floor to the whole node instead, including during drags.
    const computeSize = node.computeSize;
    node.computeSize = function(out) {
        const size = computeSize.call(this, out);
        size[0] = Math.max(size[0], PANEL_MIN_WIDTH);
        return size;
    };
    const description = panel.querySelector(".tts-acpp-description");
    let descriptionExtra = 0;
    const observer = new ResizeObserver(() => {
        if (!panel.offsetHeight) return;
        // Only the compact card contributes to LiteGraph's minimum size.
        // Otherwise dragging down raises the minimum and prevents shrinking.
        const twoLines = 2 * parseFloat(getComputedStyle(description).lineHeight);
        const compactHeight = panel.offsetHeight - Math.max(0, description.offsetHeight - twoLines);
        if (compactHeight + PANEL_BOTTOM_PADDING !== layoutHeight) {
            layoutHeight = compactHeight + PANEL_BOTTOM_PADDING;
            resizeNodeToContent(node);
        }
        const extra = Math.floor(Math.max(0, Math.min(
            host.clientHeight - compactHeight,
            node.size[1] - (node.__ttsAudioCppMinHeight ?? node.size[1]),
        )));
        if (extra !== descriptionExtra) {
            descriptionExtra = extra;
            description.style.setProperty("--tts-acpp-description-extra", `${extra}px`);
        }
    });
    node.__ttsAudioCppPanelObserver = observer;
    observer.observe(panel);
    observer.observe(host);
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
    const title = panel.querySelector(".tts-acpp-title");
    title.title = title.textContent = capability.display_name;
    const pills = panel.querySelector(".tts-acpp-pills");
    pills.replaceChildren();
    if (capability.suite_support === "untested") {
        pills.append(pill("Untested in Suite", "warn", "The installed Audio.cpp release provides this loader. Suite-specific behavior has not been verified."));
    }
    const suiteTasks = new Set(capability.suite_tasks || []);
    if (suiteTasks.has("tts")) pills.append(pill("TTS", "good", "Works with TTS Text and SRT. Type \\[laughs] to pass [laughs] through to a model that supports it."));
    if (suiteTasks.has("asr")) pills.append(pill("ASR", "good", "Speech recognition is wired to the Suite's Unified ASR node."));
    if (suiteTasks.has("voice_conversion")) pills.append(pill("VC", "good", "Voice conversion is wired to the Suite's Unified Voice Changer node."));
    const voiceMode = packageMetadata.voice_mode;
    const referenceRequired = ["required", "required_per_speaker"].includes(capability.reference_audio);
    const transcriptPolicy = capability.reference_transcript_policy || capability.reference_transcript;
    if ((!voiceMode || voiceMode === "clone") && ["required", "required_with_audio"].includes(transcriptPolicy)) {
        pills.append(pill(referenceRequired ? "Ref + transcript" : "Transcript for cloning", "warn", "Provide the transcript matching the reference audio when cloning a voice."));
    } else if (referenceRequired) {
        pills.append(pill("Reference required", "warn", "Generation requires reference audio."));
    }
    if (suiteTasks.has("asr")) appendAsrFeaturePills(pills, capability);
    if (voiceMode === "clone" || (!voiceMode && suiteTasks.has("tts") && capability.reference_audio !== "none")) {
        pills.append(pill("Voice clone", "info", "Uses reference audio for voice cloning or conditioning."));
    }
    if (voiceMode === "built_in" || (!voiceMode && capability.built_in_voices)) {
        pills.append(pill("Built-in voices", "info", "Includes model-provided voices."));
    } else if (!voiceMode && upstreamSpeech.has("built_in_voices")) {
        pills.append(pill("Built-in voices (upstream)", "info", "Declared by the Audio.cpp family. Availability depends on the selected package."));
    }
    if (voiceMode === "design" || (!voiceMode && capability.voice_design)) {
        pills.append(pill("Voice design", "info", "Can synthesize from a written voice description."));
    }
    if (modelInlineControls(capability, selectedPackage)) pills.append(pill("Inline controls", "info", "Use the model's native inline controls. The Suite does not translate them."));
    if (capability.native_multi_speaker?.supported) {
        const { max_speakers, suite_status, references } = capability.native_multi_speaker;
        const experimental = suite_status === "experimental";
        const requirement = {
            audio: "Each speaker needs reference audio.",
            audio_and_transcript: "Each speaker needs reference audio and its matching transcript.",
            optional_audio_and_transcript: "Cloned voices need audio and its transcript. Unconnected voices are generated by the model.",
        }[references];
        const title = [
            "Native dialogue for local TTS Text and compatible SRT cues.",
            requirement,
            experimental ? "Experimental: native generation has not been verified in the Suite." : "",
        ].filter(Boolean).join(" ");
        const speakersLabel = max_speakers == null ? "Native multi-speaker" : `Up to ${max_speakers} speakers`;
        pills.append(pill(`${speakersLabel}${experimental ? " (experimental)" : ""}`, experimental ? "warn" : "info", title));
    } else if (upstreamSpeech.has("multi_speaker")) {
        pills.append(pill("Multi-speaker (upstream)", "info", "Audio.cpp declares multi-speaker synthesis; native Suite speaker inputs are not wired for this family."));
    }
    renderModelOverview(panel, capability, selectedPackage);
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
            const refresh = () => refreshStatus(this, panel);
            const update = () => manifest().then((data) => {
                const familyId = syncFamilyChoices(this, data);
                this.__ttsAudioCppFamiliesByJob[this.__ttsAudioCppJobFilter || "all"] = familyId;
                render(this, panel, data, data.families?.[familyId]);
                refresh();
            }).catch((error) => {
                const label = panel.querySelector(".tts-acpp-package");
                label.title = label.textContent = error.message;
                refresh();
            });
            panel.querySelector(".tts-acpp-content").before(makeJobFilter(this, update));
            hookWidgetCallback(this, "family", update);
            hookWidgetCallback(this, "package_id", update);
            hookWidgetCallback(this, "task", update);
            hookWidgetCallback(this, "connection_mode", update);
            hookWidgetCallback(this, "model_path", refresh);
            hookWidgetCallback(this, "backend", () => applyWidgetVisibility(this, this.__ttsAudioCppCapability));
            this.__ttsAudioCppStatusRefresh = refresh;
            setTimeout(update, 0);
            this.__ttsAudioCppStatusTimer = setInterval(refresh, 5000);
            return result;
        };
        const removed = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function() {
            this.__ttsAudioCppCloseFilters?.();
            clearInterval(this.__ttsAudioCppStatusTimer);
            this.__ttsAudioCppStatusToken = null;
            this.__ttsAudioCppPanelObserver?.disconnect();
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
