export function createModelPanel() {
    const panel = document.createElement("div");
    panel.className = "tts-acpp-panel";
    panel.innerHTML = `<style>
      .tts-acpp-panel{box-sizing:border-box;width:100%;display:grid;gap:6px;padding:9px 10px;border:1px solid var(--border-color,#454545);border-radius:7px;background:color-mix(in srgb,var(--comfy-menu-bg,#202020) 90%,#4d78a8 10%);color:var(--input-text,#ddd);font:12px/1.35 sans-serif}
      .tts-acpp-panel [hidden]{display:none!important}
      .tts-acpp-head,.tts-acpp-header-actions,.tts-acpp-status-display{display:flex;align-items:center;gap:6px}
      .tts-acpp-head{justify-content:space-between;min-width:0}
      .tts-acpp-title{min-width:0;font-weight:650;font-size:13px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
      .tts-acpp-header-actions,.tts-acpp-status{flex:none;font-size:11px;white-space:nowrap}
      .tts-acpp-status{display:grid;align-items:center;color:var(--descrip-text,#aaa)}
      .tts-acpp-status-display,.tts-acpp-stop{grid-area:1/1}
      .tts-acpp-setup,.tts-acpp-stop{border:1px solid var(--border-color,#555);border-radius:5px;background:var(--comfy-input-bg,#252525);color:var(--input-text,#ddd);font:inherit;padding:2px 6px;cursor:pointer}
      .tts-acpp-setup{display:inline-flex;align-items:center;gap:4px}.tts-acpp-setup:hover{border-color:#718ba4}
      .tts-acpp-setup svg{width:12px;height:12px;flex:none}
      .tts-acpp-light{width:8px;height:8px;border-radius:50%;background:#777;box-shadow:0 0 0 2px color-mix(in srgb,#777 25%,transparent)}.tts-acpp-light[data-state="configured"]{background:#929ca4}.tts-acpp-light[data-state="server_ready"]{background:#4d9bea}.tts-acpp-light[data-state="model_ready"]{background:#48bf78;box-shadow:0 0 5px #48bf78}.tts-acpp-light[data-state="error"]{background:#d85b5b}
      .tts-acpp-stop{opacity:0;pointer-events:none;border-color:#a66363;background:#543232;color:#ffe0e0}
      .tts-acpp-stop:focus-visible{opacity:1;pointer-events:auto;outline:2px solid #ef9c9c;outline-offset:1px}
      @media (hover:hover){.tts-acpp-status:hover .tts-acpp-stop{opacity:1;pointer-events:auto}}
      @media (hover:none){.tts-acpp-stop{opacity:1;pointer-events:auto}}
      .tts-acpp-runtime{color:var(--descrip-text,#aaa);font-size:11px}
      .tts-acpp-content,.tts-acpp-model{display:grid;min-width:0;gap:4px}
      .tts-acpp-pills{display:flex;flex-wrap:wrap;gap:4px}
      .tts-acpp-pills:empty,.tts-acpp-facts:empty{display:none}
      .tts-acpp-pill{padding:2px 7px;border:1px solid transparent;border-radius:5px;font-size:11px;line-height:1.35;white-space:nowrap}.tts-acpp-pill.warn{border-color:#806635;background:#5b4929;color:#ffe0a3}.tts-acpp-pill.good{border-color:#38684e;background:#294d3b;color:#bdebd2}.tts-acpp-pill.info{border-color:#365f7d;background:#29485f;color:#c8e7ff}.tts-acpp-pill.muted{border-color:#4d565f;background:#343b42;color:#b9c1c9}
      .tts-acpp-package{font-weight:600;color:color-mix(in srgb,var(--input-text,#ddd) 55%,var(--fg-color,#fff));overflow-wrap:anywhere}
      .tts-acpp-facts{display:flex;flex-wrap:wrap;gap:2px 6px;font-size:11px;color:var(--input-text,#ddd)}
      .tts-acpp-facts>span{white-space:nowrap}
      .tts-acpp-facts>span:not([hidden])~span:not([hidden])::before{content:"·";margin-right:6px;color:var(--descrip-text,#aaa)}
      .tts-acpp-on-disk{display:inline-flex;align-items:center;gap:4px;padding:0 5px;border:1px solid #38684e;border-radius:5px;background:#294d3b;color:#bdebd2}
      .tts-acpp-on-disk svg{width:12px;height:12px;flex:none}
      .tts-acpp-description{margin:0;line-height:16px;max-height:calc(2lh + var(--tts-acpp-description-extra,0px));color:color-mix(in srgb,var(--input-text,#ddd) 70%,var(--fg-color,#fff));overflow-wrap:anywhere;overflow-y:auto;overscroll-behavior:contain;scrollbar-width:thin;scrollbar-gutter:stable;scrollbar-color:transparent transparent;user-select:text}
      .tts-acpp-description:is(:hover,:focus-visible){scrollbar-color:color-mix(in srgb,var(--input-text,#ddd) 55%,transparent) transparent}
      .tts-acpp-details{border-top:1px solid var(--border-color,#555);margin-top:2px;padding-top:5px}
      .tts-acpp-details summary{width:fit-content;color:var(--link-color,#8ecbff);cursor:pointer}
      .tts-acpp-report{margin:6px 0 0;display:grid;grid-template-columns:auto minmax(0,1fr);gap:4px 8px;overflow-wrap:anywhere;user-select:text}
      .tts-acpp-report dt{max-width:112px;color:color-mix(in srgb,var(--input-text,#ddd) 76%,var(--descrip-text,#aaa))}
      .tts-acpp-report dd{margin:0}
      .tts-acpp-description-notes{margin-top:7px;overflow-wrap:anywhere;user-select:text}
      .tts-acpp-description-notes p{margin:2px 0 0}
    </style>
    <div class="tts-acpp-head">
      <strong class="tts-acpp-title">audio.cpp capabilities</strong>
      <div class="tts-acpp-header-actions">
        <div class="tts-acpp-status">
          <span class="tts-acpp-status-display"><span class="tts-acpp-light" data-state="unchecked" aria-hidden="true"></span><span class="tts-acpp-status-text">Not checked</span></span>
          <button class="tts-acpp-stop" type="button" title="Stop the audio.cpp server started by the Suite" hidden>Stop server</button>
        </div>
        <button class="tts-acpp-setup" type="button" title="Install or repair the optional server through Manager." aria-label="Runtime setup">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" aria-hidden="true">
            <path d="M10 2h4l.6 3 1.8 1 2.9-1 2 3.5-2.2 2v3l2.2 2-2 3.5-2.9-1-1.8 1-.6 3h-4l-.6-3-1.8-1-2.9 1-2-3.5 2.2-2v-3l-2.2-2 2-3.5 2.9 1 1.8-1z"/>
            <circle cx="12" cy="12" r="2.8"/>
          </svg>
          Setup
        </button>
      </div>
    </div>
    <div class="tts-acpp-runtime" hidden><span class="tts-acpp-memory"></span></div>
    <div class="tts-acpp-content">
      <div class="tts-acpp-pills"></div>
      <div class="tts-acpp-model">
        <strong class="tts-acpp-package"></strong>
        <div class="tts-acpp-facts"></div>
        <p class="tts-acpp-description" role="region" aria-label="Model description" tabindex="0" hidden></p>
      </div>
      <details class="tts-acpp-details" hidden><summary>Model details</summary><div class="tts-acpp-details-body"></div></details>
    </div>`;
    const description = panel.querySelector(".tts-acpp-description");
    description.addEventListener("wheel", (event) => {
        if (event.deltaY && !event.ctrlKey && !event.metaKey && description.scrollHeight > description.clientHeight) {
            event.stopPropagation();
        }
    }, { passive: true });
    return panel;
}

export function formatBytes(bytes) {
    const value = Number(bytes);
    if (!Number.isFinite(value) || value <= 0) return "unavailable";
    if (value >= 1073741824) return `${(value / 1073741824).toFixed(2)} GB`;
    return `${(value / 1048576).toFixed(1)} MB`;
}

export function formatOriginalRelease(release, compact = false) {
    const raw = String(release?.date || "").trim();
    if (!raw) return "";
    const match = /^(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?$/.exec(raw);
    if (!match) return raw;
    const [, year, month, day] = match;
    if (!month || release?.precision === "year") return year;
    const exactDay = !compact && day && release?.precision === "day";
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
    const detail = document.createElement("span");
    const dateKind = release.source_type === "hf_commit_proxy" ? "date estimate" : "release";
    detail.textContent = `${formatted} · original ${isPackageRelease ? "model" : "family"} ${dateKind}`;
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

function languageSummary(capability, metadata) {
    const languageKeys = [...new Set((metadata.languages || capability.languages || [])
        .map((value) => value.trim().toLowerCase()).filter((value) => value && value !== "auto"))];
    if (!languageKeys.length) return null;
    const bases = [...new Set(languageKeys.map((code) => code.split(/[-_]/)[0]))];
    const tooltip = `${metadata.languages ? "Package" : "Family"} languages: ${languageKeys.join(", ")}`;
    if (bases.includes("multilingual")) return { text: "Multilingual", tooltip };
    if (bases.length > 3) return { text: `${bases.length} languages`, tooltip };
    if (metadata.languages && bases.length === 1) {
        const names = new Intl.DisplayNames(["en"], { type: "language", fallback: "none" });
        const code = bases[0];
        const name = /^[a-z]{2,3}$/.test(code) ? names.of(code) : null;
        return { text: name ? `${name} only` : code.toUpperCase(), tooltip };
    }
    return { text: bases.map((code) => code.toUpperCase()).join(" / "), tooltip };
}

function modelDescriptions(capability, selectedPackage) {
    const clean = (text) => typeof text === "string" ? text.trim().replace(/\s+/g, " ") : "";
    // The overview describes the family and should not change with the package.
    const overview = clean(capability.description) || clean(capability.summary);
    const packageNotes = [...new Set([
        clean(selectedPackage?.metadata?.summary), clean(selectedPackage?.description),
    ])].filter((text) => text && text !== overview);
    return { overview, packageNotes };
}

export function renderModelOverview(panel, capability, selectedPackage) {
    const metadata = selectedPackage?.metadata || {};
    const name = panel.querySelector(".tts-acpp-package");
    name.textContent = selectedPackage?.display_name || "External server / unresolved package";
    name.title = name.textContent;

    const facts = [];
    if (selectedPackage) {
        const size = formatBytes(selectedPackage.estimated_download_bytes);
        facts.push({
            text: selectedPackage.can_download === false ? "Manual download" : size === "unavailable" ? "Size unknown" : size,
            tooltip: "Estimated package download size, not runtime memory usage.",
        });
    }
    const release = metadata.original_release || capability.original_release;
    const date = formatOriginalRelease(release, true);
    if (date) {
        const estimate = release.source_type === "hf_commit_proxy" ? "~" : "";
        facts.push({
            text: `${metadata.original_release ? "" : "Family "}${estimate}${date}`,
            tooltip: `${formatOriginalRelease(release)}. ${originalReleaseTooltip(release)}`,
        });
    }
    const languages = languageSummary(capability, metadata);
    if (languages) facts.push(languages);

    const line = panel.querySelector(".tts-acpp-facts");
    line.replaceChildren(...facts.map(({ text, tooltip }) => {
        const part = document.createElement("span");
        part.textContent = text;
        part.title = tooltip;
        return part;
    }));
    if (selectedPackage) {
        const badge = document.createElement("span");
        badge.className = "tts-acpp-on-disk";
        badge.hidden = true;
        badge.title = "The selected package and its known dependencies are available in configured local model folders.";
        badge.innerHTML = `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><rect x="2" y="7" width="12" height="6" rx="1.5"/><path d="M2 8l2-4h8l2 4m-9 2.5h.1m3 0h.1"/></svg>On disk`;
        line.prepend(badge);
    }

    const { overview, packageNotes } = modelDescriptions(capability, selectedPackage);
    const description = panel.querySelector(".tts-acpp-description");
    if (description.textContent !== overview) {
        description.textContent = overview;
        description.scrollTop = 0;
    }
    description.hidden = !overview;

    const disclosure = panel.querySelector(".tts-acpp-details");
    renderInlineDetails(disclosure.querySelector(".tts-acpp-details-body"), capability, selectedPackage, packageNotes);
    disclosure.hidden = false;
}

function renderInlineDetails(body, capability, selectedPackage, packageNotes) {
    const packageMetadata = selectedPackage?.metadata || {};
    const suiteTasks = new Set(capability.suite_tasks || []);
    const upstream = capability.upstream_capabilities || {};
    const voiceMode = packageMetadata.voice_mode;
    const details = document.createElement("dl");
    details.className = "tts-acpp-report";
    const addDetail = (label, value) => {
        const term = document.createElement("dt");
        term.textContent = label;
        const item = document.createElement("dd");
        item.append(value);
        details.append(term, item);
    };
    if (selectedPackage?.id) {
        const code = document.createElement("code");
        code.textContent = selectedPackage.id;
        addDetail("Package ID", code);
    }
    const releaseDetail = makeOriginalReleaseDetail(
        packageMetadata.original_release || capability.original_release, Boolean(packageMetadata.original_release),
    );
    if (releaseDetail || selectedPackage) addDetail("Release", releaseDetail || "Not verified");
    if (suiteTasks.has("asr") || suiteTasks.has("tts")) {
        const languages = packageMetadata.languages || capability.languages;
        addDetail(packageMetadata.languages ? "Package languages" : "Family languages", languages?.join(", ") || "Not declared");
    }
    if (selectedPackage) {
        if (selectedPackage.format) addDetail("Format", [selectedPackage.format, selectedPackage.precision].filter(Boolean).join(" · "));
        if (selectedPackage.gated) addDetail("Download access", "Accept the source repository’s terms first.");
        if (selectedPackage.source_url?.startsWith("https://huggingface.co/")) {
            const link = document.createElement("a");
            link.href = selectedPackage.source_url;
            link.target = "_blank";
            link.rel = "noopener noreferrer";
            link.textContent = "Package files ↗";
            addDetail("Source", link);
        }
    }
    if (packageMetadata.license) addDetail("Model license", packageMetadata.license);
    if (suiteTasks.has("tts") && (!voiceMode || voiceMode === "clone")) {
        const audio = capability.reference_audio === "none" && capability.suite_support === "untested"
            ? "not declared" : (capability.reference_audio || "not declared").replaceAll("_", " ");
        const transcript = capability.reference_transcript_policy || capability.upstream_reference_transcript || "unknown";
        addDetail("Reference audio", audio);
        addDetail("Reference transcript", {
            required: "Required for cloning", required_with_audio: "Required with reference audio",
            optional: "Accepted when available", unsupported: "Not accepted (audio only)", unknown: "Not declared",
        }[transcript] || transcript);
    }
    if (suiteTasks.has("voice_conversion")) {
        addDetail("Inputs", "Source audio + target reference audio");
    }
    if (suiteTasks.size) addDetail("Suite", [...suiteTasks].join(" · "));
    if (capability.inline_controls) addDetail("Inline controls", "Model-specific; not translated by the Suite");
    if (capability.native_multi_speaker?.supported) {
        const { max_speakers, suite_status } = capability.native_multi_speaker;
        const limit = max_speakers == null ? "No fixed limit documented" : `Up to ${max_speakers} speakers`;
        addDetail("Native multi-speaker", `${limit} (Suite support: ${suite_status})`);
    }
    if (capability.upstream_status) addDetail("Audio.cpp status", capability.upstream_status);
    const declaredFeatures = Object.entries(upstream).filter(([, tags]) => tags.length)
        .map(([task, tags]) => `${task}: ${[...new Set(tags)].map((tag) => tag.replaceAll("_", " ")).join(", ")}`);
    if (declaredFeatures.length) addDetail("Audio.cpp declares", declaredFeatures.join("; "));
    if (suiteTasks.has("asr")) {
        const { timing, diarization } = capability.asr_features || {};
        const timingLabel = { native_word: "word/token", native_segment: "segment", optional_forced_aligner: "requires optional aligner", none: "none" }[timing];
        const speakerLabel = { native: "native speaker turns", none: "none" }[diarization];
        addDetail("Timestamps", timingLabel || "Not verified in Suite");
        addDetail("Diarization", speakerLabel || "Not verified in Suite");
    }
    if (capability.suite_support === "untested") addDetail("Suite status", "Not tested");

    body.replaceChildren(details);
    if (packageNotes.length) {
        const section = document.createElement("div");
        section.className = "tts-acpp-description-notes";
        const heading = document.createElement("strong");
        heading.textContent = "Package notes";
        section.append(heading, ...packageNotes.map((text) => {
            const paragraph = document.createElement("p");
            paragraph.textContent = text;
            return paragraph;
        }));
        body.append(section);
    }
}
