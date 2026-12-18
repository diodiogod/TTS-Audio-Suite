import { formatBytes, formatOriginalRelease } from "./audio_cpp_model_details.js";

function voiceFeature(key) {
    return (_family, model) => model.voice_features?.[key];
}

const FACETS = [
    { id: "built_in", label: "Built-in voices", task: "tts", read: voiceFeature("built_in_voices"),
        help: "Use voices supplied by the model without providing a reference recording." },
    { id: "clone", label: "Voice cloning", task: "tts", read: voiceFeature("voice_cloning"),
        help: "Generate speech in the voice from a reference recording. Some models also need its exact transcript." },
    { id: "design", label: "Voice design", task: "tts", read: voiceFeature("voice_design"),
        help: "Create a voice from a written description instead of cloning a recording." },
    { id: "dialogue", label: "Native dialogue", task: "tts", read: (family) => family.native_multi_speaker?.supported,
        help: "Generate multiple speakers together with the model’s native dialogue mode, rather than generating each character separately in the Suite." },
    { id: "inline", label: "Inline controls", task: "tts", read: modelInlineControls,
        help: "Use the model’s own cues inside spoken text, such as delivery, sound, or pronunciation tags. Syntax varies by model; request options don’t count." },
    { id: "emotion", label: "Emotion settings", task: "tts", read: (family) => {
        if (["tts", "clon"].some((task) => family.upstream_capabilities?.[task]?.includes("emotion_control"))) return true;
    }, help: "Set emotion through separate model settings, such as an emotion prompt, vector, or reference. This does not require tags in spoken text." },
    { id: "diarization", label: "Diarization", task: "asr", help: "Identify which speaker said each part of the transcript. Speaker labels need not be real names.", read: (family) => {
        const value = family.asr_features?.diarization;
        if (value === "native") return true;
        if (value === "none") return false;
        if (family.upstream_capabilities?.asr?.includes("speaker_turns")) return true;
    } },
    { id: "timestamps", label: "Native timestamps", task: "asr", help: "Get word or segment times directly from the model without a separate forced aligner.", read: (family) => {
        const value = family.asr_features?.timing;
        if (value === "native_word" || value === "native_segment") return true;
        if (value === "none") return false;
    } },
];

const CHIP_STATES = {
    any: { icon: "○", action: "Any", next: "require" },
    require: { icon: "✓", action: "Require", next: "exclude" },
    exclude: { icon: "−", action: "Exclude", next: "any" },
};

const normalize = (value) => String(value || "").normalize("NFKD").toLowerCase()
    .replace(/\p{M}/gu, "").replace(/[^\p{L}\p{N}]+/gu, " ").trim();

const LANGUAGE_NAMES = new Intl.DisplayNames(["en"], { type: "language", fallback: "none" });
const SUITE_STATUS = { supported: "Wired in Suite", untested: "Untested in Suite" };
const SIZE_LIMITS = [1, 3, 5, 10];
const GIB = 1024 ** 3;

export function modelInlineControls(family, model) {
    return model?.metadata?.inline_controls ?? (family.inline_controls ? true : undefined);
}

function languageLabel(value) {
    const text = String(value).trim();
    if (!text || /^(auto|multilingual|language[_ ]agnostic)$/i.test(text) || /\d/.test(text)) return "";
    const code = /^([a-z]{2,3})(?:[-_][a-z]{2,4})?$/i.exec(text)?.[1];
    return code ? LANGUAGE_NAMES.of(code.toLowerCase()) || text : text;
}

function catalogMetadata(family, model) {
    const release = model.metadata?.original_release || family.original_release;
    return {
        release,
        year: /^\d{4}/.exec(release?.date || "")?.[0] || "",
        bytes: model.estimated_download_bytes > 0 ? model.estimated_download_bytes : null,
        languages: [...new Map((model.metadata?.languages ?? family.languages ?? [])
            .map(languageLabel).filter(Boolean).map((label) => [normalize(label), label])).values()],
        status: family.suite_support || "",
    };
}

const METADATA_FILTERS = [
    { id: "size", label: "Est. download", help: "Limit the estimated package download, including known dependencies. This is not RAM or VRAM usage.",
        options: () => [...SIZE_LIMITS.map((size) => [String(size), `Up to ${size} GB`]), ["unknown", "Size unknown"]],
        matches: ({ bytes }, value) => value === "unknown" ? bytes === null : bytes !== null && bytes <= Number(value) * GIB },
    { id: "year", label: "Release year", help: "Uses the original package release when available, otherwise the original family release. Some dates are estimates.",
        options: (items) => [...new Set(items.map(({ year }) => year).filter(Boolean))].sort().reverse().map((year) => [year, year])
            .concat([["unknown", "Date unknown"]]),
        matches: ({ year }, value) => value === "unknown" ? !year : year === value },
    { id: "language", label: "Language", help: "Uses named package languages when documented, otherwise the family list. Broad claims like ‘80+ languages’ don’t identify specific matches.",
        options: (items) => [...new Set(items.flatMap(({ languages }) => languages))].sort((a, b) => a.localeCompare(b))
            .map((label) => [normalize(label), label]),
        matches: ({ languages }, value) => languages.some((label) => normalize(label) === value) },
    { id: "status", label: "Suite status", help: "Distinguishes families wired by the Suite from catalog entries whose Suite behavior hasn’t been tested. This is not Audio.cpp’s upstream status.",
        options: () => Object.entries(SUITE_STATUS), matches: ({ status }, value) => status === value },
];

function activeMetadataCount(metadata) {
    return METADATA_FILTERS.filter(({ id }) => Boolean(metadata?.[id])).length;
}

export function activeModelFilterCount({ query, facets, metadata }) {
    return Number(Boolean(query.trim())) + FACETS.filter(({ id }) => facets[id] && facets[id] !== "any").length
        + activeMetadataCount(metadata);
}

export function filterAudioCppPackages(data, suiteTask, { query, facets, metadata = {} }) {
    const terms = normalize(query).split(" ").filter(Boolean);
    const active = FACETS.filter(({ id }) => facets[id] === "require" || facets[id] === "exclude");
    const selectedMetadata = METADATA_FILTERS.filter(({ id }) => metadata[id]);
    const matches = [];
    for (const model of Object.values(data.packages || {})) {
        const family = data.families?.[model.family];
        const tasks = family?.suite_tasks || [];
        if (!family || !tasks.length || (suiteTask && !tasks.includes(suiteTask))) continue;
        if (!active.every((facet) => {
            const matches = tasks.includes(facet.task) && facet.read(family, model) === true;
            return matches === (facets[facet.id] === "require");
        })) continue;
        const details = catalogMetadata(family, model);
        if (!selectedMetadata.every(({ id, matches }) => matches(details, metadata[id]))) continue;
        const searchText = normalize([family.id, family.display_name, model.id, model.display_name].join(" "));
        if (terms.every((term) => searchText.includes(term))) matches.push({ family, model, details });
    }
    return matches.sort((left, right) => left.family.display_name.localeCompare(right.family.display_name)
        || left.model.display_name.localeCompare(right.model.display_name, undefined, { numeric: true })
        || left.model.id.localeCompare(right.model.id));
}

function element(tag, text, className) {
    const item = document.createElement(tag);
    if (text) item.textContent = text;
    if (className) item.className = className;
    return item;
}

export function openAudioCppModelFilters({ data, job, filters, currentPackageId, onChange, onPick, onClose, readOnlyReason }) {
    const dialog = element("dialog", "", "tts-acpp-model-browser");
    dialog.setAttribute("aria-label", "Find an audio.cpp model");
    dialog.innerHTML = `<style>
        .tts-acpp-model-browser{box-sizing:border-box;width:min(560px,calc(100dvw - 32px));height:min(640px,calc(100dvh - 32px));max-width:none;max-height:none;overflow:hidden;padding:16px;border:1px solid var(--border-color,#555);border-radius:8px;background:var(--comfy-menu-bg,#222);color:var(--input-text,#ddd);font:13px/1.35 sans-serif;color-scheme:dark}
        .tts-acpp-model-browser[open]{display:grid;grid-template-rows:auto auto auto minmax(0,1fr)}
        .tts-acpp-model-browser::backdrop{background:#0007}
        .tts-acpp-model-browser header,.tts-acpp-model-browser .acpp-result-bar{display:flex;justify-content:space-between;align-items:center;gap:10px}
        .tts-acpp-model-browser h2{margin:0;font-size:17px;color:inherit}
        .tts-acpp-model-browser p{margin:7px 0}
        .tts-acpp-model-browser .acpp-controls{max-height:min(330px,55dvh);padding:0 3px;overflow:auto;overscroll-behavior:contain;scrollbar-gutter:stable}
        .tts-acpp-model-browser :is(input,select){box-sizing:border-box;width:100%;min-height:30px;padding:4px 7px;border:1px solid var(--border-color,#555);border-radius:5px;background:var(--comfy-input-bg,#151515);color:inherit;font:inherit}
        .tts-acpp-model-browser input{margin:4px 0 8px}
        .tts-acpp-model-browser button{border:1px solid var(--border-color,#555);border-radius:5px;padding:4px 7px;background:var(--comfy-input-bg,#252525);color:inherit;font:inherit;cursor:pointer}
        .tts-acpp-model-browser :is(button,input,select,summary):focus-visible{outline:2px solid #70b6ed;outline-offset:2px}
        .tts-acpp-model-browser button:not(:disabled):hover{border-color:#70a6ce}
        .tts-acpp-model-browser button:disabled{cursor:default;opacity:.6}
        .tts-acpp-model-browser .acpp-facets{display:flex;flex-wrap:wrap;gap:5px}
        .tts-acpp-model-browser .acpp-facets:empty{display:none}
        .tts-acpp-model-browser .acpp-chip{display:inline-flex;align-items:center;gap:5px;white-space:nowrap}
        .tts-acpp-model-browser .acpp-chip[data-state="require"]{background:#284a3a;color:#c7f1d7;border-color:#43795b}
        .tts-acpp-model-browser .acpp-chip[data-state="exclude"]{background:#543535;color:#ffd9d9;border-color:#9c6464}
        .tts-acpp-model-browser .acpp-more summary{width:fit-content;color:var(--link-color,#8ecbff);cursor:pointer}
        .tts-acpp-model-browser .acpp-metadata{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px 10px;margin:6px 0 3px}
        .tts-acpp-model-browser .acpp-metadata label{display:grid;min-width:0;gap:2px}
        .tts-acpp-model-browser .acpp-hint,.tts-acpp-model-browser small{color:color-mix(in srgb,var(--input-text,#ddd) 70%,var(--descrip-text,#aaa));font-size:11px}
        .tts-acpp-model-browser .acpp-result-bar{margin:10px 0 5px}
        .tts-acpp-model-browser ul{list-style:none;padding:3px;margin:0;min-height:0;overflow:auto;overscroll-behavior:contain;scrollbar-gutter:stable}
        .tts-acpp-model-browser li+li{margin-top:4px}
        .tts-acpp-model-browser .acpp-result{display:grid;grid-template-columns:1fr auto;align-items:center;gap:6px;width:100%;text-align:left;overflow-wrap:anywhere}
        .tts-acpp-model-browser .acpp-result small{display:block}
    </style>
    <header><h2>Find an audio.cpp model</h2><button type="button" class="acpp-close">Close</button></header>
    <div class="acpp-controls">
        <p class="acpp-scope"></p>
        <input type="search" placeholder="Search family, package, or ID…" aria-label="Search models" autocomplete="off" />
        <div class="acpp-facets" role="group" aria-label="Model capabilities"></div>
        <p class="acpp-hint acpp-chip-hint">Click to cycle: Any → Require → Exclude. Exclude hides documented matches only.</p>
        <details class="acpp-more"><summary>More filters</summary><div class="acpp-metadata"></div></details>
    </div>
    <div class="acpp-result-bar"><span role="status"></span><button type="button" class="acpp-clear">Clear all</button></div>
    <ul aria-label="Matching packages"></ul>`;

    const search = dialog.querySelector("input");
    const chips = dialog.querySelector(".acpp-facets");
    const clear = dialog.querySelector(".acpp-clear");
    const results = dialog.querySelector("ul");
    const count = dialog.querySelector("[role=status]");
    const more = dialog.querySelector(".acpp-more");
    const fields = dialog.querySelector(".acpp-metadata");
    const scope = job.suiteTask ? `${job.label} packages` : "All Audio.cpp packages";
    dialog.querySelector(".acpp-scope").textContent = `${scope} · ${readOnlyReason || "Pick a package to use it on this node."}`;
    search.value = filters.query;
    filters.metadata ??= {};
    const metadataPool = filterAudioCppPackages(data, job.suiteTask, { query: "", facets: {} }).map(({ details }) => details);
    const selects = METADATA_FILTERS.map(({ id, label, help, options }) => {
        const field = element("label", label);
        const select = element("select");
        select.title = help;
        for (const [value, text] of [["", "Any"], ...options(metadataPool)]) {
            const option = element("option", text);
            option.value = value;
            select.append(option);
        }
        select.value = filters.metadata[id] || "";
        select.onchange = () => { filters.metadata[id] = select.value; refresh(); };
        field.append(select);
        fields.append(field);
        return select;
    });
    more.open = Boolean(activeMetadataCount(filters.metadata));

    function refresh() {
        for (const chip of chips.children) {
            const id = chip.dataset.facet;
            const state = filters.facets[id] || "any";
            const { icon, action, next } = CHIP_STATES[state];
            chip.dataset.state = state;
            chip.firstElementChild.textContent = icon;
            chip.setAttribute("aria-label", `${chip.lastElementChild.textContent}: ${action}. Click for ${CHIP_STATES[next].action}.`);
        }
        const metadataCount = activeMetadataCount(filters.metadata);
        more.querySelector("summary").textContent = metadataCount ? `More filters · ${metadataCount}` : "More filters";
        const matches = filterAudioCppPackages(data, job.suiteTask, filters);
        const familyCount = new Set(matches.map(({ family }) => family.id)).size;
        count.textContent = matches.length ? `${matches.length} ${matches.length === 1 ? "package" : "packages"} in ${familyCount} ${familyCount === 1 ? "family" : "families"}` : "No matches. Try fewer filters.";
        clear.disabled = !activeModelFilterCount(filters);
        const rows = matches.map(({ family, model, details }) => {
            const row = element("li");
            const button = element("button", "", "acpp-result");
            const label = element("span");
            label.append(element("strong", model.display_name), element("small", `${family.display_name} · ${model.id}`));
            const date = formatOriginalRelease(details.release, true);
            const dateLabel = date ? `${model.metadata?.original_release ? "" : "Family "}${details.release.source_type === "hf_commit_proxy" ? "~" : ""}${date}` : "";
            const languageFact = details.languages.length > 2 ? `${details.languages.length} named languages` : details.languages.join(", ");
            const facts = [details.bytes === null ? "Size unknown" : formatBytes(details.bytes), dateLabel, languageFact,
                details.status === "untested" ? SUITE_STATUS.untested : ""];
            label.append(element("small", facts.filter(Boolean).join(" · ")));
            button.type = "button";
            button.disabled = Boolean(readOnlyReason);
            button.append(label);
            if (model.id === currentPackageId) button.append(element("small", "Selected"));
            button.onclick = () => { if (!button.disabled && onPick(family, model) !== false) dialog.close(); };
            row.append(button);
            return row;
        });
        results.replaceChildren(...rows);
        results.scrollTop = 0;
        onChange();
    }

    for (const facet of FACETS.filter(({ task }) => !job.suiteTask || job.suiteTask === task)) {
        const chip = element("button", "", "acpp-chip");
        const icon = element("span");
        icon.setAttribute("aria-hidden", "true");
        chip.type = "button";
        chip.dataset.facet = facet.id;
        chip.title = facet.help;
        chip.setAttribute("aria-description", facet.help);
        chip.append(icon, element("span", facet.label));
        chip.onclick = () => {
            const next = CHIP_STATES[filters.facets[facet.id] || "any"].next;
            if (next === "any") delete filters.facets[facet.id];
            else filters.facets[facet.id] = next;
            refresh();
        };
        chips.append(chip);
    }
    dialog.querySelector(".acpp-chip-hint").hidden = !chips.childElementCount;
    search.oninput = () => { filters.query = search.value; refresh(); };
    clear.onclick = () => {
        filters.query = search.value = "";
        filters.facets = {};
        filters.metadata = {};
        for (const select of selects) select.value = "";
        refresh();
        search.focus();
    };
    dialog.querySelector(".acpp-close").onclick = () => dialog.close();
    dialog.addEventListener("keydown", (event) => event.stopPropagation());
    dialog.addEventListener("close", () => { dialog.remove(); onClose(); }, { once: true });
    refresh();
    document.body.append(dialog);
    dialog.showModal();
    search.focus();
    return () => { if (dialog.open) dialog.close(); };
}
