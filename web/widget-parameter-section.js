/**
 * 🏷️ Widget Parameter Section
 * Builds the parameter control section with dynamic input types
 * Extracted for modularity - preserves 100% of original logic
 */

import { TagUtilities } from "./tag-utilities.js";
import { upsertTagParameter, validNumericTagValue } from "./numeric-tag-parameters.js";

export function buildParameterSection(state, storageKey, getPlainText, setEditorText, getCaretPos, setCaretPos, widget, historyStatus, editor, engineParameters = {}) {
    const paramSection = document.createElement("div");
    paramSection.style.marginBottom = "8px";
    paramSection.style.paddingBottom = "8px";
    paramSection.style.borderBottom = "1px solid #444";

    const paramLabel = document.createElement("div");
    paramLabel.textContent = "Add Parameter";
    paramLabel.style.fontWeight = "bold";
    paramLabel.style.marginBottom = "5px";
    paramLabel.style.fontSize = "11px";

    const paramTypeSelect = document.createElement("select");
    paramTypeSelect.style.width = "100%";
    paramTypeSelect.style.marginBottom = "5px";
    paramTypeSelect.style.padding = "3px";
    paramTypeSelect.style.fontSize = "10px";
    paramTypeSelect.style.background = "#2a2a2a";
    paramTypeSelect.style.color = "#eee";
    paramTypeSelect.style.border = "1px solid #444";
    paramTypeSelect.innerHTML = `
        <option value="">Select parameter...</option>
        <optgroup label="Universal">
            <option value="seed">Seed</option>
            <option value="temperature">Temperature</option>
        </optgroup>
        <optgroup label="ChatterBox">
            <option value="cfg">CFG Weight</option>
            <option value="exaggeration">Exaggeration</option>
        </optgroup>
        <optgroup label="F5-TTS / Higgs">
            <option value="speed">Speed</option>
        </optgroup>
        <optgroup label="Higgs / VibeVoice / IndexTTS / ZONOS3">
            <option value="top_p">Top P</option>
            <option value="top_k">Top K</option>
        </optgroup>
        <optgroup label="VibeVoice / IndexTTS">
            <option value="steps">Inference Steps</option>
        </optgroup>
        <optgroup label="IndexTTS">
            <option value="emotion_alpha">Emotion Alpha</option>
        </optgroup>
        <optgroup label="VoxCPM2">
            <option value="instruction">Voice instruction</option>
            <option value="negative_prompt">Negative prompt (Suite experiment)</option>
            <option value="negative_strength">Negative strength (Suite experiment)</option>
        </optgroup>
        <optgroup label="DramaBox">
            <option value="stg_scale">STG Scale</option>
            <option value="duration_multiplier">Duration Multiplier</option>
            <option value="gen_duration">Generation Duration</option>
            <option value="ref_duration">Reference Duration</option>
            <option value="rescale_scale">Rescale Scale</option>
            <option value="negative">Negative Prompt</option>
            <option value="template">Prompt Template</option>
        </optgroup>
    `;

    const paramInputWrapper = document.createElement("div");
    paramInputWrapper.style.marginBottom = "5px";

    const paramConfig = {
        seed: { type: "number", min: 0, max: 4294967295, step: 1, default: 0 },
        temperature: { type: "slider", min: 0.1, max: 2.0, step: 0.1, default: 0.7, label: "Temp" },
        cfg: { type: "slider", min: 0.0, max: 20.0, step: 0.1, default: 7.0, label: "CFG" },
        speed: { type: "slider", min: 0.5, max: 2.0, step: 0.1, default: 1.0, label: "Speed" },
        exaggeration: { type: "slider", min: 0.0, max: 2.0, step: 0.1, default: 1.0, label: "Exag" },
        top_p: { type: "slider", min: 0.0, max: 1.0, step: 0.01, default: 0.95, label: "Top P" },
        top_k: { type: "number", min: 1, max: 100, step: 1, default: 50 },
        steps: { type: "number", min: 1, max: 100, step: 1, default: 30 },
        emotion_alpha: { type: "slider", min: 0.0, max: 1.0, step: 0.05, default: 0.5, label: "Emotion" },
        stg_scale: { type: "slider", min: 0.0, max: 5.0, step: 0.1, default: 1.5, label: "STG" },
        duration_multiplier: { type: "slider", min: 0.5, max: 3.0, step: 0.05, default: 1.1, label: "Duration" },
        gen_duration: { type: "number", min: 0.0, max: 60.0, step: 0.5, default: 10.0 },
        ref_duration: { type: "number", min: 3.0, max: 30.0, step: 0.5, default: 10.0 },
        rescale_scale: { type: "text", default: "auto", placeholder: "auto or 0 to 1" },
        instruction: { type: "text", default: "quietly amused", placeholder: "Describe delivery for this segment" },
        negative_prompt: { type: "text", default: "robotic, metallic voice", placeholder: "Set negative_strength above zero" },
        negative_strength: { type: "slider", min: 0, max: 1, step: 0.05, default: 0.25, label: "Negative strength" },
        negative: { type: "text", default: "noise, static, robotic", placeholder: "Sounds or qualities to discourage" },
        template: { type: "text", default: 'A man speaks warmly, "{seg}"', placeholder: 'Example: A man speaks warmly, "{seg}"' }
    };

    const numericParameters = new Map();
    const existing = new Set([...paramTypeSelect.options].map(option => option.value));
    for (const [engine, definitions] of Object.entries(engineParameters)) {
        const group = document.createElement("optgroup");
        group.label = engine;
        for (const parameter of definitions) {
            numericParameters.set(parameter.tag, parameter);
            if (existing.has(parameter.tag)) {
                paramConfig[parameter.tag].max = Math.max(paramConfig[parameter.tag].max, parameter.max);
                continue;
            }
            group.appendChild(new Option(parameter.label, parameter.tag));
            existing.add(parameter.tag);
            paramConfig[parameter.tag] = { ...parameter, type: parameter.slider ? "slider" : "number" };
        }
        if (group.children.length) paramTypeSelect.appendChild(group);
    }

    const createParamInput = (type) => {
        const wrapper = document.createElement("div");
        const config = paramConfig[type] || { type: "text" };

        if (config.type === "number") {
            const input = document.createElement("input");
            input.type = "number";
            input.min = config.min;
            input.max = config.max;
            input.step = config.step;
            if (config.description) input.title = config.description;
            input.placeholder = config.default.toString();

            // Restore saved value or use default
            const savedValue = state[`last${type.charAt(0).toUpperCase() + type.slice(1)}`];
            input.value = savedValue !== undefined ? savedValue : config.default;

            input.style.width = "100%";
            input.style.padding = "3px";
            input.style.fontSize = "10px";
            input.style.background = "#2a2a2a";
            input.style.color = "#eee";
            input.style.border = "1px solid #444";
            input.addEventListener("change", () => {
                state[`last${type.charAt(0).toUpperCase() + type.slice(1)}`] = input.value;
                state.saveToLocalStorage(storageKey);
            });
            wrapper.appendChild(input);
            wrapper.getValue = () => input.value;
            return wrapper;
        } else if (config.type === "slider") {
            // Restore saved value or use default
            const savedValue = state[`last${type.charAt(0).toUpperCase() + type.slice(1)}`];
            const initialValue = savedValue !== undefined ? savedValue : config.default;

            const label = document.createElement("div");
            label.style.fontSize = "9px";
            label.style.marginBottom = "2px";
            label.style.color = "#999";
            label.textContent = `${config.label}: ${initialValue}`;

            const slider = document.createElement("input");
            slider.type = "range";
            slider.min = config.min;
            slider.max = config.max;
            slider.step = config.step;
            slider.value = initialValue;
            if (config.description) slider.title = config.description;
            slider.style.width = "100%";
            slider.addEventListener("input", () => {
                label.textContent = `${config.label}: ${slider.value}`;
                state[`last${type.charAt(0).toUpperCase() + type.slice(1)}`] = slider.value;
                state.saveToLocalStorage(storageKey);
            });

            wrapper.appendChild(label);
            wrapper.appendChild(slider);
            wrapper.getValue = () => slider.value;
            return wrapper;
        } else {
            const input = document.createElement("input");
            input.type = "text";
            input.placeholder = config.placeholder || `${type} value`;
            const stateKey = `last${type.charAt(0).toUpperCase() + type.slice(1)}`;
            const savedValue = state[stateKey];
            input.value = savedValue !== undefined ? savedValue : (config.default || "");
            input.style.width = "100%";
            input.style.padding = "3px";
            input.style.fontSize = "10px";
            input.style.background = "#2a2a2a";
            input.style.color = "#eee";
            input.style.border = "1px solid #444";
            input.addEventListener("change", () => {
                state[stateKey] = input.value;
                state.saveToLocalStorage(storageKey);
            });
            wrapper.appendChild(input);
            wrapper.getValue = () => input.value;
            return wrapper;
        }
    };

    let currentParamInput = null;

    // Helper to get selected text and its position
    const getSelection = () => {
        const sel = window.getSelection();
        if (sel.toString().length === 0) return null;

        const range = sel.getRangeAt(0);
        const preRange = range.cloneRange();
        preRange.selectNodeContents(editor);
        preRange.setEnd(range.startContainer, range.startOffset);
        const start = preRange.toString().length;
        const end = start + range.toString().length;

        return { start, end, text: range.toString() };
    };

    paramTypeSelect.addEventListener("change", () => {
        paramInputWrapper.innerHTML = "";
        if (paramTypeSelect.value) {
            currentParamInput = createParamInput(paramTypeSelect.value);
            paramInputWrapper.appendChild(currentParamInput);
            state.lastParameterType = paramTypeSelect.value;
            state.saveToLocalStorage(storageKey);
        } else {
            currentParamInput = null;
        }
    });

    if (state.lastParameterType) {
        paramTypeSelect.value = state.lastParameterType;
        const changeEvent = new Event("change");
        paramTypeSelect.dispatchEvent(changeEvent);
    }

    const addParamBtn = document.createElement("button");
    addParamBtn.textContent = "Add to Tag";
    addParamBtn.title = "Add selected parameter to tag at cursor or create new parameter tag";
    addParamBtn.style.width = "100%";
    addParamBtn.style.padding = "4px";
    addParamBtn.style.cursor = "pointer";
    addParamBtn.style.fontSize = "10px";
    addParamBtn.style.background = "#3a3a3a";
    addParamBtn.style.color = "#eee";
    addParamBtn.style.border = "1px solid #555";
    addParamBtn.style.borderRadius = "2px";

    // Add parameter button click handler
    addParamBtn.addEventListener("click", () => {
        if (!paramTypeSelect.value || !currentParamInput) {
            return;
        }

        const paramValue = currentParamInput.getValue();
        if (!paramValue) {
            return;
        }

        const numericParameter = numericParameters.get(paramTypeSelect.value);
        if (numericParameter && !validNumericTagValue(numericParameter, paramValue)) return;
        const paramStr = `${paramTypeSelect.value}:${paramValue}`;
        const text = getPlainText();

        // Check if text is selected
        const selection = getSelection();
        let caretPos;
        if (selection && selection.text.match(/^\s*\[/)) {
            // Selected text starts with a tag - find position right after the opening bracket
            const leadingWhitespace = selection.text.match(/^\s*/)[0].length;
            caretPos = selection.start + leadingWhitespace + 1; // position after [
        } else {
            caretPos = selection ? selection.start : getCaretPos();
        }

        // Try to modify existing tag
        let standalonePause = false;
        const result = TagUtilities.modifyTagContent(text, caretPos, (tagContent) => {
            if (numericParameter) {
                standalonePause = /^\s*(?:pause|wait|stop)\s*:/i.test(tagContent);
                return standalonePause ? tagContent : upsertTagParameter(tagContent, numericParameter, paramValue);
            }
            const paramType = paramTypeSelect.value;
            const paramRegex = new RegExp(`${paramType}:[^|\\]]+`);

            if (paramRegex.test(tagContent)) {
                // Replace existing parameter
                return tagContent.replace(paramRegex, paramStr);
            } else {
                // Add new parameter
                return `${tagContent}|${paramStr}`;
            }
        });

        if (result && !standalonePause) {
            // Modified existing tag
            setEditorText(result.newText);
            setTimeout(() => {
                setCaretPos(result.newCaretPos);
                state.addToHistory(result.newText, result.newCaretPos);
                state.saveToLocalStorage(storageKey);
            }, 0);
        } else {
            // Create new parameter tag
            const paramTag = `[${paramStr}]`;
            let newText, newCaretPos;

            if (standalonePause) {
                newText = TagUtilities.insertTagAtPosition(text, paramTag, result.newCaretPos);
                newCaretPos = result.newCaretPos + paramTag.length;
            } else if (selection) {
                // Selected text: insert tag at beginning of selection
                newText = text.substring(0, selection.start) + paramTag + " " + text.substring(selection.start);
                newCaretPos = selection.start + paramTag.length;
            } else {
                // No selection: insert at caret position
                newText = text.substring(0, caretPos) + paramTag + " " + text.substring(caretPos);
                newCaretPos = caretPos + paramTag.length;
            }

            setEditorText(newText);
            setTimeout(() => {
                setCaretPos(newCaretPos);
                state.addToHistory(newText, newCaretPos);
                state.saveToLocalStorage(storageKey);
            }, 0);
        }
        widget.callback?.(widget.value);
        if (historyStatus) {
            historyStatus.textContent = state.getHistoryStatus();
        }
    });

    paramSection.appendChild(paramLabel);
    paramSection.appendChild(paramTypeSelect);
    paramSection.appendChild(paramInputWrapper);
    paramSection.appendChild(addParamBtn);

    return {
        paramSection,
        paramTypeSelect,
        paramInputWrapper,
        addParamBtn,
        createParamInput,
        getCurrentParamInput: () => currentParamInput,
        setCurrentParamInput: (input) => { currentParamInput = input; }
    };
}
