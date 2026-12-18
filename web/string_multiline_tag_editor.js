/**
 * 🏷️ Multiline TTS Tag Editor
 * Advanced multiline text editor with TTS tag support, undo/redo, and full persistence
 */

import { app } from "/scripts/app.js";
import { ChangeTracker } from "/scripts/changeTracker.js";
import { EditorState } from "./editor-state.js";
import { TagUtilities } from "./tag-utilities.js";
import { SyntaxHighlighter } from "./syntax-highlighter.js";
import { FontControls } from "./font-controls.js";
import { buildHistorySection, buildCharacterSection, buildLanguageSection, buildValidationSection } from "./widget-ui-builder.js";
import { buildParameterSection } from "./widget-parameter-section.js";
import { buildPresetSection } from "./widget-preset-system.js";
import { attachAllEventHandlers } from "./widget-event-handlers.js";
import { buildTabSystem } from "./widget-tabs.js";
import { buildTagEngineSections } from "./widget-inline-edit-section.js";
import { SRTTimingDragController, buildSRTTimingMarkup } from "./string_multiline_tag_editor_timing_drag.js";
import { SRTCueEditController, buildSRTCueNumberMarkup } from "./string_multiline_tag_editor_srt_cue_ops.js";
import { findTextMatches, replaceMatches } from "./string_multiline_tag_editor_find_replace.js";
import { openEmotionVectorEditor, openIndexTTSEmotionEditor, openIndexTTSEmotionPresetPicker, parseVectorTag, isEmotionTextTag } from "./index_tts_emotion_tag_popup.js";
import { createZonos3VectorProfile, ZONOS3_TAG_SECTIONS } from "./zonos3_tag_parameters.js";
import { findNumericTagParameter } from "./numeric-tag-parameters.js";
import { openCharacterAliasManager } from "./character_alias_manager_ui.js";


// Counter to ensure unique storage keys even when node.id is -1
let widgetCounter = 0;

const CHANGE_TRACKER_PATCH_FLAG = "__ttsTagEditorUndoRedoPatched";
const TAG_EDITOR_STYLESHEET_ID = "tts-tag-editor-styles";
const DEFAULT_SIDEBAR_WIDTH = 220;
const MIN_SIDEBAR_WIDTH = 150;
const MAX_SIDEBAR_WIDTH = 400;
const COLLAPSED_SIDEBAR_WIDTH = 20;

const ensureTagEditorStylesheet = () => {
    if (document.getElementById(TAG_EDITOR_STYLESHEET_ID)) {
        return;
    }

    const link = document.createElement("link");
    link.id = TAG_EDITOR_STYLESHEET_ID;
    link.rel = "stylesheet";
    link.href = new URL("./string_multiline_tag_editor.css", import.meta.url).href;
    document.head.appendChild(link);
};

const isTagEditorFocused = () => {
    const activeElement = document.activeElement;
    return activeElement instanceof HTMLElement &&
        activeElement.classList.contains("comfy-multiline-input") &&
        !!activeElement.closest(".string-multiline-tag-editor-main");
};

const patchChangeTrackerUndoRedo = () => {
    const prototype = ChangeTracker?.prototype;
    if (!prototype || prototype[CHANGE_TRACKER_PATCH_FLAG] || typeof prototype.undoRedo !== "function") {
        return;
    }

    const originalUndoRedo = prototype.undoRedo;
    prototype.undoRedo = async function (event) {
        if (isTagEditorFocused()) {
            return false;
        }

        return await originalUndoRedo.call(this, event);
    };

    Object.defineProperty(prototype, CHANGE_TRACKER_PATCH_FLAG, {
        value: true,
        configurable: false,
        enumerable: false,
        writable: false
    });
};

patchChangeTrackerUndoRedo();
ensureTagEditorStylesheet();

// Create the widget
function addStringMultilineTagEditorWidget(node, schema) {
    const zonos3Parameters = schema.zonos3_parameters ?? [];
    const zonos3Vector = createZonos3VectorProfile(schema.zonos3_vector, zonos3Parameters);
    const numericEngines = {
        audio8_tts: { label: "Audio8 TTS", parameters: schema.audio8_parameters ?? [] },
        zonos3_mini: { label: "ZONOS3-Mini", parameters: zonos3Parameters, vector: zonos3Vector, sections: ZONOS3_TAG_SECTIONS },
    };
    const vectors = new Map(Object.values(numericEngines).filter(engine => engine.vector).map(({ vector }) => [vector.tag, vector]));
    // Use widget counter as fallback when node.id is -1 (not yet assigned)
    const uniqueId = node.id !== -1 ? node.id : `widget_${widgetCounter++}`;
    const storageKey = `string_multiline_tag_editor_${uniqueId}`;

    // Don't load from localStorage yet - wait for workflow value first
    // We'll load localStorage in setValue if needed
    let state = new EditorState(); // Start with fresh state
    let isConfigured = false; // Flag to know if onConfigure already loaded the state
    let hasSetInitialValue = false; // Track if we've set the initial workflow value
    let onConfigureCallCount = 0; // Track how many times onConfigure has been called
    let syncTagSelections = () => {};

    // Create a temporary state to check default text
    const defaultState = new EditorState();
    const defaultText = defaultState.text;
    node.properties = node.properties || {};
    if (node.properties.ttsTagEditorInlineEngine && !state.activeInlineTagEngine) {
        state.activeInlineTagEngine = node.properties.ttsTagEditorInlineEngine;
    }

    // Create main editor container (this will be THE widget)
    const editorContainer = document.createElement("div");
    editorContainer.className = "string-multiline-tag-editor-main";
    editorContainer.style.display = "flex";
    editorContainer.style.gap = "0";
    editorContainer.style.width = "100%";
    editorContainer.style.height = "100%";
    editorContainer.style.overflow = "hidden";
    editorContainer.style.flexDirection = "column";
    editorContainer.style.position = "relative";

    // Create notification toast at bottom
    const notificationToast = document.createElement("div");
    notificationToast.style.position = "absolute";
    notificationToast.style.bottom = "10px";
    notificationToast.style.left = "50%";
    notificationToast.style.transform = "translateX(-50%)";
    notificationToast.style.background = "rgba(0, 0, 0, 0.8)";
    notificationToast.style.color = "#0f0";
    notificationToast.style.padding = "8px 12px";
    notificationToast.style.borderRadius = "3px";
    notificationToast.style.fontSize = "11px";
    notificationToast.style.opacity = "0";
    notificationToast.style.pointerEvents = "none";
    notificationToast.style.transition = "opacity 0.3s ease";
    notificationToast.style.zIndex = "100";
    notificationToast.style.maxWidth = "300px";
    notificationToast.style.textAlign = "center";
    notificationToast.style.whiteSpace = "nowrap";
    notificationToast.style.overflow = "hidden";
    notificationToast.style.textOverflow = "ellipsis";

    editorContainer.appendChild(notificationToast);

    // Helper function to show notification
    const showNotification = (message, duration = 2000) => {
        notificationToast.textContent = message;
        notificationToast.style.opacity = "1";

        setTimeout(() => {
            notificationToast.style.opacity = "0";
        }, duration);
    };

    const updateRangeFill = (input) => {
        if (!(input instanceof HTMLInputElement) || input.type !== "range") {
            return;
        }

        const min = Number(input.min || 0);
        const max = Number(input.max || 100);
        const value = Number(input.value || min);
        const ratio = max > min ? ((value - min) / (max - min)) * 100 : 0;
        const fillColor = input.dataset.fillColor || "rgba(0, 225, 174, 0.88)";
        input.style.background = `linear-gradient(90deg, ${fillColor} 0%, ${fillColor} ${ratio}%, rgba(53, 53, 52, 0.9) ${ratio}%, rgba(53, 53, 52, 0.9) 100%)`;
    };

    const topBar = document.createElement("div");
    topBar.className = "string-multiline-tag-editor-topbar";

    const topBarNav = document.createElement("div");
    topBarNav.className = "string-multiline-tag-editor-nav";

    const topNavItems = new Map();
    [
        ["editor", "Editor"],
        ["history", "History"],
        ["presets", "Presets"],
        ["library", "Library"]
    ].forEach(([viewKey, label]) => {
        const item = document.createElement("span");
        item.textContent = label;
        item.dataset.view = viewKey;
        if (viewKey === "editor") {
            item.classList.add("is-active");
        }
        topBarNav.appendChild(item);
        topNavItems.set(viewKey, item);
    });

    topBar.appendChild(topBarNav);

    const contentStage = document.createElement("div");
    contentStage.className = "string-multiline-tag-editor-stage";

    const shellBody = document.createElement("div");
    shellBody.className = "string-multiline-tag-editor-shell";

    const auxiliaryView = document.createElement("div");
    auxiliaryView.className = "string-multiline-tag-editor-aux-view";

    const auxiliaryHeader = document.createElement("div");
    auxiliaryHeader.className = "string-multiline-tag-editor-aux-header";

    const auxiliaryTitle = document.createElement("h3");
    auxiliaryTitle.className = "string-multiline-tag-editor-aux-title";

    const auxiliaryDescription = document.createElement("p");
    auxiliaryDescription.className = "string-multiline-tag-editor-aux-description";

    auxiliaryHeader.appendChild(auxiliaryTitle);
    auxiliaryHeader.appendChild(auxiliaryDescription);

    const auxiliaryContent = document.createElement("div");
    auxiliaryContent.className = "string-multiline-tag-editor-aux-content";

    auxiliaryView.appendChild(auxiliaryHeader);
    auxiliaryView.appendChild(auxiliaryContent);

    const getClampedSidebarWidth = (width) => {
        const numericWidth = Number(width);
        const safeWidth = Number.isFinite(numericWidth) ? numericWidth : DEFAULT_SIDEBAR_WIDTH;
        return Math.max(MIN_SIDEBAR_WIDTH, Math.min(MAX_SIDEBAR_WIDTH, safeWidth));
    };

    state.sidebarWidth = getClampedSidebarWidth(state.sidebarWidth);
    state.sidebarExpanded = state.sidebarExpanded !== false;

    let resizeDivider = null;
    let sidebarToggle = null;

    const getEffectiveSidebarWidth = () => (
        state.sidebarExpanded ? state.sidebarWidth : COLLAPSED_SIDEBAR_WIDTH
    );

    // Create sidebar with resizable width and UI scaling
    const sidebar = document.createElement("div");
    sidebar.className = "string-multiline-tag-editor-sidebar";
    sidebar.style.width = getEffectiveSidebarWidth() + "px";
    sidebar.style.minWidth = state.sidebarExpanded ? `${MIN_SIDEBAR_WIDTH}px` : `${COLLAPSED_SIDEBAR_WIDTH}px`;
    sidebar.style.maxWidth = state.sidebarExpanded ? `${MAX_SIDEBAR_WIDTH}px` : `${COLLAPSED_SIDEBAR_WIDTH}px`;
    sidebar.style.height = "100%";
    sidebar.style.background = "#222";
    sidebar.style.borderRight = "1px solid #444";
    sidebar.style.padding = "0";
    sidebar.style.overflow = "hidden";
    sidebar.style.fontSize = (11 * state.uiScale) + "px";
    sidebar.style.flexShrink = "0";
    sidebar.style.display = "flex";
    sidebar.style.flexDirection = "column";
    sidebar.style.position = "relative";

    const sidebarScrollContent = document.createElement("div");
    sidebarScrollContent.className = "string-multiline-tag-editor-sidebar-scroll-content";
    sidebarScrollContent.style.flex = "1 1 auto";
    sidebarScrollContent.style.minHeight = "0";
    sidebarScrollContent.style.padding = "10px";
    sidebarScrollContent.style.overflowY = "auto";
    sidebarScrollContent.style.overflowX = "hidden";
    sidebarScrollContent.style.display = "flex";
    sidebarScrollContent.style.flexDirection = "column";

    const sidebarScrollbar = document.createElement("div");
    sidebarScrollbar.className = "string-multiline-tag-editor-sidebar-scrollbar";

    const sidebarScrollbarThumb = document.createElement("div");
    sidebarScrollbarThumb.className = "string-multiline-tag-editor-sidebar-scrollbar-thumb";
    sidebarScrollbar.appendChild(sidebarScrollbarThumb);

    const updateSidebarScrollbar = () => {
        if (!state.sidebarExpanded) {
            sidebarScrollbar.style.opacity = "0";
            sidebarScrollbar.style.pointerEvents = "none";
            sidebarScrollbarThumb.style.transform = "translateY(0)";
            sidebarScrollbarThumb.style.height = "0";
            return;
        }

        const visibleHeight = sidebarScrollContent.clientHeight;
        const scrollHeight = sidebarScrollContent.scrollHeight;
        const maxScrollTop = Math.max(0, scrollHeight - visibleHeight);
        const hasOverflow = maxScrollTop > 1;
        const topOffset = sidebarScrollContent.offsetTop + 6;
        const bottomOffset = Math.max(6, sidebar.clientHeight - (sidebarScrollContent.offsetTop + visibleHeight) + 6);

        sidebarScrollbar.style.top = `${topOffset}px`;
        sidebarScrollbar.style.bottom = `${bottomOffset}px`;

        sidebarScrollbar.style.opacity = hasOverflow ? "" : "0";
        sidebarScrollbar.style.pointerEvents = hasOverflow ? "auto" : "none";

        if (!hasOverflow) {
            sidebarScrollbarThumb.style.transform = "translateY(0)";
            sidebarScrollbarThumb.style.height = "0";
            return;
        }

        const trackHeight = visibleHeight - 8;
        const thumbHeight = Math.max(20, (visibleHeight / scrollHeight) * trackHeight);
        const availableTravel = Math.max(0, trackHeight - thumbHeight);
        const progress = maxScrollTop > 0 ? sidebarScrollContent.scrollTop / maxScrollTop : 0;
        const thumbOffset = progress * availableTravel;

        sidebarScrollbarThumb.style.height = `${thumbHeight}px`;
        sidebarScrollbarThumb.style.transform = `translateY(${thumbOffset}px)`;
    };

    const syncSidebarLayout = ({ persist = true } = {}) => {
        const effectiveWidth = getEffectiveSidebarWidth();
        const isExpanded = state.sidebarExpanded;
        const isEditorView = (state.activeTopView || "editor") === "editor";

        sidebar.classList.toggle("is-collapsed", !isExpanded);
        sidebar.style.width = `${effectiveWidth}px`;
        sidebar.style.minWidth = isExpanded ? `${MIN_SIDEBAR_WIDTH}px` : `${COLLAPSED_SIDEBAR_WIDTH}px`;
        sidebar.style.maxWidth = isExpanded ? `${MAX_SIDEBAR_WIDTH}px` : `${COLLAPSED_SIDEBAR_WIDTH}px`;

        if (resizeDivider) {
            resizeDivider.style.left = (effectiveWidth - 3) + "px";
            resizeDivider.style.display = isExpanded && isEditorView ? "block" : "none";
        }

        if (sidebarToggle) {
            sidebarToggle.classList.toggle("is-hidden", !isEditorView);
            sidebarToggle.classList.toggle("is-collapsed", !isExpanded);
            sidebarToggle.textContent = isExpanded ? "‹" : "›";
            sidebarToggle.style.left = `${effectiveWidth - 1}px`;
            const sidebarToggleLabel = isExpanded ? "Collapse left panel" : "Expand left panel";
            sidebarToggle.title = sidebarToggleLabel;
            sidebarToggle.setAttribute("aria-label", sidebarToggleLabel);
        }

        updateSidebarScrollbar();

        if (persist) {
            state.saveToLocalStorage(storageKey);
        }
    };

    const setSidebarExpanded = (expanded, { persist = true } = {}) => {
        state.sidebarExpanded = !!expanded;
        syncSidebarLayout({ persist });

        if (state.sidebarExpanded) {
            requestAnimationFrame(updateSidebarScrollbar);
        }
    };

    const setSidebarResizeActive = (isActive) => {
        editorContainer.classList.toggle("is-resizing-sidebar", !!isActive);
    };

    // Function to update sidebar width and persist
    const setSidebarWidth = (newWidth) => {
        state.sidebarWidth = getClampedSidebarWidth(newWidth);

        if (state.sidebarExpanded) {
            syncSidebarLayout({ persist: false });
        }

        state.saveToLocalStorage(storageKey);
    };

    // Function to update UI scale
    const setUIScale = (factor) => {
        factor = Math.max(0.7, Math.min(1.5, factor)); // Clamp between 0.7 and 1.5
        state.uiScale = factor;
        sidebar.style.fontSize = (11 * factor) + "px";

        // Update all button and input sizes
        const buttons = sidebarScrollContent.querySelectorAll("button, input[type='text'], input[type='number'], select");
        buttons.forEach(btn => {
            const baseFontSize = 10;
            btn.style.fontSize = (baseFontSize * factor) + "px";
            btn.style.padding = (4 * factor) + "px " + (6 * factor) + "px";
        });

        state.saveToLocalStorage(storageKey);
        updateSidebarScrollbar();
    };

    // Create editor wrapper for contenteditable
    const textareaWrapper = document.createElement("div");
    textareaWrapper.className = "string-multiline-tag-editor-workspace";
    textareaWrapper.style.flex = "1 1 auto";
    textareaWrapper.style.display = "flex";
    textareaWrapper.style.flexDirection = "column";
    textareaWrapper.style.minHeight = "0";
    textareaWrapper.style.width = "100%";

    // Create contenteditable div - replaces both textarea and overlay
    const editor = document.createElement("div");
    editor.contentEditable = "true";
    editor.className = "comfy-multiline-input";
    editor.style.flex = "1 1 auto";
    editor.style.fontFamily = state.fontFamily;
    editor.style.fontSize = state.fontSize + "px";
    editor.style.padding = "10px";
    editor.style.border = "none";
    editor.style.background = "#1a1a1a";
    editor.style.color = "#eee";
    editor.style.outline = "none";
    editor.style.margin = "0";
    editor.style.minHeight = "0";
    editor.style.width = "100%";
    editor.style.lineHeight = "1.4";
    editor.style.letterSpacing = "0";
    editor.style.wordSpacing = "0";
    editor.style.whiteSpace = "pre-wrap";
    editor.style.wordWrap = "break-word";
    editor.style.overflowWrap = "break-word";
    editor.style.tabSize = "4";
    editor.style.MozTabSize = "4";
    editor.style.caretColor = "#eee";
    editor.spellcheck = false;

    const editorStatusBar = document.createElement("div");
    editorStatusBar.className = "string-multiline-tag-editor-statusbar";

    const editorStatusChips = document.createElement("div");
    editorStatusChips.className = "string-multiline-tag-editor-chips";

    const charactersChip = document.createElement("span");
    charactersChip.className = "string-multiline-tag-editor-chip is-secondary";
    const inlineEditsChip = document.createElement("span");
    inlineEditsChip.className = "string-multiline-tag-editor-chip is-tertiary";
    const findChipBtn = document.createElement("button");
    findChipBtn.type = "button";
    findChipBtn.className = "string-multiline-tag-editor-chip string-multiline-tag-editor-chip-button";
    findChipBtn.title = "Find / Replace";
    findChipBtn.textContent = "Find/Replace";
    editorStatusChips.appendChild(charactersChip);
    editorStatusChips.appendChild(inlineEditsChip);
    editorStatusChips.appendChild(findChipBtn);

    const editorStatusStats = document.createElement("div");
    editorStatusStats.className = "string-multiline-tag-editor-stats";

    editorStatusBar.appendChild(editorStatusChips);
    editorStatusBar.appendChild(editorStatusStats);

    const findReplaceBar = document.createElement("div");
    findReplaceBar.className = "string-multiline-tag-editor-findbar";
    if (!state.findReplaceOpen) {
        findReplaceBar.classList.add("is-hidden");
    }

    const createFindReplaceInput = (placeholder) => {
        const input = document.createElement("input");
        input.type = "text";
        input.placeholder = placeholder;
        input.className = "string-multiline-tag-editor-findbar-input";
        input.spellcheck = false;
        return input;
    };

    const createFindReplaceButton = (label, title, className = "") => {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = label;
        button.title = title;
        button.className = `string-multiline-tag-editor-findbar-btn${className ? ` ${className}` : ""}`;
        return button;
    };

    const createFindReplaceToggle = (label, title) => {
        const button = createFindReplaceButton(label, title, "is-toggle");
        return button;
    };

    const findInput = createFindReplaceInput("Find");
    const replaceInput = createFindReplaceInput("Replace");
    const findCount = document.createElement("span");
    findCount.className = "string-multiline-tag-editor-findbar-count";
    const findError = document.createElement("span");
    findError.className = "string-multiline-tag-editor-findbar-error";

    const prevMatchBtn = createFindReplaceButton("Prev", "Previous match");
    const nextMatchBtn = createFindReplaceButton("Next", "Next match");
    const replaceBtn = createFindReplaceButton("Replace", "Replace active match");
    const replaceAllBtn = createFindReplaceButton("Replace All", "Replace all matches");
    const matchCaseBtn = createFindReplaceToggle("Aa", "Match case");
    const wholeWordBtn = createFindReplaceToggle("W", "Whole word");
    const regexBtn = createFindReplaceToggle(".*", "Regex");
    const selectionOnlyBtn = createFindReplaceToggle("Selection", "Search only inside current selection");
    const closeFindBtn = createFindReplaceButton("×", "Close find and replace", "is-close");

    const replaceGroup = document.createElement("div");
    replaceGroup.className = "string-multiline-tag-editor-findbar-group";
    replaceGroup.appendChild(replaceInput);
    replaceGroup.appendChild(replaceBtn);
    replaceGroup.appendChild(replaceAllBtn);

    const optionsGroup = document.createElement("div");
    optionsGroup.className = "string-multiline-tag-editor-findbar-group";
    optionsGroup.appendChild(matchCaseBtn);
    optionsGroup.appendChild(wholeWordBtn);
    optionsGroup.appendChild(regexBtn);
    optionsGroup.appendChild(selectionOnlyBtn);

    const navGroup = document.createElement("div");
    navGroup.className = "string-multiline-tag-editor-findbar-group";
    navGroup.appendChild(findInput);
    navGroup.appendChild(findCount);
    navGroup.appendChild(prevMatchBtn);
    navGroup.appendChild(nextMatchBtn);

    const feedbackGroup = document.createElement("div");
    feedbackGroup.className = "string-multiline-tag-editor-findbar-feedback";
    feedbackGroup.appendChild(findError);

    findReplaceBar.appendChild(navGroup);
    findReplaceBar.appendChild(replaceGroup);
    findReplaceBar.appendChild(optionsGroup);
    findReplaceBar.appendChild(feedbackGroup);
    findReplaceBar.appendChild(closeFindBtn);

    const editorSurface = document.createElement("div");
    editorSurface.className = "string-multiline-tag-editor-surface";

    const editorScrollbar = document.createElement("div");
    editorScrollbar.className = "string-multiline-tag-editor-editor-scrollbar";

    const editorScrollbarThumb = document.createElement("div");
    editorScrollbarThumb.className = "string-multiline-tag-editor-editor-scrollbar-thumb";
    editorScrollbar.appendChild(editorScrollbarThumb);
    let editorScrollbarDragState = null;
    let renderedLogicalLineHtmlParts = [""];
    const EDITOR_LOGICAL_LINE_CLASS = "string-multiline-tag-editor-editor-line";

    const isEditorLogicalLineElement = (node) => (
        node instanceof HTMLElement &&
        node.classList.contains(EDITOR_LOGICAL_LINE_CLASS)
    );

    const getRenderedLogicalLineElements = () => (
        Array.from(editor.children).filter((child) => isEditorLogicalLineElement(child))
    );

    const updateEditorScrollbar = () => {
        const visibleHeight = editor.clientHeight;
        const scrollHeight = editor.scrollHeight;
        const maxScrollTop = Math.max(0, scrollHeight - visibleHeight);
        const hasOverflow = maxScrollTop > 1;

        editorScrollbar.style.opacity = hasOverflow ? "" : "0";
        editorScrollbar.style.pointerEvents = hasOverflow ? "auto" : "none";

        if (!hasOverflow) {
            editorScrollbarThumb.style.transform = "translateY(0)";
            editorScrollbarThumb.style.height = "0";
            return;
        }

        const trackHeight = Math.max(0, editorScrollbar.clientHeight);
        const thumbHeight = Math.max(20, (visibleHeight / scrollHeight) * trackHeight);
        const availableTravel = Math.max(0, trackHeight - thumbHeight);
        const progress = maxScrollTop > 0 ? editor.scrollTop / maxScrollTop : 0;
        const thumbOffset = progress * availableTravel;

        editorScrollbarThumb.style.height = `${thumbHeight}px`;
        editorScrollbarThumb.style.transform = `translateY(${thumbOffset}px)`;
    };

    const stopEditorScrollbarDrag = () => {
        if (!editorScrollbarDragState) {
            return;
        }

        window.removeEventListener("pointermove", handleEditorScrollbarPointerMove, true);
        window.removeEventListener("pointerup", stopEditorScrollbarDrag, true);
        window.removeEventListener("pointercancel", stopEditorScrollbarDrag, true);
        editorSurface.classList.remove("is-dragging-scrollbar");
        editorScrollbarDragState = null;
    };

    const handleEditorScrollbarPointerMove = (event) => {
        if (!editorScrollbarDragState) {
            return;
        }

        event.preventDefault();
        event.stopPropagation();

        const deltaY = event.clientY - editorScrollbarDragState.startY;
        const scrollDelta = editorScrollbarDragState.availableTravel > 0
            ? (deltaY / editorScrollbarDragState.availableTravel) * editorScrollbarDragState.maxScrollTop
            : 0;
        editor.scrollTop = Math.max(0, Math.min(
            editorScrollbarDragState.startScrollTop + scrollDelta,
            editorScrollbarDragState.maxScrollTop
        ));
        updateEditorScrollbar();
    };

    editorScrollbarThumb.addEventListener("pointerdown", (event) => {
        const visibleHeight = editor.clientHeight;
        const scrollHeight = editor.scrollHeight;
        const maxScrollTop = Math.max(0, scrollHeight - visibleHeight);
        if (event.button !== 0 || maxScrollTop <= 0) {
            return;
        }

        const trackHeight = Math.max(0, editorScrollbar.clientHeight);
        const thumbHeight = editorScrollbarThumb.getBoundingClientRect().height;
        const availableTravel = Math.max(0, trackHeight - thumbHeight);

        event.preventDefault();
        event.stopPropagation();

        editorScrollbarDragState = {
            startY: event.clientY,
            startScrollTop: editor.scrollTop,
            maxScrollTop,
            availableTravel
        };

        editorSurface.classList.add("is-dragging-scrollbar");
        window.addEventListener("pointermove", handleEditorScrollbarPointerMove, true);
        window.addEventListener("pointerup", stopEditorScrollbarDrag, true);
        window.addEventListener("pointercancel", stopEditorScrollbarDrag, true);
    });

    const updateEditorMetrics = () => {
        const plainText = getPlainText();
        const characterTags = (plainText.match(/\[[^\]|]+(?:\|[^\]]+)?\]/g) || [])
            .map(tag => tag.slice(1, -1).split("|")[0])
            .filter(firstPart => firstPart && !firstPart.includes(":"));
        const uniqueCharacters = new Set(characterTags);
        const inlineEditCount = (plainText.match(/<[^<>\r\n]+>/g) || []).length;
        const wordCount = plainText.trim() ? plainText.trim().split(/\s+/).length : 0;
        const lineCount = plainText === "" ? 1 : plainText.split("\n").length;
        const gutterDigits = String(lineCount).length;
        const gutterWidth = `calc(${Math.max(2, gutterDigits)}ch + 2px)`;

        charactersChip.textContent = `Characters: ${uniqueCharacters.size}`;
        inlineEditsChip.textContent = `Inline Tags: ${inlineEditCount}`;
        editorStatusStats.textContent = `${lineCount} lines | ${wordCount} words | ${plainText.length} chars`;
        editor.style.setProperty("--tts-editor-gutter-width", gutterWidth);
        updateEditorScrollbar();
    };

    // Function to update font size and persist it
    const setFontSize = (newSize) => {
        newSize = Math.max(2, Math.min(120, newSize)); // Clamp between 2px and 120px
        state.fontSize = newSize;
        editor.style.fontSize = newSize + "px";
        state.saveToLocalStorage(storageKey);
        updateEditorMetrics();
    };

    const setFontFamily = (newFamily) => {
        editor.style.fontFamily = newFamily;
        state.fontFamily = newFamily;
        state.saveToLocalStorage(storageKey);
        updateEditorMetrics();
    };

    // Initialize with text
    editor.textContent = state.text;

    const INTERNAL_MARKER_PATTERN = /(?:\x00)?(?:NUM_START(?:_\d+)?|NUM_END|SRT_START|SRT_END|TAG_START|TAG_END|EDIT_START|EDIT_END|COMMA_START|COMMA_END|PERIOD_START|PERIOD_END|PUNCT_START|PUNCT_END|SPACE_START|SPACE_END|QUOTE_START|QUOTE_END)(?:\x00)?/g;

    const stripInternalMarkers = (text) => text.replace(INTERNAL_MARKER_PATTERN, "");
    const stripResidualMarkerArtifacts = (text) => stripInternalMarkers(text).replace(/\x00/g, "");
    const highlightResidualSquareBracketTags = (html) => {
        if (!html.includes("[")) {
            return html;
        }

        const tempRoot = document.createElement("div");
        tempRoot.innerHTML = html;

        const textNodes = [];
        const walker = document.createTreeWalker(tempRoot, NodeFilter.SHOW_TEXT);
        let currentNode;
        while ((currentNode = walker.nextNode())) {
            textNodes.push(currentNode);
        }

        const rawTagPattern = /\[[^\]\r\n]+\]/g;
        textNodes.forEach((textNode) => {
            const textContent = textNode.textContent || "";
            if (!textContent.includes("[")) {
                return;
            }

            const parentElement = textNode.parentElement;
            if (
                !parentElement ||
                parentElement.closest(".string-multiline-tag-editor-srt-timing, .string-multiline-tag-editor-srt-number") ||
                (parentElement.tagName === "SPAN" && parentElement.getAttribute("style"))
            ) {
                return;
            }

            rawTagPattern.lastIndex = 0;
            if (!rawTagPattern.test(textContent)) {
                return;
            }

            rawTagPattern.lastIndex = 0;
            const fragment = document.createDocumentFragment();
            let lastIndex = 0;
            let match;

            while ((match = rawTagPattern.exec(textContent)) !== null) {
                if (match.index > lastIndex) {
                    fragment.appendChild(document.createTextNode(textContent.slice(lastIndex, match.index)));
                }

                const tagSpan = document.createElement("span");
                tagSpan.className = "string-multiline-tag-editor-tag-token";
                tagSpan.style.color = "#38d7ae";
                tagSpan.style.fontWeight = "700";
                tagSpan.textContent = match[0];
                fragment.appendChild(tagSpan);
                lastIndex = match.index + match[0].length;
            }

            if (lastIndex < textContent.length) {
                fragment.appendChild(document.createTextNode(textContent.slice(lastIndex)));
            }

            textNode.replaceWith(fragment);
        });

        return tempRoot.innerHTML;
    };
    let timingDragController = null;
    let cueEditController = null;

    const selectionIsInsideEditor = (selection) => {
        if (!selection || selection.rangeCount === 0) {
            return false;
        }

        const range = selection.getRangeAt(0);
        return editor.contains(range.commonAncestorContainer);
    };

    const getNodePlainText = (node) => {
        if (!node) {
            return "";
        }

        if (node.nodeType === Node.TEXT_NODE) {
            return node.textContent || "";
        }

        if (node.nodeName === "BR") {
            const parentNode = node.parentNode;
            if (isEditorLogicalLineElement(parentNode) && parentNode.childNodes.length === 1) {
                return "";
            }
            return "\n";
        }

        let text = "";
        const childNodes = Array.from(node.childNodes);
        childNodes.forEach((child, index) => {
            text += getNodePlainText(child);
            if (isEditorLogicalLineElement(child) && index < childNodes.length - 1) {
                text += "\n";
            }
        });
        return text;
    };

    // Helper to get plain text (strip HTML for state management)
    const getPlainText = () => {
        return stripInternalMarkers(getNodePlainText(editor));
    };

    // Save caret position before update
    const getCaretPos = () => {
        const selection = window.getSelection();
        if (!selectionIsInsideEditor(selection)) {
            return state.lastCursorPosition || 0;
        }

        const range = selection.getRangeAt(0);
        const preRange = range.cloneRange();
        preRange.selectNodeContents(editor);
        preRange.setEnd(range.endContainer, range.endOffset);

        const fragment = preRange.cloneContents();
        const caretPos = stripInternalMarkers(getNodePlainText(fragment)).length;
        state.lastCursorPosition = caretPos;
        return caretPos;
    };

    const getSelectionRange = () => {
        const selection = window.getSelection();
        if (!selectionIsInsideEditor(selection) || selection.rangeCount === 0 || selection.isCollapsed) {
            return null;
        }

        const range = selection.getRangeAt(0);
        const preRange = range.cloneRange();
        preRange.selectNodeContents(editor);
        preRange.setEnd(range.startContainer, range.startOffset);

        const start = stripInternalMarkers(getNodePlainText(preRange.cloneContents())).length;
        const selectedText = stripInternalMarkers(getNodePlainText(range.cloneContents()));

        return {
            start,
            end: start + selectedText.length,
            text: selectedText
        };
    };

    const resolveGenericTextPoint = (rootNode, targetPos) => {
        let charCount = 0;
        let nodeStack = [rootNode];
        let node;
        let lastTextNode = null;

        while ((node = nodeStack.pop())) {
            if (node.nodeType === Node.TEXT_NODE) {
                lastTextNode = node;
                const nextCharCount = charCount + node.length;
                if (targetPos <= nextCharCount) {
                    return { node, offset: targetPos - charCount };
                }
                charCount = nextCharCount;
            } else if (node.nodeName === "BR") {
                const nextCharCount = charCount + 1;
                if (targetPos <= nextCharCount) {
                    const parentNode = node.parentNode || rootNode;
                    const childIndex = Array.prototype.indexOf.call(parentNode.childNodes, node);
                    return { node: parentNode, offset: childIndex + 1 };
                }
                charCount = nextCharCount;
            } else {
                let i = node.childNodes.length;
                while (i--) {
                    nodeStack.push(node.childNodes[i]);
                }
            }
        }

        if (lastTextNode) {
            return { node: lastTextNode, offset: lastTextNode.length };
        }

        return { node: rootNode, offset: rootNode.childNodes.length };
    };

    const resolvePointWithinNode = (rootNode, localTargetPos) => {
        if (localTargetPos <= 0) {
            return { node: rootNode, offset: 0 };
        }

        let charCount = 0;
        let nodeStack = [rootNode];
        let node;
        let lastTextNode = null;

        while ((node = nodeStack.pop())) {
            if (node.nodeType === Node.TEXT_NODE) {
                lastTextNode = node;
                const nextCharCount = charCount + node.length;
                if (localTargetPos <= nextCharCount) {
                    return { node, offset: localTargetPos - charCount };
                }
                charCount = nextCharCount;
            } else if (node.nodeName === "BR") {
                const parentNode = node.parentNode;
                const isPlaceholderBreak = isEditorLogicalLineElement(parentNode) && parentNode.childNodes.length === 1;
                if (isPlaceholderBreak) {
                    continue;
                }

                const nextCharCount = charCount + 1;
                if (localTargetPos <= nextCharCount) {
                    return { node: parentNode || rootNode, offset: parentNode ? Array.prototype.indexOf.call(parentNode.childNodes, node) + 1 : 0 };
                }
                charCount = nextCharCount;
            } else {
                let i = node.childNodes.length;
                while (i--) {
                    nodeStack.push(node.childNodes[i]);
                }
            }
        }

        if (lastTextNode) {
            return { node: lastTextNode, offset: lastTextNode.length };
        }

        return { node: rootNode, offset: rootNode.childNodes.length };
    };

    const resolveEditorPoint = (pos) => {
        const plainTextLength = getPlainText().length;
        const targetPos = Math.max(0, Math.min(pos, plainTextLength));
        const renderedLogicalLineElements = getRenderedLogicalLineElements();

        if (renderedLogicalLineElements.length) {
            let remainingPos = targetPos;
            for (let lineIndex = 0; lineIndex < renderedLogicalLineElements.length; lineIndex++) {
                const lineElement = renderedLogicalLineElements[lineIndex];
                const lineTextLength = stripInternalMarkers(getNodePlainText(lineElement)).length;

                if (remainingPos <= lineTextLength) {
                    return resolvePointWithinNode(lineElement, remainingPos);
                }

                remainingPos -= lineTextLength;

                if (lineIndex < renderedLogicalLineElements.length - 1) {
                    if (remainingPos === 1) {
                        return resolvePointWithinNode(renderedLogicalLineElements[lineIndex + 1], 0);
                    }
                    remainingPos -= 1;
                }
            }
        }

        return resolveGenericTextPoint(editor, targetPos);
    };

    const setSelection = (startPos, endPos, { focusEditor = true } = {}) => {
        const selection = window.getSelection();
        const range = document.createRange();
        const startPoint = resolveEditorPoint(startPos);
        const endPoint = resolveEditorPoint(endPos);

        if (!startPoint || !endPoint) {
            return;
        }
        if (!document.contains(startPoint.node) || !document.contains(endPoint.node)) {
            return;
        }

        range.setStart(startPoint.node, startPoint.offset);
        range.setEnd(endPoint.node, endPoint.offset);
        selection.removeAllRanges();
        selection.addRange(range);

        state.lastCursorPosition = Math.max(0, Math.min(endPos, getPlainText().length));
        if (focusEditor) {
            editor.focus();
        }
    };

    // Restore caret position after update
    const setCaretPos = (pos) => {
        setSelection(pos, pos, { focusEditor: false });
    };

    let findMatches = [];
    let activeFindMatchIndex = -1;
    let findCompiledQuery = null;
    let findErrorText = "";

    const getFindOptions = () => ({
        matchCase: !!state.findMatchCase,
        wholeWord: !!state.findWholeWord,
        regex: !!state.findRegex,
        selectionOnly: !!state.findSelectionOnly
    });

    const getEffectiveSelectionScope = () => {
        if (!state.findSelectionOnly) {
            return null;
        }
        const selection = getSelectionRange();
        if (!selection || selection.start === selection.end) {
            return null;
        }
        return selection;
    };

    const getDefaultFindMatchIndex = (matches, caretPos) => {
        if (!matches.length) {
            return -1;
        }
        const containingIndex = matches.findIndex((match) => caretPos >= match.start && caretPos <= match.end);
        if (containingIndex !== -1) {
            return containingIndex;
        }
        const nextIndex = matches.findIndex((match) => match.start >= caretPos);
        return nextIndex !== -1 ? nextIndex : 0;
    };

    const syncFindReplaceResults = ({ preserveActive = false } = {}) => {
        const plainText = getPlainText();
        const selectionScope = getEffectiveSelectionScope();
        if (state.findSelectionOnly && !selectionScope) {
            findMatches = [];
            findCompiledQuery = null;
            findErrorText = "Selection mode needs an active text selection.";
            activeFindMatchIndex = -1;
            updateHighlights();
            return;
        }
        const result = findTextMatches(plainText, findInput.value, getFindOptions(), selectionScope);
        findMatches = result.matches;
        findCompiledQuery = result.compiled;
        findErrorText = result.error || "";

        if (!preserveActive || activeFindMatchIndex >= findMatches.length || activeFindMatchIndex < 0) {
            activeFindMatchIndex = getDefaultFindMatchIndex(findMatches, getCaretPos());
        }

        if (!findMatches.length) {
            activeFindMatchIndex = -1;
        }

        updateHighlights();
    };

    const updateFindReplaceUiState = () => {
        findReplaceBar.classList.toggle("is-hidden", !state.findReplaceOpen);
        matchCaseBtn.classList.toggle("is-active", !!state.findMatchCase);
        wholeWordBtn.classList.toggle("is-active", !!state.findWholeWord);
        regexBtn.classList.toggle("is-active", !!state.findRegex);
        selectionOnlyBtn.classList.toggle("is-active", !!state.findSelectionOnly);
        findInput.classList.toggle("has-error", !!findErrorText);
        findError.textContent = findErrorText || "";
        const activeLabel = activeFindMatchIndex >= 0 ? activeFindMatchIndex + 1 : 0;
        findCount.textContent = `${activeLabel}/${findMatches.length}`;
        const hasMatches = findMatches.length > 0 && !findErrorText;
        prevMatchBtn.disabled = !hasMatches;
        nextMatchBtn.disabled = !hasMatches;
        replaceBtn.disabled = !hasMatches;
        replaceAllBtn.disabled = !hasMatches;
    };

    const persistFindUiState = () => {
        state.saveToLocalStorage(storageKey);
        updateFindReplaceUiState();
    };

    const openFindReplace = (mode = "find") => {
        state.findReplaceOpen = true;
        state.findReplaceMode = mode === "replace" ? "replace" : "find";
        const selection = getSelectionRange();
        if (!findInput.value && selection?.text && !selection.text.includes("\n")) {
            findInput.value = selection.text;
        }
        syncFindReplaceResults();
        persistFindUiState();
        setTimeout(() => {
            if (mode === "replace") {
                replaceInput.focus();
                replaceInput.select();
            } else {
                findInput.focus();
                findInput.select();
            }
        }, 0);
    };

    const closeFindReplace = () => {
        state.findReplaceOpen = false;
        findErrorText = "";
        findMatches = [];
        activeFindMatchIndex = -1;
        persistFindUiState();
        updateHighlights();
        setTimeout(() => {
            editor.focus();
        }, 0);
    };

    const focusFindMatchAtIndex = (index) => {
        if (!findMatches.length) {
            updateFindReplaceUiState();
            return;
        }

        const normalizedIndex = ((index % findMatches.length) + findMatches.length) % findMatches.length;
        activeFindMatchIndex = normalizedIndex;
        const match = findMatches[normalizedIndex];
        updateFindReplaceUiState();
        updateHighlights();
        setTimeout(() => {
            setSelection(match.start, match.end);
            const activeHighlight = editor.querySelector(".string-multiline-tag-editor-find-match.is-active");
            activeHighlight?.scrollIntoView({ block: "nearest", inline: "nearest" });
        }, 0);
    };

    const focusNextFindMatch = () => {
        if (!findMatches.length) {
            syncFindReplaceResults();
            return;
        }
        focusFindMatchAtIndex(activeFindMatchIndex + 1);
    };

    const focusPreviousFindMatch = () => {
        if (!findMatches.length) {
            syncFindReplaceResults();
            return;
        }
        focusFindMatchAtIndex(activeFindMatchIndex - 1);
    };

    const commitEditorTextChange = (newText, newSelectionStart, newSelectionEnd = newSelectionStart, { focusEditor = true } = {}) => {
        setEditorText(newText);
        state.text = newText;
        state.addToHistory(newText, newSelectionEnd);
        state.saveToLocalStorage(storageKey);
        widget.value = newText;
        widget.callback?.(newText);
        historyStatus.textContent = state.getHistoryStatus();
        syncFindReplaceResults();

        setTimeout(() => {
            if (newSelectionStart === newSelectionEnd) {
                if (focusEditor) {
                    editor.focus();
                }
                setCaretPos(newSelectionStart);
            } else {
                setSelection(newSelectionStart, newSelectionEnd, { focusEditor });
            }
        }, 0);
    };

    const replaceCurrentFindMatch = () => {
        if (activeFindMatchIndex < 0 || !findMatches[activeFindMatchIndex] || findErrorText) {
            return;
        }

        const currentText = getPlainText();
        const currentMatch = findMatches[activeFindMatchIndex];
        const replacementResult = replaceMatches(currentText, [currentMatch], replaceInput.value, findCompiledQuery, getFindOptions());
        const replacementTextLength = replacementResult.text.length - (currentText.length - (currentMatch.end - currentMatch.start));
        const nextSelectionStart = currentMatch.start;
        const nextSelectionEnd = currentMatch.start + replacementTextLength;
        commitEditorTextChange(replacementResult.text, nextSelectionStart, nextSelectionEnd);
    };

    const replaceAllFindMatches = () => {
        if (!findMatches.length || findErrorText) {
            return;
        }

        const currentText = getPlainText();
        const replacementResult = replaceMatches(currentText, findMatches, replaceInput.value, findCompiledQuery, getFindOptions());
        commitEditorTextChange(replacementResult.text, 0, 0);
        showNotification(`✓ Replaced ${replacementResult.replacements} match${replacementResult.replacements === 1 ? "" : "es"}`, 1800);
    };

    const getLineMatchRanges = (lineIndex, lines) => {
        if (!findMatches.length) {
            return [];
        }

        let lineStart = 0;
        for (let index = 0; index < lineIndex; index++) {
            lineStart += lines[index].length + 1;
        }
        const lineEnd = lineStart + lines[lineIndex].length;

        return findMatches
            .map((match, matchIndex) => ({
                start: Math.max(0, match.start - lineStart),
                end: Math.min(lines[lineIndex].length, match.end - lineStart),
                isActive: matchIndex === activeFindMatchIndex,
                intersects: match.start < lineEnd && match.end > lineStart
            }))
            .filter((match) => match.intersects && match.end > match.start);
    };

    const resolveLineDomPoint = (root, targetOffset) => {
        let charCount = 0;
        const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
        let node;
        let lastTextNode = null;

        while ((node = walker.nextNode())) {
            lastTextNode = node;
            const nextCharCount = charCount + node.textContent.length;
            if (targetOffset <= nextCharCount) {
                return { node, offset: targetOffset - charCount };
            }
            charCount = nextCharCount;
        }

        if (lastTextNode) {
            return { node: lastTextNode, offset: lastTextNode.textContent.length };
        }

        return null;
    };

    const applyFindHighlightsToLineHtml = (lineHtml, ranges) => {
        if (!ranges.length || !lineHtml || lineHtml === "<br>") {
            return lineHtml;
        }

        const tempRoot = document.createElement("div");
        tempRoot.innerHTML = lineHtml;
        const sortedRanges = [...ranges].sort((a, b) => b.start - a.start);

        sortedRanges.forEach((rangeInfo) => {
            const startPoint = resolveLineDomPoint(tempRoot, rangeInfo.start);
            const endPoint = resolveLineDomPoint(tempRoot, rangeInfo.end);
            if (!startPoint || !endPoint) {
                return;
            }

            const domRange = document.createRange();
            domRange.setStart(startPoint.node, startPoint.offset);
            domRange.setEnd(endPoint.node, endPoint.offset);

            const wrapper = document.createElement("span");
            wrapper.className = `string-multiline-tag-editor-find-match${rangeInfo.isActive ? " is-active" : ""}`;
            const fragment = domRange.extractContents();
            wrapper.appendChild(fragment);
            domRange.insertNode(wrapper);
        });

        return tempRoot.innerHTML;
    };

    // Function to highlight syntax in contenteditable
    const updateHighlights = () => {
        const plainText = getPlainText();
        const caretPos = getCaretPos();
        const selectionBeforeRender = getSelectionRange();
        const activeElement = document.activeElement;
        const shouldRestoreEditorSelection = activeElement !== findInput && activeElement !== replaceInput;
        let html = plainText;
        let cueNumberIndex = 0;
        let timingHandleIndex = 0;

        // Highlight SRT sequence numbers - bright red
        html = html.replace(
            /^(\d+)\s*\n(\d{2}:\d{2}:\d{2},\d{3}\s+-->\s+\d{2}:\d{2}:\d{2},\d{3})/gm,
            (_, cueNumber, timingLine) => `\x00NUM_START_${cueNumberIndex++}\x00${cueNumber}\x00NUM_END\x00\n${timingLine}`
        );

        // Highlight SRT timings - bright orange
        html = html.replace(
            /\d{2}:\d{2}:\d{2},\d{3}\s+-->\s+\d{2}:\d{2}:\d{2},\d{3}/g,
            '\x00SRT_START\x00$&\x00SRT_END\x00'
        );

        // Highlight character tags (square brackets) - bright cyan
        html = html.replace(
            /(\[[^\]]+\])/g,
            '\x00TAG_START\x00$1\x00TAG_END\x00'
        );

        if (state.activeSegmentTagEngine === "zonos3_mini") {
            html = html.replace(TagUtilities.ZONOS_EMPHASIS_MARK, (mark, words) => (
                `\x00TAG_START\x00{\x00TAG_END\x00${words}\x00TAG_START\x00${mark.slice(words.length + 1)}\x00TAG_END\x00`
            ));
        }

        const activeInlineEngine = state.activeInlineTagEngine || "step_audio_editx";

        // Highlight inline edit tags with engine-aware warnings.
        html = html.replace(/(<[^<>\r\n]+>)/g, (tag) => {
            const analysis = TagUtilities.analyzeInlineTag(tag);
            if ((analysis.engines || new Set()).size === 0) {
                return `\x00EDIT_INVALID\x00${tag}\x00EDIT_END\x00`;
            }
            if (!(analysis.engines || new Set()).has(activeInlineEngine)) {
                return `\x00EDIT_FOREIGN\x00${tag}\x00EDIT_END\x00`;
            }
            return `\x00EDIT_START\x00${tag}\x00EDIT_END\x00`;
        });

        // Highlight complete straight or curly quoted spans. Quoted values
        // inside parameter/inline tags retain the stronger tag highlighting.
        html = SyntaxHighlighter.markQuotedSpans(html);

        // Highlight commas - green
        html = html.replace(/,/g, '\x00COMMA_START\x00,\x00COMMA_END\x00');

        // Highlight periods - golden yellow
        html = html.replace(/\./g, '\x00PERIOD_START\x00.\x00PERIOD_END\x00');

        // Highlight punctuation - light salmon
        html = html.replace(/[?!;]/g, '\x00PUNCT_START\x00$&\x00PUNCT_END\x00');

        // Highlight multiple spaces (2 or more) - subtle background
        html = html.replace(/  +/g, '\x00SPACE_START\x00$&\x00SPACE_END\x00');

        // Escape HTML
        html = html
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;");

        // Replace placeholders with spans
        html = html
            .replace(/\x00NUM_START_(\d+)\x00(.*?)\x00NUM_END\x00/g, (_, cueIndex, cueNumber) => buildSRTCueNumberMarkup(cueNumber, Number(cueIndex)))
            .replace(/\x00SRT_START\x00(.*?)\x00SRT_END\x00/g, (_, timingText) => buildSRTTimingMarkup(stripInternalMarkers(timingText).replace(/&gt;/g, ">"), timingHandleIndex++))
            .replace(/\x00TAG_START\x00(.*?)\x00TAG_END\x00/g, '<span class="string-multiline-tag-editor-tag-token" style="color: #38d7ae; font-weight: 700;">$1</span>')
            .replace(/\x00EDIT_INVALID\x00(.*?)\x00EDIT_END\x00/g, '<span class="string-multiline-tag-editor-tag-token" style="color: #ff5555; font-weight: 700; text-decoration: underline wavy #ff5555;">$1</span>')
            .replace(/\x00EDIT_FOREIGN\x00(.*?)\x00EDIT_END\x00/g, '<span class="string-multiline-tag-editor-tag-token" style="color: #e67e22; font-weight: 700; text-decoration: underline wavy #e67e22;">$1</span>')
            .replace(/\x00EDIT_START\x00(.*?)\x00EDIT_END\x00/g, '<span class="string-multiline-tag-editor-tag-token" style="color: #a6d700; font-weight: 700;">$1</span>')
            .replace(/\x00COMMA_START\x00(.*?)\x00COMMA_END\x00/g, '<span style="color: #7bd6a7; font-weight: bold;">$1</span>')
            .replace(/\x00PERIOD_START\x00(.*?)\x00PERIOD_END\x00/g, '<span style="color: #e3be69; font-weight: bold;">$1</span>')
            .replace(/\x00PUNCT_START\x00(.*?)\x00PUNCT_END\x00/g, '<span style="color: #f0a1a1;">$1</span>')
            .replace(/\x00SPACE_START\x00(.*?)\x00SPACE_END\x00/g, '<span style="background: #2a2a2a; color: #eee;">$1</span>')
            .replace(/\x00QUOTE_START\x00(.*?)\x00QUOTE_END\x00/g, '<span class="string-multiline-tag-editor-quote-token">$1</span>');

        // Safety net: if any placeholder token survives the replacement chain,
        // strip it before the editor HTML is rendered.
        html = stripResidualMarkerArtifacts(html);
        html = highlightResidualSquareBracketTags(html);

        const plainLines = plainText.split("\n");
        renderedLogicalLineHtmlParts = html.split("\n");
        renderedLogicalLineHtmlParts = renderedLogicalLineHtmlParts.map((lineHtml, index) => (
            applyFindHighlightsToLineHtml(
                lineHtml && lineHtml.length ? lineHtml : "<br>",
                getLineMatchRanges(index, plainLines)
            )
        ));
        html = renderedLogicalLineHtmlParts.map((lineHtml, index) => (
            `<div class="${EDITOR_LOGICAL_LINE_CLASS}" data-line-index="${index}" data-line-number="${index + 1}">${lineHtml && lineHtml.length ? lineHtml : "<br>"}</div>`
        )).join("");

        // Update only if changed to avoid flicker
        if (editor.innerHTML !== html) {
            editor.innerHTML = html;
            if (!shouldRestoreEditorSelection) {
                // Keep focus in the find/replace inputs while still refreshing match markup.
            } else if (selectionBeforeRender && selectionBeforeRender.start !== selectionBeforeRender.end) {
                setSelection(selectionBeforeRender.start, selectionBeforeRender.end, { focusEditor: false });
            } else {
                setCaretPos(caretPos);
            }
        }
        timingDragController?.syncActiveHandle();
        updateEditorMetrics();
        updateFindReplaceUiState();
    };

    // Update on input
    editor.addEventListener("input", () => {
        updateHighlights();
    });

    // Initial highlight
    updateHighlights();

    // Create font selector floating box (above editor)
    const fontBox = document.createElement("div");
    fontBox.className = "string-multiline-tag-editor-toolbar";
    fontBox.style.padding = "8px 10px";
    fontBox.style.display = "flex";
    fontBox.style.gap = "12px";
    fontBox.style.alignItems = "center";
    fontBox.style.flexShrink = "0";

    // Font family dropdown
    const fontFamilyLabel = document.createElement("div");
    fontFamilyLabel.textContent = "Font";
    fontFamilyLabel.className = "string-multiline-tag-editor-toolbar-label";
    fontFamilyLabel.style.minWidth = "35px";

    const fontFamilySelect = document.createElement("select");
    fontFamilySelect.style.padding = "4px 6px";
    fontFamilySelect.style.fontSize = "10px";
    fontFamilySelect.className = "string-multiline-tag-editor-toolbar-select";
    fontFamilySelect.style.cursor = "pointer";
    fontFamilySelect.style.flex = "1";

    // Add diverse fonts - web-safe alternatives (no external dependencies needed)
    // Includes programming-friendly monospace and general purpose fonts
    const fontFamilies = [
        // Monospace fonts (best for code/TTS)
        { label: "Monospace (System)", value: "monospace" },
        { label: "Courier New", value: "Courier New, monospace" },
        { label: "Courier", value: "Courier, monospace" },
        { label: "Lucida Console", value: "Lucida Console, monospace" },
        { label: "Lucida Typewriter", value: "Lucida Typewriter, monospace" },
        { label: "Liberation Mono", value: "Liberation Mono, monospace" },
        // Serif fonts
        { label: "Georgia", value: "Georgia, serif" },
        { label: "Times New Roman", value: "Times New Roman, serif" },
        { label: "Garamond", value: "Garamond, serif" },
        { label: "Palatino", value: "Palatino Linotype, serif" },
        // Sans-serif fonts
        { label: "Arial", value: "Arial, sans-serif" },
        { label: "Helvetica", value: "Helvetica, sans-serif" },
        { label: "Verdana", value: "Verdana, sans-serif" },
        { label: "Trebuchet MS", value: "Trebuchet MS, sans-serif" },
        { label: "Impact", value: "Impact, sans-serif" },
        // Decorative
        { label: "Comic Sans", value: "Comic Sans MS, cursive" }
    ];

    fontFamilies.forEach(font => {
        const option = document.createElement("option");
        option.value = font.value;
        option.textContent = font.label;
        fontFamilySelect.appendChild(option);
    });

    // Font size control
    const fontSizeLabel = document.createElement("div");
    fontSizeLabel.textContent = "Size";
    fontSizeLabel.className = "string-multiline-tag-editor-toolbar-label";
    fontSizeLabel.style.minWidth = "35px";

    const fontSizeInput = document.createElement("input");
    fontSizeInput.type = "number";
    fontSizeInput.min = "2";
    fontSizeInput.max = "120";
    fontSizeInput.value = state.fontSize;
    fontSizeInput.style.padding = "4px 6px";
    fontSizeInput.style.fontSize = "10px";
    fontSizeInput.className = "string-multiline-tag-editor-toolbar-input";
    fontSizeInput.style.width = "50px";

    // Assemble font box
    fontBox.appendChild(fontFamilyLabel);
    fontBox.appendChild(fontFamilySelect);
    fontBox.appendChild(fontSizeLabel);
    fontBox.appendChild(fontSizeInput);

    // Set initial font family selection
    fontFamilySelect.value = state.fontFamily;

    const topActions = document.createElement("div");
    topActions.className = "string-multiline-tag-editor-top-actions";

    // Create floating invisible divider on top of everything for resizing
    resizeDivider = document.createElement("div");
    resizeDivider.style.position = "absolute";
    resizeDivider.style.top = "56px";
    resizeDivider.style.width = "6px"; // Invisible grabable area (3px left, 3px right of border)
    resizeDivider.style.bottom = "0";
    resizeDivider.style.height = "auto";
    resizeDivider.style.cursor = "col-resize";
    resizeDivider.style.zIndex = "900"; // Stays above content but below the collapse tab
    resizeDivider.style.userSelect = "none";
    resizeDivider.style.background = "transparent"; // Invisible
    editorContainer.appendChild(resizeDivider);

    sidebarToggle = document.createElement("button");
    sidebarToggle.type = "button";
    sidebarToggle.className = "string-multiline-tag-editor-sidebar-toggle";
    sidebarToggle.addEventListener("click", () => {
        setSidebarExpanded(!state.sidebarExpanded);
    });

    editorSurface.appendChild(editor);
    editorSurface.appendChild(editorScrollbar);
    textareaWrapper.appendChild(editorStatusBar);
    textareaWrapper.appendChild(findReplaceBar);
    textareaWrapper.appendChild(editorSurface);
    shellBody.appendChild(sidebar);
    shellBody.appendChild(textareaWrapper);
    contentStage.appendChild(shellBody);
    contentStage.appendChild(auxiliaryView);
    editorContainer.appendChild(topBar);
    editorContainer.appendChild(contentStage);
    editorContainer.appendChild(sidebarToggle);
    syncSidebarLayout({ persist: false });

    // Initial highlight
    updateHighlights();

    // Helper to set editor text (updates display and state)
    const setEditorText = (newText) => {
        editor.textContent = newText;
        state.text = newText;
        updateHighlights();
    };

    // Use a unique type: Vue Nodes treats "customtext" as a native textarea,
    // which bypasses this DOM editor and displays its stale/default value.
    const widget = node.addDOMWidget("text", "tts_tag_editor", editorContainer, {
        getValue() {
            return getPlainText();
        },
        setValue(v) {
            // Skip loading if we've already processed the workflow value via onConfigure
            if (isConfigured && hasSetInitialValue) {
                return;
            }

            // Load localStorage for this specific node only when setValue is called
            // This ensures we don't mix up data between different node instances
            if (state.text === defaultText && !hasSetInitialValue) {
                // State hasn't been customized yet - try loading from localStorage
                const savedState = EditorState.loadFromLocalStorage(storageKey);
                if (savedState.text && savedState.text !== defaultText) {
                    Object.assign(state, savedState);
                }
            }

            // Priority order:
            // 1. If localStorage has custom data (not default) → use it (persistent edits)
            // 2. If workflow has custom data (not default) → use it (shared workflow)
            // 3. Otherwise use workflow value or default
            if (state.text && state.text !== defaultText && !hasSetInitialValue) {
                // localStorage has custom data - keep it (same session, persistent edits)
                setEditorText(state.text);
                hasSetInitialValue = true;
            } else if (v && v !== defaultText && !hasSetInitialValue) {
                // Workflow has custom data - use it (first load of shared workflow)
                setEditorText(v);
                state.text = v;
                hasSetInitialValue = true;
            } else if (!hasSetInitialValue) {
                // Both are default or empty - use workflow value or default
                const textToUse = v || defaultText;
                setEditorText(textToUse);
                state.text = textToUse;
                hasSetInitialValue = true;
            }
        }
    });

    widget.inputEl = editor;
    widget.options.minNodeSize = [900, 600];
    widget.options.maxWidth = 1400;

    // Ensure widget value is properly loaded from workflow
    // ComfyUI loads widget values, but we need to handle them properly
    const originalSetValue = widget.setValue.bind(widget);
    widget.setValue = function(v) {
        originalSetValue(v);
        if (v !== undefined) {
            widget.value = v;
        }
        syncTagSelections();
    };

    // Hook into node's onConfigure to load workflow values
    // This is called after node creation with the workflow data
    const originalOnConfigure = node.onConfigure?.bind(node) || (() => {});
    node.onConfigure = function(info) {
        onConfigureCallCount++;
        const result = originalOnConfigure(info);

        if (info?.properties?.ttsTagEditorInlineEngine) {
            node.properties.ttsTagEditorInlineEngine = info.properties.ttsTagEditorInlineEngine;
            state.activeInlineTagEngine = info.properties.ttsTagEditorInlineEngine;
        }
        if (info?.properties?.ttsTagEditorSegmentEngine !== undefined) {
            node.properties.ttsTagEditorSegmentEngine = info.properties.ttsTagEditorSegmentEngine;
            state.activeSegmentTagEngine = info.properties.ttsTagEditorSegmentEngine;
        }

        // Load workflow value when onConfigure is called (user opened a file)
        if (info && Array.isArray(info.widgets_values) && info.widgets_values[0]) {
            const workflowValue = info.widgets_values[0];

            // Try to load full state from localStorage first (includes history)
            const savedState = EditorState.loadFromLocalStorage(storageKey);
            if (savedState && savedState.text && savedState.history && savedState.history.length > 0) {
                // Preserve local text/history on same-workflow reloads.
                Object.assign(state, savedState);

                const savedWorkflowValue = savedState.lastWorkflowValue || "";
                const workflowChanged = !!savedWorkflowValue && workflowValue !== savedWorkflowValue;

                if (workflowChanged) {
                    state.text = workflowValue;
                    state.history = [{ text: workflowValue, caretPos: 0 }];
                    state.historyIndex = 0;
                }

                state.lastWorkflowValue = workflowValue;
            } else {
                // No localStorage or no history - just use workflow value
                state.text = workflowValue;
                state.history = [{text: workflowValue, caretPos: 0}];
                state.historyIndex = 0;
                state.lastWorkflowValue = workflowValue;
            }

            syncTagSelections();
            setEditorText(state.text);
            widget.value = state.text;
            historyStatus.textContent = state.getHistoryStatus();
            isConfigured = true; // Mark that we've configured from workflow
            hasSetInitialValue = true; // Mark that we've set the initial value from workflow
        } else {
            syncTagSelections();
        }

        return result;
    };

    const originalOnSerialize = node.onSerialize?.bind(node);
    node.onSerialize = function(info) {
        if (originalOnSerialize) {
            originalOnSerialize(info);
        }
        const serialized = info || {};
        serialized.properties = serialized.properties || {};
        serialized.properties.ttsTagEditorInlineEngine = state.activeInlineTagEngine || node.properties?.ttsTagEditorInlineEngine || "step_audio_editx";
        serialized.properties.ttsTagEditorSegmentEngine = state.activeSegmentTagEngine ?? "";
        if (this.widgets && this.widgets.length > 0) {
            serialized.widgets_values = this.widgets.map((w) => w.value);
        }
    };

    // Set initial node size on creation
    setTimeout(() => {
        node.setSize([900, 600]);
    }, 0);

    // ==================== SIDEBAR CONTROLS ====================

    // Build sidebar sections using extracted modules
    const historyData = buildHistorySection(state, storageKey);
    const { historySection, undoBtn, redoBtn, historyStatus } = historyData;
    historySection.classList.add("string-multiline-tag-editor-history");

    const charData = buildCharacterSection(state, storageKey, () => {
        openCharacterAliasManager({
            onUpdated: () => charData.refreshCharacters(),
        });
    });
    const { charSection, charSelect, charInput, addCharBtn } = charData;
    charSection.classList.add("string-multiline-tag-editor-panel-section");

    const langData = buildLanguageSection(state, storageKey);
    const { langSection, langSelect, addLangBtn } = langData;
    langSection.classList.add("string-multiline-tag-editor-panel-section");

    // Parameter controls - dynamic parameter selector
    // Build parameter section
    const generation = Object.fromEntries(Object.values(numericEngines).map(({ label, parameters }) => [
        label, parameters.filter(parameter => parameter.group === "Generation"),
    ]));
    const paramData = buildParameterSection(state, storageKey, getPlainText, setEditorText, getCaretPos, setCaretPos, widget, historyStatus, editor,
        generation);
    const { paramSection, paramTypeSelect, paramInputWrapper, addParamBtn, createParamInput, getCurrentParamInput, setCurrentParamInput } = paramData;
    let currentParamInput = paramData.getCurrentParamInput();
    paramSection.classList.add("string-multiline-tag-editor-panel-section");

    // Preset controls
    // Build preset section
    const presetData = buildPresetSection(state, storageKey);
    const { presetSection, presetButtons, presetTitles, updatePresetGlows } = presetData;
    presetSection.classList.add("string-multiline-tag-editor-panel-section");

    // Validation controls
    // Build validation section
    const validData = buildValidationSection();
    const { validSection, formatBtn, validateBtn } = validData;
    validSection.classList.add("string-multiline-tag-editor-validation");
    formatBtn.classList.add("string-multiline-tag-editor-footer-btn");
    validateBtn.classList.add("string-multiline-tag-editor-footer-btn", "is-primary");

    const { inline, segment, tagControls } = buildTagEngineSections(state, storageKey, numericEngines, updateRangeFill);
    inline.container.classList.add("string-multiline-tag-editor-inline-section");
    segment.container.classList.add("string-multiline-tag-editor-inline-section");
    const { tabHeaders, characterContent, parameterContent, inlineEditContent, switchTab } = buildTabSystem(state, storageKey, () => {
        sidebarScrollContent.scrollTop = 0;
        requestAnimationFrame(updateSidebarScrollbar);
    });

    const syncEnginePanels = () => {
        inline.select.value ||= "step_audio_editx";
        segment.select.value ||= "";
        node.properties.ttsTagEditorInlineEngine = state.activeInlineTagEngine = inline.select.value;
        node.properties.ttsTagEditorSegmentEngine = state.activeSegmentTagEngine = segment.select.value;
        inline.update();
        segment.update();
    };
    syncTagSelections = () => {
        const inlineEngine = state.activeInlineTagEngine || node.properties.ttsTagEditorInlineEngine;
        const segmentEngine = state.activeSegmentTagEngine ?? node.properties.ttsTagEditorSegmentEngine;
        // Older workflows stored steering panel selections in the inline engine field.
        const legacySteering = inlineEngine && [...segment.select.options].some(option => option.value === inlineEngine);
        segment.select.value = segmentEngine || (legacySteering ? inlineEngine : "");
        inline.select.value = legacySteering ? "step_audio_editx" : inlineEngine;
        syncEnginePanels();
        switchTab(legacySteering && !segmentEngine ? "parameters" : state.activeTab);
    };
    for (const select of [inline.select, segment.select]) {
        select.addEventListener("change", () => {
            syncEnginePanels();
            state.saveToLocalStorage(storageKey);
            requestAnimationFrame(updateSidebarScrollbar);
        });
    }
    segment.select.addEventListener("change", updateHighlights);
    syncTagSelections();

    characterContent.append(charSection, langSection, presetSection);
    parameterContent.append(paramSection, segment.container);
    inlineEditContent.appendChild(inline.container);

    // Assemble header and shell
    topActions.appendChild(formatBtn);
    topActions.appendChild(validateBtn);
    topBar.appendChild(topActions);
    topBar.appendChild(fontBox);
    topBar.appendChild(historySection);

    const sidebarHeader = document.createElement("div");
    sidebarHeader.className = "string-multiline-tag-editor-sidebar-header";
    sidebarHeader.appendChild(tabHeaders);

    // Assemble sidebar
    sidebar.appendChild(sidebarHeader);
    sidebarScrollContent.append(characterContent, parameterContent, inlineEditContent);
    sidebar.appendChild(sidebarScrollContent);
    sidebar.appendChild(sidebarScrollbar);

    // ==================== ATTACH EVENT HANDLERS ====================
    // Consolidates all addEventListener calls into a single module function
    timingDragController = new SRTTimingDragController({
        rootElement: editorContainer,
        editor,
        getPlainText,
        setEditorText,
        getCaretPos,
        setCaretPos,
        state,
        storageKey,
        widget,
        historyStatus,
        showNotification
    });

    cueEditController = new SRTCueEditController({
        editor,
        getPlainText,
        setEditorText,
        getCaretPos,
        setCaretPos,
        state,
        storageKey,
        widget,
        historyStatus,
        showNotification
    });

    const editorEventApi = attachAllEventHandlers(
        editor, state, widget, storageKey, getPlainText, setEditorText, getCaretPos, setCaretPos, getSelectionRange,
        undoBtn, redoBtn, historyStatus, charSelect, charInput, addCharBtn, langSelect, addLangBtn,
        paramTypeSelect, paramInputWrapper, addParamBtn, presetButtons, presetTitles, updatePresetGlows,
        formatBtn, validateBtn, fontFamilySelect, fontSizeInput, null, setFontSize, setFontFamily,
        showNotification, resizeDivider, sidebar, setSidebarWidth, setUIScale, setSidebarResizeActive,
        tagControls,
        openFindReplace, focusNextFindMatch, focusPreviousFindMatch
    );

    const openEmotionPopupForRange = (start, end, tag = null, options = {}) => {
        const transaction = editorEventApi.beginExternalTransaction();
        const textWithReplacement = (replacement) => (
            transaction.originalText.slice(0, start) + replacement + transaction.originalText.slice(end)
        );
        openIndexTTSEmotionEditor({
            tag,
            ...options,
            onApply: (replacement) => {
                editorEventApi.commitExternalTransaction(
                    transaction,
                    textWithReplacement(replacement),
                    start + replacement.length
                );
            },
            onPreview: (replacement) => {
                editorEventApi.previewExternalTransaction(
                    transaction,
                    textWithReplacement(replacement),
                    start + replacement.length
                );
            },
            onCommit: (replacement) => {
                editorEventApi.commitExternalTransaction(
                    transaction,
                    textWithReplacement(replacement),
                    start + replacement.length
                );
            },
            onCancel: () => editorEventApi.cancelExternalTransaction(transaction),
        });
    };

    const findVectorComponent = (tag, offset = null, onlyProfile = null) => {
        let start = 1;
        for (const part of tag.slice(1, -1).split("|")) {
            const colon = part.indexOf(":");
            const end = start + part.length;
            const profile = colon >= 0 && vectors.get(part.slice(0, colon).trim().toLowerCase());
            if (profile && (!onlyProfile || profile === onlyProfile)
                && (offset === null || (offset >= start && offset <= end))) {
                return { start, end, profile, raw: part.slice(colon + 1).trim() };
            }
            start = end + 1;
        }
        return null;
    };

    const openVectorAt = (match, component, anchorRect) => {
        const transaction = editorEventApi.beginExternalTransaction();
        const start = match.start + component.start;
        const end = match.start + component.end;
        const apply = (tag, commit) => {
            const value = tag.slice(1, -1);
            const text = transaction.originalText.slice(0, start) + value + transaction.originalText.slice(end);
            const update = commit ? editorEventApi.commitExternalTransaction : editorEventApi.previewExternalTransaction;
            update(transaction, text, start + value.length);
        };
        openEmotionVectorEditor({
            vectorProfile: component.profile, tag: component.raw, anchorRect,
            onPreview: tag => apply(tag, false), onCommit: tag => apply(tag, true),
            onCancel: () => editorEventApi.cancelExternalTransaction(transaction),
        });
    };

    for (const [key, { addVectorBtn }] of Object.entries(tagControls.numeric)) {
        if (!addVectorBtn) continue;
        const vector = numericEngines[key].vector;
        addVectorBtn.addEventListener("click", () => {
            const target = editorEventApi.captureParameterTagTarget();
            let existing = null;
            TagUtilities.modifyTagContent(target.text, target.position, content => {
                existing = findVectorComponent(`[${content}]`, null, vector);
                return content;
            });
            openEmotionVectorEditor({
                vectorProfile: vector, tag: existing?.raw,
                onApply: tag => editorEventApi.insertParameterTag({ tag: vector.tag, aliases: [], vector: true },
                    tag.slice(tag.indexOf(":") + 1, -1), target),
            });
        });
    }

    const emotionTagAtCaret = () => {
        const text = getPlainText();
        const position = getCaretPos();
        const start = text.lastIndexOf("[", position);
        const end = text.indexOf("]", position);
        if (start < 0 || end < start) return null;
        if (text.slice(start, position).includes("]") || text.slice(position, end).includes("[")) return null;
        const tag = text.slice(start, end + 1);
        return { text, position, start, end: end + 1, tag };
    };

    const isIndexVectorTag = tag => {
        if (!parseVectorTag(tag)) return false;
        const numeric = numericEngines[segment.select.value];
        return !numeric || !findNumericTagParameter(numeric.parameters, tag.slice(1, tag.indexOf(":")));
    };

    const getSelectOptions = select => [...(select?.options || [])]
        .filter(option => option.value)
        .map(option => ({ value: option.value, label: option.textContent || option.value }));

    const openTagSwap = async (match, anchorRect, holdPointerId = null) => {
        const previousUserSelect = editor.style.userSelect;
        let holdSelectionLocked = false;
        const releaseHoldSelection = () => {
            if (!holdSelectionLocked) return;
            holdSelectionLocked = false;
            editor.style.userSelect = previousUserSelect;
        };
        try {
            if (holdPointerId !== null) {
                const activationCaret = getCaretPos();
                setCaretPos(activationCaret);
                editor.style.userSelect = "none";
                holdSelectionLocked = true;
            }
            const { openTagSwapPopup } = await import("./tag_swap_popup.js");
            const transaction = editorEventApi.beginExternalTransaction();
            const engine = match.tag.startsWith("[") ? (segment.select.value || inline.select.value) : inline.select.value;
            const popup = openTagSwapPopup({
                tag: match.tag,
                cursorOffset: match.position - match.start,
                anchorRect,
                characterOptions: getSelectOptions(charSelect),
                languageOptions: getSelectOptions(langSelect),
                engine,
                numericParameters: numericEngines[engine]?.parameters,
                holdPointerId,
                onGestureEnd: releaseHoldSelection,
                onSelect: replacement => {
                    const finalText = transaction.originalText.slice(0, match.start) + replacement + transaction.originalText.slice(match.end);
                    editorEventApi.commitExternalTransaction(transaction, finalText, match.start + replacement.length);
                },
            });
            if (!popup) releaseHoldSelection();
        } catch (error) {
            releaseHoldSelection();
            console.error("TTS tag quick-swap failed to load:", error);
        }
    };

    const angleTagAtCaret = () => {
        const text = getPlainText();
        const position = getCaretPos();
        const start = text.lastIndexOf("<", position);
        const end = text.indexOf(">", position);
        if (start < 0 || end < start) return null;
        if (text.slice(start, position).includes(">") || text.slice(position, end).includes("<")) return null;
        return { text, position, start, end: end + 1, tag: text.slice(start, end + 1) };
    };

    const isQuotedEmotionTextTag = tag => /^\[emotion:["'][\s\S]*["']\]$/i.test(tag);

    tagControls.indexTTS.managePresetsBtn.addEventListener("click", () => {
        const position = getCaretPos();
        openEmotionPopupForRange(position, position, null, { showPresets: true });
    });

    let suppressTagSwapClick = false;
    const tagSwapClickIsSuppressed = () => {
        if (!suppressTagSwapClick) return false;
        setTimeout(() => { suppressTagSwapClick = false; }, 0);
        return true;
    };

    editor.addEventListener("click", (event) => {
        if (tagSwapClickIsSuppressed()) return;
        const match = emotionTagAtCaret();
        if (!match) return;

        const target = event.target instanceof Element ? event.target : null;
        const targetText = target?.textContent?.trim();
        const anchorRect = target && target !== editor && targetText === match.tag
            ? target.getBoundingClientRect()
            : { left: event.clientX, right: event.clientX, top: event.clientY, bottom: event.clientY };

        const vector = findVectorComponent(match.tag, match.position - match.start);
        if (vector) {
            openVectorAt(match, vector, anchorRect);
            return;
        }
        if (isIndexVectorTag(match.tag)) {
            openEmotionPopupForRange(match.start, match.end, match.tag, {
                anchorRect,
                showPresets: false
            });
            return;
        }

        if (isQuotedEmotionTextTag(match.tag)) return;

        const presetMatch = match.tag.match(/^\[emotion:([A-Za-z0-9_-]+)\]$/i);
        if (presetMatch) {
            openIndexTTSEmotionPresetPicker({
                presetName: presetMatch[1],
                anchorRect,
                onSelect: presetName => {
                    const transaction = editorEventApi.beginExternalTransaction();
                    const replacement = `[emotion:${presetName}]`;
                    const finalText = transaction.originalText.slice(0, match.start) + replacement + transaction.originalText.slice(match.end);
                    editorEventApi.commitExternalTransaction(transaction, finalText, match.start + replacement.length);
                }
            });
            return;
        }

        openTagSwap(match, anchorRect);
    });

    editor.addEventListener("click", event => {
        if (tagSwapClickIsSuppressed()) return;
        const match = angleTagAtCaret();
        if (!match) return;
        openTagSwap(match, { left: event.clientX, right: event.clientX, top: event.clientY, bottom: event.clientY });
    });

    let tagSwapHoldTimer = null;
    let tagSwapHoldCleanup = null;
    editor.addEventListener("pointerdown", event => {
        if (event.button !== 0) return;
        const pointerId = event.pointerId;
        const originX = event.clientX;
        const originY = event.clientY;
        const anchorRect = { left: event.clientX, right: event.clientX, top: event.clientY, bottom: event.clientY };
        const cleanup = () => {
            if (tagSwapHoldTimer !== null) clearTimeout(tagSwapHoldTimer);
            tagSwapHoldTimer = null;
            window.removeEventListener("pointermove", cancelForTextSelection, true);
            window.removeEventListener("pointerup", cleanup, true);
            window.removeEventListener("pointercancel", cleanup, true);
            if (tagSwapHoldCleanup === cleanup) tagSwapHoldCleanup = null;
        };
        const cancelForTextSelection = moveEvent => {
            if (moveEvent.pointerId !== pointerId) return;
            if (Math.hypot(moveEvent.clientX - originX, moveEvent.clientY - originY) > 6) cleanup();
        };
        tagSwapHoldCleanup?.();
        tagSwapHoldCleanup = cleanup;
        window.addEventListener("pointermove", cancelForTextSelection, true);
        window.addEventListener("pointerup", cleanup, true);
        window.addEventListener("pointercancel", cleanup, true);
        tagSwapHoldTimer = setTimeout(() => {
            tagSwapHoldTimer = null;
            const bracket = emotionTagAtCaret();
            const angle = angleTagAtCaret();
            const match = bracket || angle;
            if (!match || (bracket && (isIndexVectorTag(match.tag) || isEmotionTextTag(match.tag)
                || findVectorComponent(match.tag, match.position - match.start)))) {
                cleanup();
                return;
            }
            window.removeEventListener("pointermove", cancelForTextSelection, true);
            setCaretPos(getCaretPos());
            suppressTagSwapClick = true;
            openTagSwap(match, anchorRect, pointerId);
        }, 180);
    });

    editor.addEventListener("dblclick", () => {
        const match = emotionTagAtCaret();
        if (match && isEmotionTextTag(match.tag) && !isQuotedEmotionTextTag(match.tag)) {
            openEmotionPopupForRange(match.start, match.end, match.tag, { showPresets: true });
        }
    });

    const stopFindBarShortcutLeak = (event) => {
        event.stopPropagation();
        if ((event.ctrlKey || event.metaKey) && (event.key === "f" || event.key === "F" || event.key === "h" || event.key === "H")) {
            event.preventDefault();
        }
    };

    [findInput, replaceInput].forEach((input) => {
        input.addEventListener("keydown", (event) => {
            stopFindBarShortcutLeak(event);

            if (event.key === "Escape") {
                event.preventDefault();
                closeFindReplace();
                return;
            }

            if (event.key === "Enter") {
                event.preventDefault();
                if (input === replaceInput && !event.shiftKey) {
                    replaceCurrentFindMatch();
                    return;
                }

                if (event.shiftKey) {
                    focusPreviousFindMatch();
                } else {
                    focusNextFindMatch();
                }
            }
        }, true);

        input.addEventListener("input", () => {
            syncFindReplaceResults();
        });
    });

    findInput.addEventListener("focus", () => {
        state.findReplaceMode = "find";
        state.saveToLocalStorage(storageKey);
    });

    replaceInput.addEventListener("focus", () => {
        state.findReplaceMode = "replace";
        state.saveToLocalStorage(storageKey);
    });

    closeFindBtn.addEventListener("click", closeFindReplace);
    findChipBtn.addEventListener("click", () => openFindReplace("find"));
    prevMatchBtn.addEventListener("click", focusPreviousFindMatch);
    nextMatchBtn.addEventListener("click", focusNextFindMatch);
    replaceBtn.addEventListener("click", replaceCurrentFindMatch);
    replaceAllBtn.addEventListener("click", replaceAllFindMatches);

    const toggleFindOption = (key) => {
        state[key] = !state[key];
        state.saveToLocalStorage(storageKey);
        syncFindReplaceResults();
    };

    matchCaseBtn.addEventListener("click", () => toggleFindOption("findMatchCase"));
    wholeWordBtn.addEventListener("click", () => toggleFindOption("findWholeWord"));
    regexBtn.addEventListener("click", () => toggleFindOption("findRegex"));
    selectionOnlyBtn.addEventListener("click", () => toggleFindOption("findSelectionOnly"));

    syncFindReplaceResults();

    const summarizeText = (text, maxLength = 180) => {
        const compact = (text || "").replace(/\s+/g, " ").trim();
        if (!compact) {
            return "Empty";
        }
        return compact.length > maxLength ? `${compact.slice(0, maxLength)}...` : compact;
    };

    const renderAuxiliaryEmptyState = (title, description) => {
        const emptyState = document.createElement("div");
        emptyState.className = "string-multiline-tag-editor-empty-state";

        const emptyTitle = document.createElement("strong");
        emptyTitle.textContent = title;

        const emptyDescription = document.createElement("span");
        emptyDescription.textContent = description;

        emptyState.appendChild(emptyTitle);
        emptyState.appendChild(emptyDescription);
        auxiliaryContent.replaceChildren(emptyState);
    };

    const restoreHistoryEntryAt = (entryIndex) => {
        const entry = state.history[entryIndex];
        if (!entry) {
            return;
        }

        state.historyIndex = entryIndex;
        setEditorText(entry.text);
        state.saveToLocalStorage(storageKey);
        widget.callback?.(widget.value);
        historyStatus.textContent = state.getHistoryStatus();

        setTimeout(() => {
            setCaretPos(entry.caretPos || 0);
            editor.focus();
        }, 0);
    };

    const insertSnippetAtCursor = (snippet, label = "Snippet") => {
        const text = getPlainText();
        const currentCaretPos = getCaretPos();
        const before = text.substring(0, currentCaretPos);
        const after = text.substring(currentCaretPos);
        const prefix = before && !/[\s\n]$/.test(before) ? "\n" : "";
        const suffix = after && !/^[\s\n]/.test(after) ? "\n" : "";
        const newText = `${before}${prefix}${snippet}${suffix}${after}`;
        const newCaretPos = before.length + prefix.length + snippet.length;

        setEditorText(newText);
        setTimeout(() => {
            setCaretPos(newCaretPos);
            state.addToHistory(newText, newCaretPos);
            state.saveToLocalStorage(storageKey);
            editor.focus();
        }, 0);
        widget.callback?.(widget.value);
        historyStatus.textContent = state.getHistoryStatus();
        showNotification(`✅ ${label} inserted`);
    };

    const renderHistoryView = () => {
        auxiliaryTitle.textContent = "History";
        auxiliaryDescription.textContent = "Restore previous snapshots from the editor timeline.";

        const historyLayout = document.createElement("div");
        historyLayout.className = "string-multiline-tag-editor-aux-list";

        const historyToolbar = document.createElement("div");
        historyToolbar.className = "string-multiline-tag-editor-aux-toolbar";

        const clearHistoryBtn = document.createElement("button");
        clearHistoryBtn.className = "string-multiline-tag-editor-aux-btn";
        clearHistoryBtn.textContent = "Clear History";
        clearHistoryBtn.addEventListener("click", () => {
            const currentText = getPlainText();
            const currentCaretPos = getCaretPos();
            state.history = [{ text: currentText, caretPos: currentCaretPos }];
            state.historyIndex = 0;
            state.saveToLocalStorage(storageKey);
            historyStatus.textContent = state.getHistoryStatus();
            showNotification("✅ History cleared");
            renderHistoryView();
        });

        historyToolbar.appendChild(clearHistoryBtn);
        historyLayout.appendChild(historyToolbar);

        if (!state.history.length) {
            const emptyState = document.createElement("div");
            emptyState.className = "string-multiline-tag-editor-empty-state";
            const emptyTitle = document.createElement("strong");
            emptyTitle.textContent = "No history yet";
            const emptyDescription = document.createElement("span");
            emptyDescription.textContent = "Start editing text and snapshots will show up here.";
            emptyState.appendChild(emptyTitle);
            emptyState.appendChild(emptyDescription);
            historyLayout.appendChild(emptyState);
            auxiliaryContent.replaceChildren(historyLayout);
            return;
        }

        const historyList = document.createElement("div");
        historyList.className = "string-multiline-tag-editor-aux-list";

        for (let index = state.history.length - 1; index >= 0; index--) {
            const entry = state.history[index];
            const card = document.createElement("div");
            card.className = "string-multiline-tag-editor-aux-card";
            if (index === state.historyIndex) {
                card.classList.add("is-active");
            }

            const cardTop = document.createElement("div");
            cardTop.className = "string-multiline-tag-editor-aux-card-top";

            const title = document.createElement("div");
            title.className = "string-multiline-tag-editor-aux-card-title";
            title.textContent = `Step ${index + 1}`;

            const meta = document.createElement("div");
            meta.className = "string-multiline-tag-editor-aux-card-meta";
            meta.textContent = index === state.historyIndex ? "Current" : `${entry.text.length} chars`;

            cardTop.appendChild(title);
            cardTop.appendChild(meta);

            const preview = document.createElement("pre");
            preview.className = "string-multiline-tag-editor-aux-preview";
            preview.textContent = summarizeText(entry.text, 240);

            const actions = document.createElement("div");
            actions.className = "string-multiline-tag-editor-aux-actions";

            const restoreBtn = document.createElement("button");
            restoreBtn.className = "string-multiline-tag-editor-aux-btn is-primary";
            restoreBtn.textContent = "Restore";
            restoreBtn.addEventListener("click", () => {
                restoreHistoryEntryAt(index);
                activateTopView("editor");
            });

            actions.appendChild(restoreBtn);
            card.appendChild(cardTop);
            card.appendChild(preview);
            card.appendChild(actions);
            historyList.appendChild(card);
        }

        historyLayout.appendChild(historyList);
        auxiliaryContent.replaceChildren(historyLayout);
    };

    const renderPresetsView = () => {
        auxiliaryTitle.textContent = "Presets";
        auxiliaryDescription.textContent = "Manage reusable quick slots for tags, characters, and selected snippets.";

        const presetGrid = document.createElement("div");
        presetGrid.className = "string-multiline-tag-editor-aux-grid";

        for (let i = 1; i <= 3; i++) {
            const presetKey = `preset_${i}`;
            const preset = state.presets[presetKey];
            const card = document.createElement("div");
            card.className = "string-multiline-tag-editor-aux-card";

            const cardTop = document.createElement("div");
            cardTop.className = "string-multiline-tag-editor-aux-card-top";

            const title = document.createElement("div");
            title.className = "string-multiline-tag-editor-aux-card-title";
            title.textContent = `P${i}`;

            const meta = document.createElement("div");
            meta.className = "string-multiline-tag-editor-aux-card-meta";
            meta.textContent = preset ? (preset.isComplexTag ? "Saved snippet" : "Character preset") : "Empty slot";

            cardTop.appendChild(title);
            cardTop.appendChild(meta);

            const preview = document.createElement("pre");
            preview.className = "string-multiline-tag-editor-aux-preview";
            preview.textContent = preset ? preset.tag : "No preset saved in this slot yet.";

            const note = document.createElement("div");
            note.className = "string-multiline-tag-editor-aux-note";
            if (preset?.parameters?.language) {
                note.textContent = `Language: ${preset.parameters.language.toUpperCase()}`;
            } else if (preset) {
                note.textContent = "Uses the saved tag/snippet exactly as stored.";
            } else {
                note.textContent = "Save current character settings or selected editor text.";
            }

            const actions = document.createElement("div");
            actions.className = "string-multiline-tag-editor-aux-actions";

            const saveBtn = document.createElement("button");
            saveBtn.className = "string-multiline-tag-editor-aux-btn";
            saveBtn.textContent = "Save";
            saveBtn.addEventListener("click", () => {
                presetButtons[presetKey]?.save?.click?.();
                setTimeout(() => renderPresetsView(), 0);
            });

            const loadBtn = document.createElement("button");
            loadBtn.className = "string-multiline-tag-editor-aux-btn is-primary";
            loadBtn.textContent = "Insert";
            loadBtn.addEventListener("click", () => {
                presetButtons[presetKey]?.load?.click?.();
                setTimeout(() => activateTopView("editor"), 0);
            });

            const deleteBtn = document.createElement("button");
            deleteBtn.className = "string-multiline-tag-editor-aux-btn";
            deleteBtn.textContent = "Delete";
            deleteBtn.addEventListener("click", () => {
                presetButtons[presetKey]?.del?.click?.();
                setTimeout(() => renderPresetsView(), 0);
            });

            actions.appendChild(saveBtn);
            actions.appendChild(loadBtn);
            actions.appendChild(deleteBtn);

            card.appendChild(cardTop);
            card.appendChild(preview);
            card.appendChild(note);
            card.appendChild(actions);
            presetGrid.appendChild(card);
        }

        auxiliaryContent.replaceChildren(presetGrid);
    };

    let activeLibraryGroupKey = "character-switching";

    const renderLibraryView = () => {
        auxiliaryTitle.textContent = "Library";
        auxiliaryDescription.textContent = "Consult the tag guides directly in the editor: character switching, per-segment parameters, inline edit workflow notes, and the SRT editing cheat sheet.";

        const libraryGroups = [
            {
                key: "character-switching",
                tabLabel: "Characters",
                title: "Character Switching Guide",
                intro: "Use square-bracket tags to swap speakers and optionally language without leaving the same text field.",
                rows: [
                    { syntax: "[Alice]", purpose: "Switch active speaker", notes: "Uses the named character for following text until another speaker tag appears." },
                    { syntax: "[en:Alice]", purpose: "Set language and speaker together", notes: "Useful when one segment needs a different language voice or pronunciation context." },
                    { syntax: "[pause:1s] [Alice|temperature:0.7]", purpose: "Insert silence", notes: "Keep pause as a separate tag before the character or parameter tag. Format fixes nested pause parts." }
                ],
                bullets: [
                    "Character names are case-insensitive and unknown characters fall back safely.",
                    "Language-aware switching uses `[lang:character]` and works alongside narrator text.",
                    "Voice files are matched from filenames, not folder names."
                ]
            },
            {
                key: "parameter-switching",
                tabLabel: "Parameters",
                title: "Parameter Switching Guide",
                intro: "Use bracket tags to set generation and steering parameters for one segment.",
                rows: [
                    { syntax: "[Alice|seed:42]", purpose: "Fix or vary randomness per segment", notes: "Keeps a stable seed for that section only." },
                    { syntax: "[Alice|temperature:0.7]", purpose: "Adjust expressive variation", notes: "Higher values are looser; lower values are more controlled." },
                    { syntax: "[en:Alice|seed:42|temperature:0.7]", purpose: "Combine language plus multiple overrides", notes: "Stack parameters with `|` after the speaker or language+speaker prefix." }
                ],
                bullets: [
                    "Order is flexible: `[seed:42|Alice]` and `[Alice|seed:42]` are both valid.",
                    "Supported parameters vary by engine, unsupported ones are ignored with warnings.",
                    "Useful aliases include `temp`, `cfg_weight`, `exag`, `topk`, and `topp`."
                ]
            },
            {
                key: "inline-tags",
                tabLabel: "Inline Tags",
                title: "Inline Tags Guide",
                intro: "This panel is engine-aware. Step Audio EditX uses post-process tags, while Higgs Audio v3, CosyVoice3, and OmniVoice use native generation tags.",
                rows: [
                    { syntax: "Step: <Laughter> / <Laughter:2>", purpose: "Post-process paralinguistic insertion", notes: "Step Audio EditX runs after TTS. Position matters because the sound is inserted where the tag appears." },
                    { syntax: "Step: <giggle> / <clears throat:2> / <Question-oh>", purpose: "Expanded paralinguistic sounds", notes: "These require the 2026-01-23 checkpoint. <clears_throat> is also accepted. The editor checks tag syntax but does not inspect the selected model checkpoint." },
                    { syntax: "Step: <emotion:happy> / <style:whisper> / <speed:faster>", purpose: "Whole-segment post-process controls", notes: "Use the Step mode in the inline panel when you want convenience editing without chaining a separate Audio Editor node." },
                    { syntax: "Step: <restore> / <restore:2> / <restore:1@2>", purpose: "Voice restoration after Step edits", notes: "Restore always runs last and can aim back at the original voice or at an earlier edit step." },
                    { syntax: "Higgs: <|emotion:amusement|>", purpose: "Native Higgs emotion control", notes: "Editor inserts canonical Higgs syntax. TTS Audio Suite also accepts alias input like <emotion:amusement>, but canonical output stays <|...|>." },
                    { syntax: "Higgs: <|style:whispering|> / <|prosody:pause|> / <|sfx:laughter|>", purpose: "Native Higgs style, timing, and SFX tags", notes: "These affect generation directly. Higgs does not use Step post-process tags in this panel." },
                    { syntax: "Cosy: <breath> / <laughter> / <cough>", purpose: "Native CosyVoice3 single tags", notes: "These are native generation tags, not Step Audio EditX tags." },
                    { syntax: "Cosy: <laughing>text</laughing> / <strong>text</strong>", purpose: "Native CosyVoice3 wrapper tags", notes: "If text is selected, the editor can wrap the selection with the chosen Cosy wrapper tag." },
                    { syntax: "Omni: <laughter> / <sigh> / <question-ei>", purpose: "Suite-default OmniVoice aliases", notes: "The editor inserts angle-tag aliases. The OmniVoice processor converts them internally to official native tags during generation." }
                ],
                bullets: [
                    "Pick the tag engine inside the Inline Tags panel instead of mixing syntaxes blindly.",
                    "The Step sound menu includes both checkpoint vocabularies. Choose Step-Audio-EditX-2026-01-23 in the engine node to use the expanded sounds; the 2025-11-28 checkpoint supports the original sounds.",
                    "Step Audio EditX tags are post-process controls. Higgs Audio v3, CosyVoice3, and OmniVoice tags are native generation controls.",
                    "Higgs editor insertion always uses canonical `<|...|>` syntax even though alias forms like `<emotion:amusement>` are accepted on input.",
                    "CosyVoice3 does not run Step Audio EditX post-processing here. Use native Cosy tags instead.",
                    "OmniVoice uses suite-default angle-tag aliases in the editor, then converts them internally to official native tags at generation time.",
                    "Use the separate Audio Editor node when you want full manual Step Audio EditX workflows across generated audio."
                ]
            },
            {
                key: "srt-editing",
                tabLabel: "SRT",
                title: "SRT Editing Guide",
                intro: "Use these subtitle-specific actions when the editor is showing SRT content and you need to retime, merge, or split cues directly inside the node.",
                rows: [
                    { syntax: "Drag start time", purpose: "Retiming cue start", notes: "Drag the left timestamp horizontally to move only the cue start." },
                    { syntax: "Drag end time", purpose: "Retiming cue end", notes: "Drag the right timestamp horizontally to move only the cue end." },
                    { syntax: "Drag -->", purpose: "Move whole cue", notes: "Drag the arrow segment to move the full subtitle without changing its duration." },
                    { syntax: "Shift + drag start/end", purpose: "Keep adjacent gap stable", notes: "Moves the neighboring cue boundary by the same delta so the existing gap remains intact." },
                    { syntax: "Alt + click cue number", purpose: "Merge with next cue", notes: "Keeps the current cue start, uses the next cue end, joins the text, and renumbers later cues." },
                    { syntax: "Alt + Shift + click cue number", purpose: "Merge with previous cue", notes: "Merges the selected cue backward into the previous one and keeps timing across the full combined span." },
                    { syntax: "Ctrl + Shift + Enter", purpose: "Split cue at caret", notes: "Splits subtitle text at the caret and estimates the new boundary time from the text proportion on both sides." }
                ],
                bullets: [
                    "Merge is useful when short subtitle chunks sound too abrupt and you want a larger TTS segment.",
                    "Split uses text proportion plus punctuation bias as a first-pass timing estimate, so review the result if the pacing is critical.",
                    "Cue numbers are now action targets for merge, while timing lines remain action targets for retiming.",
                    "For the full guide, see `docs/MULTILINE_TTS_TAG_EDITOR_GUIDE.md`."
                ]
            }
        ];

        const libraryLayout = document.createElement("div");
        libraryLayout.className = "string-multiline-tag-editor-library";
        const libraryTabs = document.createElement("div");
        libraryTabs.className = "string-multiline-tag-editor-library-tabs";
        const libraryPanel = document.createElement("div");
        libraryPanel.className = "string-multiline-tag-editor-library-panel";
        const libraryTabButtons = new Map();

        const renderLibraryGroup = (group) => {
            const section = document.createElement("section");
            section.className = "string-multiline-tag-editor-library-section";

            const title = document.createElement("h4");
            title.className = "string-multiline-tag-editor-library-title";
            title.textContent = group.title;

            const intro = document.createElement("p");
            intro.className = "string-multiline-tag-editor-library-intro";
            intro.textContent = group.intro;

            const bulletList = document.createElement("div");
            bulletList.className = "string-multiline-tag-editor-guide-list";
            group.bullets.forEach(text => {
                const bullet = document.createElement("div");
                bullet.className = "string-multiline-tag-editor-guide-item";
                bullet.textContent = text;
                bulletList.appendChild(bullet);
            });

            const table = document.createElement("div");
            table.className = "string-multiline-tag-editor-reference-table";

            const header = document.createElement("div");
            header.className = "string-multiline-tag-editor-reference-row is-header";
            ["Syntax", "Purpose", "Notes"].forEach(text => {
                const cell = document.createElement("div");
                cell.textContent = text;
                header.appendChild(cell);
            });
            table.appendChild(header);

            group.rows.forEach(row => {
                const rowEl = document.createElement("div");
                rowEl.className = "string-multiline-tag-editor-reference-row";

                const syntax = document.createElement("code");
                syntax.className = "string-multiline-tag-editor-reference-syntax";
                syntax.textContent = row.syntax;

                const purpose = document.createElement("div");
                purpose.textContent = row.purpose;

                const notes = document.createElement("div");
                notes.textContent = row.notes;

                rowEl.appendChild(syntax);
                rowEl.appendChild(purpose);
                rowEl.appendChild(notes);
                table.appendChild(rowEl);
            });

            section.appendChild(title);
            section.appendChild(intro);
            section.appendChild(bulletList);
            section.appendChild(table);
            libraryPanel.replaceChildren(section);
        };

        const activateLibraryGroup = (groupKey) => {
            const nextGroup = libraryGroups.find(group => group.key === groupKey) || libraryGroups[0];
            activeLibraryGroupKey = nextGroup.key;

            libraryTabButtons.forEach((button, key) => {
                button.classList.toggle("is-active", key === nextGroup.key);
            });

            renderLibraryGroup(nextGroup);
        };

        libraryGroups.forEach(group => {
            const tabButton = document.createElement("button");
            tabButton.type = "button";
            tabButton.className = "string-multiline-tag-editor-library-tab";
            tabButton.textContent = group.tabLabel;
            tabButton.addEventListener("click", () => {
                activateLibraryGroup(group.key);
            });
            libraryTabButtons.set(group.key, tabButton);
            libraryTabs.appendChild(tabButton);
        });

        libraryLayout.appendChild(libraryTabs);
        libraryLayout.appendChild(libraryPanel);

        const initialLibraryGroup = libraryGroups.some(group => group.key === activeLibraryGroupKey)
            ? activeLibraryGroupKey
            : libraryGroups[0].key;
        activateLibraryGroup(initialLibraryGroup);

        auxiliaryContent.replaceChildren(libraryLayout);
    };

    const activateTopView = (viewKey, { persist = true } = {}) => {
        topNavItems.forEach((item, key) => {
            item.classList.toggle("is-active", key === viewKey);
        });

        state.activeTopView = viewKey;
        if (persist) state.saveToLocalStorage(storageKey);

        const isEditorView = viewKey === "editor";
        shellBody.style.display = isEditorView ? "flex" : "none";
        auxiliaryView.style.display = isEditorView ? "none" : "flex";
        syncSidebarLayout({ persist: false });

        if (isEditorView) {
            if (state.sidebarExpanded) {
                requestAnimationFrame(updateSidebarScrollbar);
            }
            return;
        }

        if (viewKey === "history") {
            renderHistoryView();
        } else if (viewKey === "presets") {
            renderPresetsView();
        } else if (viewKey === "library") {
            renderLibraryView();
        }
    };

    topNavItems.forEach((item, key) => {
        item.addEventListener("click", () => activateTopView(key));
    });

    sidebar.querySelectorAll('input[type="range"]').forEach(input => {
        updateRangeFill(input);
        input.addEventListener("input", () => updateRangeFill(input));
    });

    // Store state when node is removed
    widget.onRemove = () => {
        stopEditorScrollbarDrag();
        timingDragController?.dispose();
        cueEditController?.dispose();
        state.saveToLocalStorage(storageKey);
    };

    // Initialize history display
    historyStatus.textContent = state.getHistoryStatus();
    activateTopView(state.activeTopView || "editor", { persist: false });

    editor.addEventListener("scroll", () => {
        updateEditorScrollbar();
    });
    sidebarScrollContent.addEventListener("scroll", updateSidebarScrollbar);

    if (typeof ResizeObserver !== "undefined") {
        const resizeObserver = new ResizeObserver(() => {
            updateEditorMetrics();
            updateSidebarScrollbar();
        });
        resizeObserver.observe(editorSurface);
        resizeObserver.observe(editor);
        resizeObserver.observe(sidebar);
        resizeObserver.observe(sidebarScrollContent);
    }

    requestAnimationFrame(updateSidebarScrollbar);
    requestAnimationFrame(updateEditorScrollbar);

    return widget;
}

// Register the widget
app.registerExtension({
    name: "StringMultilineTagEditor",
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name === "StringMultilineTagEditor") {
            // Override onNodeCreated to create our custom widget
            const originalOnNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                // Call original to set up the node
                if (originalOnNodeCreated) {
                    originalOnNodeCreated.call(this);
                }

                // Use the node lifecycle API so Vue Nodes also unregisters the
                // original widget from its widget store. Older frontends lack it.
                const originalTextWidget = this.widgets?.find((widget) => widget.name === "text");
                if (originalTextWidget) {
                    if (typeof this.removeWidget === "function") {
                        this.removeWidget(originalTextWidget);
                    } else {
                        this.widgets.splice(this.widgets.indexOf(originalTextWidget), 1);
                    }
                }

                // Create our custom widget (becomes the FIRST widget now)
                addStringMultilineTagEditorWidget(this, nodeData.input.required.text[1]);
            };
        }
    }
});
