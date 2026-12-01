import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_TYPE = "GigaAMASREngineNode";
const OPTION_NAMES = ["model_name", "backend", "device", "precision", "torch_precision"];
const refreshByNode = new WeakMap();

function setupModelStatus(node) {
    if (node.comfyClass !== NODE_TYPE || refreshByNode.has(node) || !node.addDOMWidget) return;
    const widgets = OPTION_NAMES.map((name) => node.widgets?.find((widget) => widget.name === name));
    if (widgets.some((widget) => !widget)) return;

    const status = document.createElement("span");
    status.setAttribute("role", "status");
    status.style.fontSize = "12px";
    status.style.padding = "2px 8px";
    status.style.color = "var(--fg-color)";
    node.addDOMWidget("gigaam_model_status", "div", status, { serialize: false });

    let requestId = 0;
    async function refresh() {
        const id = ++requestId;
        const query = new URLSearchParams(widgets.map(({ name, value }) => [name, value]));
        status.title = "";
        status.textContent = "Checking model weights…";
        try {
            const response = await api.fetchApi(`/tts-audio-suite/gigaam-model-status?${query}`);
            const result = await response.json();
            if (id !== requestId) return;
            if (!response.ok) {
                status.textContent = "Model status unavailable";
                status.title = result.error || "";
                return;
            }
            const label = result.installed ? "✓ Installed" : "Download on first use";
            const backend = result.backend === "pytorch" ? "PyTorch" : "ONNX";
            status.textContent = `${label} · ${backend} ${result.precision.toUpperCase()}`;
            if (query.get("backend") === "auto" && result.backend === "onnx") {
                status.title = "Shows ONNX weights for text transcription. Auto uses PyTorch for word timestamps.";
            }
        } catch {
            if (id === requestId) status.textContent = "Model status unavailable";
        }
    }

    for (const widget of widgets) {
        const callback = widget.callback;
        widget.callback = function (...args) {
            const result = callback?.apply(this, args);
            refresh();
            return result;
        };
    }
    refreshByNode.set(node, refresh);
    refresh();
}

app.registerExtension({
    name: "tts-audio-suite.gigaam.model-status",
    setup() {
        api.addEventListener("execution_success", () => {
            for (const node of app.graph?.findNodesByType(NODE_TYPE) ?? []) {
                refreshByNode.get(node)?.();
            }
        });
    },
    nodeCreated(node) {
        setupModelStatus(node);
    },
    loadedGraphNode(node) {
        setupModelStatus(node);
        refreshByNode.get(node)?.();
    },
});
