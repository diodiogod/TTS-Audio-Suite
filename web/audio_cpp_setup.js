import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { AUDIO_CPP_REPAIR_ID, checkManagerRepair, queueManagerRepair, restartThroughManager } from "./audio_cpp_manager.js";

const ENDPOINT = "/tts-audio-suite/audio-cpp-setup";
let openDialog;

async function setupRequest(value) {
    const response = await api.fetchApi(ENDPOINT, value === undefined ? undefined : {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(value),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Unable to read audio.cpp setup.");
    return data;
}

function element(tag, text) {
    const item = document.createElement(tag);
    if (text !== undefined) item.textContent = text;
    return item;
}

function notify(message) {
    app.extensionManager.toast.add({ severity: "error", summary: "Audio.cpp setup", detail: message, life: 15000 });
}

function confirmInDialog(dialog, message) {
    // ComfyUI's Vue confirmation is outside the native modal and becomes inert.
    // Keep this confirmation inside the active dialog, including keyboard focus.
    return new Promise((resolve) => {
        const section = element("section");
        section.style.cssText = "border-top:1px solid var(--border-color,#555);margin-top:16px;padding-top:12px";
        const question = element("p", message);
        const confirm = element("button", "Confirm");
        const cancel = element("button", "Cancel");
        cancel.style.marginLeft = "12px";
        const finish = (value) => { section.remove(); dialog.removeEventListener("close", cancelled); resolve(value); };
        const cancelled = () => finish(false);
        confirm.onclick = () => finish(true);
        cancel.onclick = cancelled;
        dialog.addEventListener("close", cancelled, { once: true });
        section.append(question, confirm, cancel); dialog.append(section); confirm.focus();
    });
}

export async function openAudioCppSetup() {
    if (openDialog) { openDialog.focus(); return; }
    try {
        let status = await setupRequest();
        const dialog = element("dialog");
        openDialog = dialog;
        dialog.style.cssText = "max-width:650px;width:85vw;max-height:85vh;overflow:auto;padding:24px;background:var(--comfy-menu-bg,#222);color:var(--input-text,#ddd);border:1px solid var(--border-color,#555);border-radius:8px";
        const heading = element("h2", "Audio.cpp setup");
        const description = element("p", "Optional one-time server setup. Manager performs the installation; model weights download separately when you use an engine.");
        const backendLabel = element("label", "Runtime: ");
        const backend = element("select");
        for (const [value, label] of [["auto", "Automatic"], ["cuda", "NVIDIA GPU (CUDA)"], ["cpu", "CPU"]]) {
            const option = element("option", label); option.value = value; backend.append(option);
        }
        backend.value = status.runtime_backend;
        backendLabel.append(backend);
        const summary = element("p");
        const message = element("p");
        message.setAttribute("role", "status");
        const preferenceLabel = element("label");
        const preference = element("input"); preference.type = "checkbox"; preference.checked = status.install_runtime;
        preferenceLabel.append(preference, document.createTextNode(" Keep this runtime prepared during Manager updates and repairs"));
        const install = element("button", "Install through Manager");
        const restart = element("button", "Restart ComfyUI"); restart.hidden = true;
        const close = element("button", "Close");
        const actions = element("div"); actions.style.cssText = "display:flex;gap:12px;margin-top:20px";
        actions.append(install, restart, close);
        const details = element("details");
        details.append(element("summary", "Advanced settings and cleanup"));
        const paths = element("pre"); paths.style.cssText = "white-space:pre-wrap;overflow-wrap:anywhere";
        paths.textContent = `Settings file:\n${status.settings_file}\n\nRuntime folder:\n${status.runtime_folder}\n\nCustom executable/server connections are configured in this machine-local settings file, outside workflows. To remove an unused runtime, disable preparation, close ComfyUI, then delete its runtime folder. Existing model weights are separate.`;
        details.append(paths);
        const refreshSummary = () => {
            const selected = backend.value === "auto" ? status.recommended_backend : backend.value;
            const bytes = status.profiles[selected].download_bytes;
            summary.textContent = `audio.cpp ${status.release} · ${selected.toUpperCase()} · download up to ${(bytes / 1e6).toFixed(0)} MB. Verified installed files are reused.`;
            message.textContent = status.profiles[selected].ready ? "Runtime is installed. Repair verifies or restores the selected runtime." : "Runtime needs setup. Click Install through Manager, then restart when requested.";
            if (!status.supported) message.textContent = "Automatic runtime installation currently supports Windows only. Advanced users can configure an existing executable or external server.";
            install.disabled = !status.supported;
        };
        backend.onchange = refreshSummary;
        preference.onchange = async () => {
            preference.disabled = true;
            try {
                status = await setupRequest({ install_runtime: preference.checked, runtime_backend: backend.value });
                message.textContent = preference.checked ? "Enabled for future Manager installs, updates, and repairs. Click Install through Manager to set up now." : "Future preparation disabled. Existing runtime files are kept.";
            } catch (error) { preference.checked = status.install_runtime; message.textContent = error.message; }
            finally { preference.disabled = false; }
        };
        const queueListener = ({ detail }) => {
            const result = detail.nodepack_result?.[AUDIO_CPP_REPAIR_ID];
            if (!result) return;
            dialog.dataset.repairFinished = "true";
            install.disabled = !status.supported;
            if (result === "success") {
                message.textContent = "Manager processed the repair request. Restart ComfyUI to finish any deferred installation, then refresh this page.";
                restart.hidden = false;
            } else {
                message.textContent = `Manager repair failed: ${String(result)}. Check Manager's log; restart does not automatically retry a failed installation.`;
            }
        };
        api.addEventListener("cm-queue-status", queueListener);
        install.onclick = async () => {
            install.disabled = true; backend.disabled = true; preference.disabled = true;
            try {
                const installed = await checkManagerRepair(api, status.installation_directory);
                const selected = backend.value === "auto" ? status.recommended_backend : backend.value;
                const size = (status.profiles[selected].download_bytes / 1e6).toFixed(0);
                const confirmed = await confirmInDialog(dialog,
                    `Manager will repair the installed TTS Audio Suite and prepare the ${selected.toUpperCase()} runtime (up to ${size} MB). Model weights are not included. A restart may be required.`);
                if (!confirmed) { install.disabled = !status.supported; return; }
                status = await setupRequest({ install_runtime: true, runtime_backend: backend.value });
                preference.checked = true;
                delete dialog.dataset.repairFinished;
                message.textContent = "Submitting the repair request to Manager...";
                await queueManagerRepair(api, installed);
                if (!dialog.dataset.repairFinished) message.textContent = "Manager accepted the repair request. Wait for it to finish; installation progress appears in Manager's log.";
            } catch (error) { message.textContent = error.message; install.disabled = !status.supported; }
            finally { backend.disabled = false; preference.disabled = false; }
        };
        restart.onclick = async () => {
            const confirmed = await confirmInDialog(dialog, "Restart ComfyUI? Finish active work before restarting. Manager will complete any queued installation.");
            if (!confirmed) return;
            restart.disabled = true;
            message.textContent = "Restart requested. Wait for ComfyUI to finish installation, then refresh this page.";
            try { await restartThroughManager(api); }
            catch (error) {
                message.textContent = [403, 404, 405].includes(error.status) ? error.message
                    : "Connection interrupted during the restart request. Wait for ComfyUI to return, then refresh. If it does not restart, restart it normally.";
            } finally { restart.disabled = false; }
        };
        close.onclick = () => dialog.close();
        dialog.addEventListener("close", () => {
            api.removeEventListener("cm-queue-status", queueListener); dialog.remove(); openDialog = null;
        }, { once: true });
        dialog.append(heading, description, backendLabel, summary, message, preferenceLabel, actions, details);
        document.body.append(dialog); refreshSummary(); dialog.showModal();
    } catch (error) { openDialog = null; notify(error.message); }
}

app.registerExtension({
    name: "tts-audio-suite.audio-cpp-setup",
    commands: [{ id: "TTSAudioSuite.AudioCpp.Setup", label: "Audio.cpp setup", function: openAudioCppSetup }],
    menuCommands: [{ path: ["TTS Audio Suite"], commands: ["TTSAudioSuite.AudioCpp.Setup"] }],
    getNodeMenuItems(node) {
        return node.comfyClass === "AudioCppEngineNode" ? [{ content: "Audio.cpp setup", callback: openAudioCppSetup }] : [];
    },
    setup() {
        api.addEventListener("execution_error", ({ detail }) => {
            if (String(detail.exception_message || "").includes("AUDIO_CPP_SETUP_REQUIRED")) openAudioCppSetup();
        });
    },
});
