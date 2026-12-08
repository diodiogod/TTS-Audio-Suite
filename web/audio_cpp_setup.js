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
        const heading = element("h2", "Set up Audio.cpp");
        dialog.setAttribute("aria-label", heading.textContent);
        const description = element("p", "Audio.cpp models need a separate program to run. This is a one-time setup, and your other TTS Audio Suite engines don’t need it.");
        if (status.experimental) {
            description.textContent += " Linux x86-64 setup is experimental and installs the CPU Portable build.";
        }
        const backendLabel = element("label", "Run Audio.cpp on: ");
        const backend = element("select");
        for (const [value, label] of [["auto", "Automatic (recommended)"], ["cuda", "NVIDIA GPU"], ["cpu", "CPU"]]) {
            if (value !== "auto" && !status.profiles[value]) continue;
            const option = element("option", label); option.value = value; backend.append(option);
        }
        backend.value = status.profiles[status.runtime_backend] ? status.runtime_backend : "auto";
        backendLabel.hidden = !status.supported;
        backendLabel.append(backend);
        const summary = element("p");
        const message = element("p");
        message.setAttribute("role", "status");
        const preferenceLabel = element("label");
        const preference = element("input"); preference.type = "checkbox"; preference.checked = status.install_runtime;
        preferenceLabel.append(preference, document.createTextNode(" Keep Audio.cpp ready when TTS Audio Suite is updated or repaired"));
        preferenceLabel.hidden = !status.supported;
        const install = element("button");
        const restart = element("button", "Restart ComfyUI"); restart.hidden = true;
        const close = element("button", "Close");
        const actions = element("div"); actions.style.cssText = "display:flex;gap:12px;margin-top:20px";
        actions.append(install, restart, close);
        const details = element("details");
        details.append(element("summary", "Advanced options"));
        const paths = element("pre"); paths.style.cssText = "white-space:pre-wrap;overflow-wrap:anywhere";
        paths.textContent = `Audio.cpp version: ${status.release}\n\nSettings file:\n${status.settings_file}\n\nProgram folder:\n${status.runtime_folder}\n\nAlready have Audio.cpp? Use the settings file above to point to your existing program or server. This setting applies to this computer, not to individual workflows.\n\nTo remove the managed copy, uncheck “Keep Audio.cpp ready,” close ComfyUI, then delete the program folder shown above. Downloaded models are stored separately.`;
        details.append(paths);
        const selectedBackend = () => backend.value === "auto" ? status.recommended_backend : backend.value;
        const backendName = (value) => value === "cuda" ? "NVIDIA GPU" : "CPU";
        const downloadSize = (value) => (status.profiles[value].download_bytes / 1e6).toFixed(0);
        const refreshSummary = () => {
            const selected = selectedBackend();
            if (!status.supported) {
                summary.hidden = true;
                install.hidden = true;
                message.textContent = "Manager setup is available on Windows and experimental Linux x86-64 (CPU only). See Advanced options to connect an existing Audio.cpp installation or server.";
                return;
            }
            const ready = status.profiles[selected].ready;
            install.textContent = ready ? "Repair with Manager" : "Install with ComfyUI Manager";
            install.title = ready ? "Check the program files and restore anything missing or damaged." : "";
            summary.textContent = `${ready ? "Repair" : "Setup"} download: up to ${downloadSize(selected)} MB for ${backendName(selected)}. Models aren’t included. If model auto-download is enabled, missing files download separately when you first use them.`;
            if (ready) {
                message.textContent = selected === status.selected_backend
                    ? "Audio.cpp is ready. You can close this window and run your workflow."
                    : `Audio.cpp for ${backendName(selected)} is ready. Your saved setting hasn’t changed.`;
            } else {
                message.textContent = "Click Install with ComfyUI Manager to get started. When prompted, restart ComfyUI and refresh this tab.";
            }
            install.disabled = false;
        };
        backend.onchange = refreshSummary;
        preference.onchange = async () => {
            preference.disabled = true;
            try {
                status = await setupRequest({ install_runtime: preference.checked, runtime_backend: backend.value });
                message.textContent = preference.checked
                    ? "Manager will prepare Audio.cpp during future Suite installs, updates, and repairs."
                    : "Manager won’t prepare Audio.cpp during future Suite updates or repairs. Your existing files are kept.";
            } catch (error) { preference.checked = status.install_runtime; message.textContent = error.message; }
            finally { preference.disabled = false; }
        };
        const queueListener = ({ detail }) => {
            const result = detail.nodepack_result?.[AUDIO_CPP_REPAIR_ID];
            if (!result) return;
            dialog.dataset.repairFinished = "true";
            install.disabled = !status.supported;
            if (result === "success") {
                message.textContent = "You’re almost done. Restart ComfyUI to finish setup, then refresh this tab.";
                restart.hidden = false;
            } else {
                message.textContent = `Manager couldn’t finish Audio.cpp setup (${String(result)}). Check the Manager log for details. Restarting won’t retry the setup.`;
            }
        };
        api.addEventListener("cm-queue-status", queueListener);
        install.onclick = async () => {
            install.disabled = true; backend.disabled = true; preference.disabled = true;
            try {
                const installed = await checkManagerRepair(api, status.installation_directory);
                const selected = selectedBackend();
                const purpose = status.profiles[selected].ready ? "check and repair" : "set up";
                const confirmed = await confirmInDialog(dialog,
                    `ComfyUI Manager will use its repair action on your existing TTS Audio Suite installation to ${purpose} Audio.cpp for ${backendName(selected)}. It may download up to ${downloadSize(selected)} MB for the program. No models will be downloaded. You may need to restart ComfyUI.`);
                if (!confirmed) { install.disabled = !status.supported; return; }
                status = await setupRequest({ install_runtime: true, runtime_backend: backend.value });
                preference.checked = true;
                delete dialog.dataset.repairFinished;
                message.textContent = "Asking Manager to set up Audio.cpp…";
                await queueManagerRepair(api, installed);
                if (!dialog.dataset.repairFinished) message.textContent = "Manager has started setup. You can follow its progress in the Manager log.";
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
