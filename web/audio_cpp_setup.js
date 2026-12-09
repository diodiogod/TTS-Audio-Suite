import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { checkManagerRepair, detectManagerSetup, queueManagerRepair, restartThroughManager } from "./audio_cpp_manager.js";

const ENDPOINT = "/tts-audio-suite/audio-cpp-setup";
const MANAGER_SECURITY_GUIDE = "https://docs.comfy.org/installation/desktop/usage/build-startup-arguments#control-what-comfyui-manager-installs";
const MANAGER_BLOCKED = "ComfyUI Manager’s security settings blocked this repair. You can install Audio.cpp below without changing them.";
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

function externalLink(label, url) {
    const link = element("a", label);
    link.href = url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    return link;
}

function manualInstallStep(install) {
    const step = element("li");
    if (!install?.command) {
        step.append("In your TTS Audio Suite folder, run ", element("code", "python install.py"),
            " using the same Python environment as ComfyUI. ",
            externalLink("Find the command for your setup ↗", "https://github.com/diodiogod/TTS-Audio-Suite#option-2-manual-installation"));
        return step;
    }
    const command = element("textarea");
    command.readOnly = true;
    command.rows = 3;
    command.value = install.command;
    command.setAttribute("aria-label", "Audio.cpp manual install command");
    command.style.cssText = "display:block;box-sizing:border-box;width:100%;margin:6px 0;resize:vertical;font-family:monospace";
    const copy = element("button", "Copy install command");
    const copied = element("small");
    copied.setAttribute("role", "status");
    copied.style.marginInlineStart = "8px";
    copy.onclick = async () => {
        try {
            await navigator.clipboard.writeText(command.value);
            copied.textContent = "Command copied.";
        } catch {
            command.focus();
            command.select();
            copied.textContent = "Command selected. Use your copy shortcut.";
        }
    };
    step.append("Copy this command before stopping ComfyUI. It uses ComfyUI’s Python automatically; no need to activate an environment.", command, copy, copied);
    return step;
}

function manualSetupInstructions(install) {
    const section = element("section");
    section.id = "tts-acpp-manual-setup";
    section.hidden = true;
    section.style.cssText = "margin-top:12px;padding-top:8px;border-top:1px solid var(--border-color,#555)";
    const steps = element("ol");
    steps.append(element("li", "Choose a backend above, then check “Keep Audio.cpp ready.” This saves your choice; you don’t need to create a config file."));
    const stop = "Stop ComfyUI on the machine where it’s running. Closing this browser tab isn’t enough.";
    const command = manualInstallStep(install);
    if (install?.command) {
        const terminal = install.shell === "PowerShell" ? "PowerShell" : "a Linux terminal";
        steps.append(command, element("li", `${stop} Then paste the command into ${terminal} on that same machine and press Enter.`));
    } else {
        steps.append(element("li", stop), command);
    }
    steps.append(element("li", "Start ComfyUI again and leave the engine’s connection mode on auto."));
    const securityGuide = element("p", "These steps don’t require changing your security settings. ");
    securityGuide.append(externalLink("How Manager security settings work ↗", MANAGER_SECURITY_GUIDE));
    section.append(steps, securityGuide);
    return section;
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
        message.style.cssText = "padding:7px 10px;border-radius:4px;overflow-wrap:anywhere;"
            + "border-inline-start:2px solid var(--acpp-setup-accent);"
            + "background:color-mix(in srgb,var(--acpp-setup-accent) 10%,transparent);"
            + "color:color-mix(in srgb,var(--input-text,#ddd) 65%,var(--acpp-setup-accent))";
        const showStatus = (text, tone = "info") => {
            const accent = { info: "var(--link-color,#4d9bea)", success: "#49a46a", warning: "#c78b35" }[tone];
            message.style.setProperty("--acpp-setup-accent", accent);
            message.textContent = text;
        };
        const preferenceLabel = element("label");
        const preference = element("input"); preference.type = "checkbox"; preference.checked = status.install_runtime;
        preferenceLabel.append(preference, document.createTextNode(" Keep Audio.cpp ready when TTS Audio Suite is updated or repaired"));
        preferenceLabel.hidden = !status.supported;
        const install = element("button");
        install.disabled = true;
        const manualButton = element("button", "Install without Manager");
        manualButton.hidden = !status.supported;
        const restart = element("button", "Restart ComfyUI"); restart.hidden = true;
        const close = element("button", "Close");
        const actions = element("div"); actions.style.cssText = "display:flex;flex-wrap:wrap;gap:12px;margin-top:20px";
        actions.append(install, manualButton, restart, close);
        const manual = manualSetupInstructions(status.manual_install);
        manualButton.setAttribute("aria-controls", manual.id);
        manualButton.setAttribute("aria-expanded", "false");
        const showManual = (visible = true) => {
            manual.hidden = !visible;
            manualButton.setAttribute("aria-expanded", String(visible));
        };
        manualButton.onclick = () => showManual(manual.hidden);
        const details = element("details");
        details.append(element("summary", "Advanced options"));
        const paths = element("pre"); paths.style.cssText = "white-space:pre-wrap;overflow-wrap:anywhere";
        paths.textContent = `Audio.cpp version: ${status.release}\n\nSettings file:\n${status.settings_file}\n\nProgram folder:\n${status.runtime_folder}\n\nAlready have Audio.cpp? Use the settings file above to point to your existing program or server. This setting applies to this computer, not to individual workflows.\n\nTo remove the managed copy, uncheck “Keep Audio.cpp ready,” close ComfyUI, then delete the program folder shown above. Downloaded models are stored separately.`;
        details.append(paths);
        const selectedBackend = () => backend.value === "auto" ? status.recommended_backend : backend.value;
        const backendName = (value) => value === "cuda" ? "NVIDIA GPU" : "CPU";
        const downloadSize = (value) => (status.profiles[value].download_bytes / 1e6).toFixed(0);
        let managerMode, repairId;
        const refreshSummary = () => {
            const selected = selectedBackend();
            if (!status.supported) {
                summary.hidden = true;
                install.hidden = true;
                showStatus("The Suite can prepare Audio.cpp on Windows and experimental Linux x86-64 (CPU only). See Advanced options to connect an existing Audio.cpp installation or server.");
                return;
            }
            const ready = status.profiles[selected].ready;
            install.textContent = ready ? "Repair with Manager" : "Install with ComfyUI Manager";
            install.title = ready ? "Check the program files and restore anything missing or damaged." : "";
            summary.textContent = `${ready ? "Repair" : "Setup"} download: up to ${downloadSize(selected)} MB for ${backendName(selected)}. Models aren’t included. If model auto-download is enabled, missing files download separately when you first use them.`;
            if (ready) {
                showStatus(selected === status.selected_backend
                    ? "Audio.cpp is ready. You can close this window and run your workflow."
                    : `Audio.cpp for ${backendName(selected)} is ready. Your saved setting hasn’t changed.`, "success");
            } else if (managerMode === "unavailable") {
                showStatus("No compatible ComfyUI Manager was detected. Use Install without Manager below.", "warning");
            } else {
                showStatus("Choose an installation method below. Restart ComfyUI after installation.");
            }
        };
        backend.onchange = refreshSummary;
        preference.onchange = async () => {
            preference.disabled = true;
            try {
                status = await setupRequest({ install_runtime: preference.checked, runtime_backend: backend.value });
                showStatus(preference.checked
                    ? "Preference saved. Audio.cpp will be prepared the next time the Suite installer runs."
                    : "Preference saved. The Suite installer will skip Audio.cpp. Your existing files are kept.", "success");
            } catch (error) { preference.checked = status.install_runtime; showStatus(error.message, "warning"); }
            finally { preference.disabled = false; }
        };
        const queueListener = ({ type, detail }) => {
            if (!repairId || !detail) return;
            const result = type === "cm-task-completed"
                ? (detail.ui_id === repairId ? detail.result || detail.status?.status_str : null)
                : detail.nodepack_result?.[repairId];
            if (!result) return;
            repairId = null;
            dialog.dataset.repairFinished = "true";
            install.disabled = !status.supported;
            if (result === "success") {
                showStatus("You’re almost done. Restart ComfyUI to finish setup, then refresh this tab.", "success");
                restart.hidden = false;
            } else {
                // Built-in Manager's fix task returns "failed" for policy refusals;
                // other repair failures return a description. Its outer status is "error" for both.
                const blocked = type === "cm-task-completed" && detail.kind === "fix" && detail.result === "failed";
                showStatus(blocked ? MANAGER_BLOCKED : "ComfyUI Manager couldn’t complete Audio.cpp setup. Use Install without Manager below. Restarting alone won’t retry the setup.", "warning");
                showManual();
            }
        };
        api.addEventListener("cm-queue-status", queueListener);
        api.addEventListener("cm-task-completed", queueListener);
        install.onclick = async () => {
            install.disabled = true; backend.disabled = true; preference.disabled = true;
            try {
                const installed = await checkManagerRepair(api, managerMode, status.installation_directory);
                const selected = selectedBackend();
                const purpose = status.profiles[selected].ready ? "check and repair" : "set up";
                const confirmed = await confirmInDialog(dialog,
                    `ComfyUI Manager will use its repair action on your existing TTS Audio Suite installation to ${purpose} Audio.cpp for ${backendName(selected)}. It may download up to ${downloadSize(selected)} MB for the program. No models will be downloaded. You may need to restart ComfyUI.`);
                if (!confirmed) { install.disabled = !status.supported; return; }
                status = await setupRequest({ install_runtime: true, runtime_backend: backend.value });
                preference.checked = true;
                restart.hidden = true;
                delete dialog.dataset.repairFinished;
                repairId = installed.ui_id;
                showStatus("Asking Manager to set up Audio.cpp…");
                await queueManagerRepair(api, managerMode, installed);
                if (!dialog.dataset.repairFinished) showStatus("Manager has started setup. You can follow its progress in the Manager log.");
            } catch (error) {
                repairId = null;
                showStatus(error.status === 403 ? MANAGER_BLOCKED : error.message, "warning");
                showManual();
                install.disabled = !status.supported;
            }
            finally { backend.disabled = false; preference.disabled = false; }
        };
        restart.onclick = async () => {
            const confirmed = await confirmInDialog(dialog, "Restart ComfyUI? Finish active work before restarting. Manager will complete any queued installation.");
            if (!confirmed) return;
            restart.disabled = true;
            showStatus("Restart requested. Wait for ComfyUI to finish installation, then refresh this page.");
            try { await restartThroughManager(api, managerMode); }
            catch (error) {
                showStatus([403, 404, 405].includes(error.status) ? error.message
                    : "Connection interrupted during the restart request. Wait for ComfyUI to return, then refresh. If it does not restart, restart it normally.", "warning");
            } finally { restart.disabled = false; }
        };
        close.onclick = () => dialog.close();
        dialog.addEventListener("close", () => {
            api.removeEventListener("cm-queue-status", queueListener);
            api.removeEventListener("cm-task-completed", queueListener);
            dialog.remove(); openDialog = null;
        }, { once: true });
        dialog.append(heading, description, backendLabel, summary, message, preferenceLabel, actions, manual, details);
        document.body.append(dialog); refreshSummary(); dialog.showModal();
        if (status.supported) {
            managerMode = await detectManagerSetup(api);
            if (openDialog !== dialog) return;
            if (managerMode !== "unavailable") {
                install.disabled = false;
            } else {
                install.hidden = true;
                if (!status.profiles[selectedBackend()].ready) showManual();
                refreshSummary();
            }
        }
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
