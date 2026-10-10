// Only explicit UI actions call Manager. No node/workflow or startup installer.
const NODE_ID = "tts_audio_suite";
export const AUDIO_CPP_REPAIR_ID = "tts-audio-suite-audio-cpp-setup";

async function managerRequest(api, path, options) {
    const response = await api.fetchApi(path, options);
    if (!response.ok) {
        const message = (await response.text()).trim();
        const error = new Error(response.status === 404
            ? "Manager's setup API is unavailable. Enable or update Manager, then use its repair action for TTS Audio Suite."
            : response.status === 403
                ? "Manager refused this installation under its security settings. Open Manager to review the restriction; no independent installer was started."
                : message || `Manager request failed (${response.status}).`);
        error.status = response.status;
        throw error;
    }
    return response;
}

async function managerAction(api, path) {
    try {
        return await managerRequest(api, path, {
            method: "POST", headers: { "Content-Type": "application/json" }, body: "{}",
        });
    } catch (error) {
        // Legacy Manager used GET for start/reboot. Never retry permission refusals.
        if (error.status !== 405) throw error;
        return managerRequest(api, path);
    }
}

export async function checkManagerRepair(api, installationDirectory) {
    const status = await (await managerRequest(api, "/manager/queue/status")).json();
    if (status.is_processing || Number(status.total_count || 0) > Number(status.done_count || 0)) {
        throw new Error("Manager already has queued work. Finish that work before requesting audio.cpp setup.");
    }
    const installed = await (await managerRequest(api, "/customnode/installed")).json();
    const record = Object.entries(installed).find(([key, entry]) =>
        entry.cnr_id === NODE_ID || entry.aux_id === "diodiogod/TTS-Audio-Suite" || key === NODE_ID
        // Historical Git installations can still carry the old ChatterBox ID.
        // Match our server-reported directory, then repair Manager's actual ID.
        || (installationDirectory && key === installationDirectory));
    if (!record) throw new Error("Manager could not identify this TTS Audio Suite installation. Open Manager and repair the installed suite; do not switch versions.");
    const [key, entry] = record;
    const version = entry.ver || entry.version;
    if (!version) throw new Error("Manager did not report the installed suite version. Use its repair action directly.");
    return { id: entry.cnr_id || key, version, files: [key], ui_id: AUDIO_CPP_REPAIR_ID };
}

export async function queueManagerRepair(api, installed) {
    await managerRequest(api, "/manager/queue/fix", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(installed),
    });
    try {
        await managerAction(api, "/manager/queue/start");
    } catch (error) {
        throw new Error(`The repair was queued, but Manager could not start it. Open Manager to continue. ${error.message}`);
    }
}

export async function restartThroughManager(api) {
    await managerAction(api, "/manager/reboot");
}
