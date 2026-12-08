// The setup dialog probes Manager read-only. Only explicit UI actions can queue work.
const NODE_ID = "tts_audio_suite";
const QUEUE_STATUS = "/manager/queue/status";
const MANAGER_UI_MODE = "/v2/manager/is_legacy_manager_ui";

function managerPrefix(mode) {
    return mode === "legacy" ? "" : "/v2";
}

function jsonPost(value) {
    return { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(value) };
}

async function managerRequest(api, path, options) {
    const response = await api.fetchApi(path, options);
    if (!response.ok) {
        const message = (await response.text()).trim();
        const error = new Error(response.status === 404
            ? "Manager's repair API is unavailable to this setup dialog. See Install without Manager below."
            : response.status === 403
                ? "Manager refused this installation under its security settings. Open Manager to review the restriction; no independent installer was started."
                : message || `Manager request failed (${response.status}).`);
        error.status = response.status;
        throw error;
    }
    return response;
}

async function managerAction(api, path, mode) {
    const route = `${managerPrefix(mode)}${path}`;
    try {
        return await managerRequest(api, route, jsonPost({}));
    } catch (error) {
        // Older releases of both APIs used GET for start/reboot. Never retry a permission refusal.
        if (error.status !== 405) throw error;
        return managerRequest(api, route);
    }
}

export async function detectManagerSetup(api) {
    const signal = AbortSignal.timeout(3000);
    const read = async (path) => {
        try {
            const response = await api.fetchApi(path, { cache: "no-store", signal });
            return response.ok ? await response.json() : null;
        } catch { return null; }
    };
    const [modern, legacy] = await Promise.all([read(MANAGER_UI_MODE), read(QUEUE_STATUS)]);
    // The pip-installed Manager uses a batch queue when its legacy UI is selected.
    if (typeof modern?.is_legacy_manager_ui === "boolean") return modern.is_legacy_manager_ui ? "v2-batch" : "v2-task";
    if (typeof legacy?.is_processing === "boolean") return "legacy";
    return "unavailable";
}

export async function checkManagerRepair(api, mode, installationDirectory) {
    const prefix = managerPrefix(mode);
    const status = await (await managerRequest(api, `${prefix}${QUEUE_STATUS}`, { cache: "no-store" })).json();
    if (status.is_processing || Number(status.pending_count || 0) > 0 || Number(status.total_count || 0) > Number(status.done_count || 0)) {
        throw new Error("Manager already has queued work. Finish that work before requesting audio.cpp setup.");
    }
    const installed = await (await managerRequest(api, `${prefix}/customnode/installed`, { cache: "no-store" })).json();
    const record = Object.entries(installed).find(([key, entry]) => entry && entry.enabled !== false && (
        entry.cnr_id === NODE_ID || entry.aux_id?.toLowerCase() === "diodiogod/tts-audio-suite" || key === NODE_ID
        // Historical Git installations can still carry the old ChatterBox ID.
        // Match our server-reported directory, then repair Manager's actual ID.
        || (installationDirectory && key === installationDirectory)));
    if (!record || record[1].invalid_installation) throw new Error("Manager couldn’t identify an active TTS Audio Suite installation it can repair. Use Install without Manager below.");
    const [key, entry] = record;
    // Manager looks up unregistered Git checkouts by directory, not by commit hash.
    const version = !entry.cnr_id && entry.aux_id ? "unknown" : entry.ver || entry.version;
    if (!version) throw new Error("Manager did not report the installed Suite version. Use Install without Manager below.");
    const unique = crypto.getRandomValues(new Uint32Array(2)).join("-");
    return { id: entry.cnr_id || key, version, files: [key], ui_id: `tts-audio-suite-audio-cpp-${unique}` };
}

export async function queueManagerRepair(api, mode, installed) {
    const prefix = managerPrefix(mode);
    if (mode === "v2-batch") {
        const result = await (await managerRequest(api, `${prefix}/manager/queue/batch`, jsonPost({
            batch_id: installed.ui_id, fix: [installed],
        }))).json();
        if (result.failed?.includes(installed.id)) throw new Error("Manager didn’t accept the repair. Check the Manager log for details.");
        return; // This endpoint starts the worker itself.
    }
    if (mode === "v2-task") {
        const clientId = api.clientId || api.initialClientId;
        if (!clientId) throw new Error("ComfyUI hasn’t connected to Manager yet. Refresh this tab and try again.");
        await managerRequest(api, `${prefix}/manager/queue/task`, jsonPost({
            kind: "fix", ui_id: installed.ui_id, client_id: clientId,
            params: { node_name: installed.version === "unknown" ? installed.files[0] : installed.id, node_ver: installed.version },
        }));
    } else {
        await managerRequest(api, "/manager/queue/fix", jsonPost(installed));
    }
    try {
        await managerAction(api, "/manager/queue/start", mode);
    } catch (error) {
        throw new Error(`The repair was queued, but Manager could not start it. Open Manager to continue. ${error.message}`);
    }
}

export async function restartThroughManager(api, mode) {
    await managerAction(api, "/manager/reboot", mode);
}
