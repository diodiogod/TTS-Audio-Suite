import { app } from "../../scripts/app.js";

const presets = {
    Classic: {},
    Minimal: { font_size: 52, bold: false, outline: 2, background_opacity: 0, shadow: 2 },
    Karaoke: { font_size: 82, highlight_color: "#64ffcd", background_opacity: 0.85, position: "middle center" },
    Cinematic: { font: "Georgia", font_size: 66, bold: false, text_color: "#ffefd1", background_opacity: 0, shadow: 3 },
};

function editor(node, name, [, spec]) {
    const defaults = JSON.parse(spec.default);
    let state = { ...defaults };
    const depthPresets = {
        Extruded: {depth:25, color:"#c3343a", bevel:0, direction:45},
        Gold: {depth:11, direction:90, color:"#7e2b14", bevel:2, finish:"Gold",light:270},
        Chrome: {depth:10, direction:135, color:"#445c92", bevel:1.5, finish:"Chrome",light:270},
        Neon: {depth:23, direction:135, color:"#6026d0", bevel:2, tilt_x:15, tilt_y:-12,finish:"Neon"},
    };
    const root = document.createElement("div");
    const panel = root.attachShadow({ mode: "open" });
    panel.innerHTML = `
        <style>
            :host { display:block; min-width:300px; color-scheme:dark; }
            * { box-sizing:border-box }
            section { background:#171a21; color:#e4e9f3; font:13px system-ui; padding:12px; border-radius:10px; }
            .row, label { display:flex; gap:7px; align-items:center; margin-bottom:6px }
            select,button,input { font:inherit; color:inherit; min-width:0; cursor:pointer }
            button,select { background:#292f3b; border:1px solid #3a4251; border-radius:5px; padding:5px }
            button:hover,select:hover { border-color:#94dbc9 }
            button[aria-pressed=true] { color:#bcffee; border-color:#79ddc6; background:#224941 }
            button { flex:1; min-height:27px }
            select,input[type=range] { flex:1; accent-color:#86dcc5; width:100% }
            input[type=color] { width:100%; height:30px; padding:0; border:none; background:none }
            label span { width:118px }
            label:has(input:disabled) { opacity:.54 }
            input:disabled { cursor:default }
            output { width:36px; text-align:right; font-variant-numeric:tabular-nums; color:#abddda }
            .colors label { flex:1; flex-direction:column; gap:1px; margin:0; font-size:12px }
            .grid { display:grid; grid-template-columns:repeat(3,1fr); gap:3px; width:116px }
            .grid button { padding:2px }
            .tabs button { padding:3px }
            .depth .grid { width:92px; gap:2px }
            .depth .grid button { min-height:23px }
            .depth .row { justify-content:space-around }
            .depth .row label { display:block; margin:0; text-align:center }
            .depth .row label span { display:block; width:auto; margin-bottom:4px }
            .depth .grid i { display:grid; place-items:center; font-style:normal; color:#abddda }
            .depth input[type=color] { width:68px }
            .depth input[type=checkbox] { accent-color:#86dcc5 }
            [hidden] { display:none !important }
            .sample { flex:1; min-width:0; height:104px; position:relative; border-radius:6px; overflow:hidden;
                      background:linear-gradient(130deg,#073047,#2f8288 54%,#584273) }
            .area { position:absolute; display:flex }
            .sample strong { position:relative; padding:2px 4px; line-height:1.25; overflow-wrap:anywhere }
            .edge { position:absolute; inset:2px 4px; color:transparent; -webkit-text-stroke:0 }
            .face { position:relative }
            small { display:block; color:#abb6c6; font-size:11px; text-align:center }
        </style>
        <section>
          <div class="row tabs"></div>
          <div class="basic">
          <div class="row presets"></div>
          <div class="row type"><select aria-label="Font family"></select></div>
          <div class="size"></div>
          <div class="row colors"></div>
          <div class="sliders"></div>
          </div>
          <div class="depth" hidden>
            <div class="row"><label><input type="checkbox"> Enable 3D</label><select aria-label="Finish"></select></div>
            <div class="row looks"></div>
            <div class="geometry"></div>
            <div class="row">
              <label><span>Extrusion</span><div class="grid direction"></div></label>
              <label><span>Depth color</span><input type="color" aria-label="Depth color"></label>
              <label><span>Lighting</span><div class="grid light"></div></label>
            </div>
          </div>
          <div class="row"><div class="grid positions"></div>
            <div class="sample"><div class="area"><strong><span class="edge" aria-hidden="true">The train leaves at seven.</span><span class="face">The <span>train</span> leaves at seven.</span></strong></div></div>
          </div>
          <small>Style sample · Run Preview Video to see the final render</small>
        </section>`;
    const find = selector => panel.querySelector(selector);
    const area = find(".area"), text = find("strong"), font = find("select");
    const sync = [];
    let showDepth = false;
    function paint() {
        const s = state;
        const [y,x] = s.position.split(" ");
        Object.assign(area.style, {
            alignItems: { top:"flex-start", middle:"center", bottom:"flex-end" }[y],
            justifyContent: { left:"flex-start", center:"center", right:"flex-end" }[x],
            left: x === "left" ? s.horizontal_margin + "%" : "0",
            right: x === "right" ? s.horizontal_margin + "%" : "0",
            top: y === "top" ? s.vertical_margin + "%" : "0",
            bottom: y === "bottom" ? s.vertical_margin + "%" : "0",
        });
        Object.assign(text.style, {
            fontFamily: s.font, fontWeight: s.bold ? "bold" : "normal",
            fontSize: Math.max(9, s.font_size * 0.15) + "px",
            fontStyle: s.italic ? "italic" : "normal", textDecoration: s.underline ? "underline" : "none",
            textAlign:x, color:s.text_color,
            backgroundColor: s.background_color + Math.round(s.background_opacity*255).toString(16).padStart(2,"0"),
            webkitTextStroke: (s.outline*0.4) + "px #000", paintOrder:"stroke fill",
            textShadow:s.shadow ? (s.shadow*0.3)+"px "+(s.shadow*0.3)+"px #0009" : "none",
        });
        const d = s.depth_3d;
        const edge = find(".edge"), face = find(".face");
        const palette = d.enabled && spec.finishes[d.finish];
        const shadows = [];
        const radians = degrees => degrees * Math.PI/180;
        const offset = (angle,length) => Math.cos(radians(angle))*length+"px "+Math.sin(radians(angle))*length+"px ";
        if (d.enabled) {
            if (d.finish==="Neon") {
                shadows.push("0 0 5px #8a32ff","-2px 2px 3px #df53ff");
            } else if (d.bevel) {
                shadows.push(offset(d.light,d.bevel*.22)+"#fff", offset(d.light+180,d.bevel*.22)+"#201523");
            }
            for(let i=1;i<=Math.ceil(d.depth*.2);i++) shadows.push(offset(d.direction,i)+d.color);
        }
        edge.style.textShadow = shadows.join(",") || "none";
        text.style.transform = d.enabled ? "perspective(280px) rotateX("+d.tilt_x+"deg) rotateY("+d.tilt_y+"deg) rotate("+(d.finish==="Neon"?-4:0)+"deg)" : "";
        face.style.backgroundImage = palette?.length ? "linear-gradient("+(Math.sin(radians(d.light))>0?0:180)+"deg,"+palette[0]+","+palette[1]+" 50%,"+palette[2]+" 51%,"+palette[3]+")" : "";
        face.style.backgroundClip = "text";
        face.style.color = palette?.length ? "transparent" : s.text_color;
        face.querySelector("span").style.color = s.highlight_color;
        find(".basic").hidden = showDepth;
        find(".depth").hidden = !showDepth;
        sync.forEach(fn => fn());
    }
    function change(patch) {
        state = { ...state, ...patch };
        paint();
        node.graph?.change();
        node.setDirtyCanvas(true, true);
    }
    function button(parent, title, caption, action, active) {
        const el = document.createElement("button");
        el.title = title;
        el.setAttribute("aria-label", title);
        el.textContent = caption;
        el.onclick = action;
        if (active) sync.push(() => el.setAttribute("aria-pressed", String(active())));
        find(parent).append(el);
        return el;
    }
    for (const [title, values] of Object.entries(presets)) {
        button(".presets", title, title, () => change({ ...defaults, ...values, depth_3d:state.depth_3d }));
    }
    button(".tabs","Text & layout","Text & layout",()=>{showDepth=false; paint();},()=>!showDepth);
    const depthTab = button(".tabs","3D & depth","3D & depth",()=>{showDepth=!showDepth; paint();},()=>showDepth);
    sync.push(()=>depthTab.textContent=state.depth_3d.enabled?"3D & depth • On":"3D & depth");
    function depthChange(values) {
        change({depth_3d:{...state.depth_3d,enabled:true,...values}});
    }
    const enabled=find(".depth input[type=checkbox]"), finish=find(".depth select"), color=find(".depth input[type=color]");
    for(const name of Object.keys(spec.finishes)) finish.add(new Option(name,name));
    enabled.onchange=()=>depthChange({enabled:enabled.checked});
    finish.onchange=()=>depthChange({finish:finish.value});
    color.oninput=()=>depthChange({color:color.value});
    sync.push(()=>{
        const d=state.depth_3d;
        enabled.checked=d.enabled;
        finish.value=d.finish;
        color.value=color.title=d.color;
    });
    for (const [name, values] of Object.entries(depthPresets)) {
        button(".looks",name,name,()=>change({
            depth_3d:{...defaults.depth_3d,...values,enabled:true},
            font:spec.fonts.includes("Arial Black")?"Arial Black":state.font, bold:true, italic:false,
            underline:false, background_opacity:0, shadow:0, outline:values.finish==="Gold"?1:2,
            text_color:name==="Neon"?"#eaffff":"#fff8de",
        }));
    }
    for (const key of ["direction","light"]) {
        for (const [i,angle] of [225,270,315,180,null,0,135,90,45].entries()) {
            if(angle===null){
                const center=document.createElement("i");
                center.textContent=key==="light"?"☀":"◆";
                find("."+key).append(center);
            } else {
                button("."+key,key+" "+angle+"°","↖↑↗←•→↙↓↘"[i],()=>depthChange({[key]:angle}),
                    ()=>state.depth_3d[key]===angle);
            }
        }
    }
    for (const family of new Set([defaults.font, ...spec.fonts])) font.add(new Option(family, family));
    font.onchange = () => change({ font: font.value });
    sync.push(() => {
        font.value = state.font;
        if (!font.value) font.add(new Option(state.font, state.font, false, true));
    });
    for (const key of ["bold", "italic", "underline"]) {
        const el = button(".type", key, key[0].toUpperCase(), () => change({ [key]: !state[key] }), () => state[key]);
        el.style.flex = "0 0 31px";
        el.style[key === "bold" ? "fontWeight" : key === "italic" ? "fontStyle" : "textDecoration"] = key;
    }
    for (const [key,title] of [["text_color","Text"],["highlight_color","Highlight"],["background_color","Background"]]) {
        const label = document.createElement("label");
        label.textContent = title;
        const input = document.createElement("input");
        input.type = "color";
        input.oninput = () => change({ [key]:input.value });
        sync.push(() => input.value = input.title = state[key]);
        label.append(input);
        find(".colors").append(label);
    }
    for (const [key,title,min,max,step] of [
        ["font_size","Size",8,240,1], ["background_opacity","Opacity",0,1,0.01],
        ["outline","Outline",0,10,0.5], ["shadow","Shadow",0,12,0.5],
        ["horizontal_margin","Horizontal margin",0,40,0.5], ["vertical_margin","Vertical margin",0,40,0.5],
        ["depth","Depth",0,26,1], ["bevel","Bevel",0,5,0.5],
        ["tilt_y","Horizontal tilt",-35,35,1], ["tilt_x","Vertical tilt",-35,35,1],
    ]) {
        const label = document.createElement("label");
        label.innerHTML = "<span></span><input type='range'><output></output>";
        label.firstChild.textContent = title;
        const input = label.querySelector("input");
        Object.assign(input, { min, max, step });
        const geometry=key in defaults.depth_3d;
        input.oninput = () => (geometry?depthChange:change)({ [key]:input.valueAsNumber });
        sync.push(() => {
            if (geometry) {
                input.value=state.depth_3d[key];
                label.lastChild.value=input.value+(key.startsWith("tilt")?"°":" px");
                return;
            }
            input.value = state[key];
            const [y,x] = state.position.split(" ");
            const horizontal = key === "horizontal_margin";
            if (horizontal || key === "vertical_margin") {
                const edge = horizontal ? x : y;
                input.disabled = edge === "center" || edge === "middle";
                label.title = input.disabled ? "Centered on this axis. Choose an edge to adjust." : "Distance from the " + edge + " edge";
            }
            label.lastChild.value = input.disabled ? "—" : max === 1 ? Math.round(state[key]*100)+"%" : state[key]+(key.endsWith("_margin") ? "%" : "");
        });
        find(geometry ? ".geometry" : key === "font_size" ? ".size" : ".sliders").append(label);
    }
    for (const [i,pos] of ["top left","top center","top right","middle left","middle center","middle right",
                            "bottom left","bottom center","bottom right"].entries()) {
        button(".positions", pos, "↖↑↗←•→↙↓↘"[i], () => change({position:pos}), () => state.position === pos);
    }
    for (const event of ["pointerdown","mousedown","keydown"]) root.addEventListener(event, e => e.stopPropagation());
    const widget = node.addDOMWidget(name, "TTS_STYLE_EDITOR", root, {
        serialize:true, hideOnZoom:false,
        getValue: () => JSON.stringify(state),
        setValue(value) {
            if (!value) return;
            const { margin, ...saved } = JSON.parse(value);
            const legacy = margin == null ? {} : { horizontal_margin:margin, vertical_margin:margin };
            state = { ...defaults, ...legacy, ...saved };
            state.depth_3d = {...defaults.depth_3d,...saved.depth_3d};
            showDepth = state.depth_3d.enabled;
            paint();
        },
        getMinHeight: () => 470, getHeight: () => 470,
    });
    widget.computeLayoutSize = () => ({ minWidth:345, minHeight:470 });
    widget.computeSize = width => [Math.max(345, width), 470];
    paint();
    return { widget };
}

// Core creates the player asynchronously after loading the output URL.
function attachCaptions(node, output) {
    const filename = output.images[0].filename;
    const expires = performance.now() + 15000;
    function attach() {
        if (!node.graph || node.captionFile !== filename) return;
        const player = node.videoContainer?.querySelector("video");
        if (!player?.src || new URL(player.src).searchParams.get("filename") !== filename) {
            if (performance.now() < expires) setTimeout(attach, 150);
            return;
        }
        if (player.textTracks.length) return;
        const track = player.addTextTrack("subtitles", "Subtitles");
        for (const [start,end,body] of output.subtitle_cues) track.addCue(new VTTCue(start,end,body));
        track.mode = "showing";
    }
    attach();
}

app.registerExtension({
    name: "TTSAudioSuite.SubtitleStyle",
    getCustomWidgets() { return { TTS_STYLE_EDITOR: editor }; },
    beforeRegisterNodeDef(type, data) {
        if (data.name === "TTSSubtitleStyle") {
            data.input.required.style_json[0] = "TTS_STYLE_EDITOR";
        }
        if (data.name === "TTSSubtitleOverlay") {
            const original = type.prototype.onExecuted;
            type.prototype.onExecuted = function(output) {
                original?.apply(this, arguments);
                this.captionFile = output.images?.[0]?.filename;
                if (output.subtitle_cues?.length) attachCaptions(this, output);
            };
        }
    },
    nodeCreated(node) {
        if (node.comfyClass === "TTSSubtitleStyle") node.setSize([380, 530]);
        if (node.comfyClass === "TTSSubtitleOverlay") node.setSize([490, 535]);
    },
});
