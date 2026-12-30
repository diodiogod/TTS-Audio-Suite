import { app } from "../../scripts/app.js";

// Use a short, local sample so editing never queues a video job.
function samplePlayer(canvas, getState) {
    const ctx = canvas.getContext("2d");
    const words = ["The", "train", "leaves", "at", "seven."];
    const weights = words.map(word => word.length);
    const total = weights.reduce((a,b) => a+b);
    let frame;
    function replay(animate = true) {
        cancelAnimationFrame(frame);
        const start = performance.now();
        let lastFrame = -1;
        function paint(now) {
            // The editor can be removed or hidden while its sample is playing.
            if (animate && (!canvas.isConnected || document.hidden || !canvas.getClientRects().length)) return;
            const done = !animate || now-start >= 3400;
            // Keep the small, glow-heavy preview independent of the monitor refresh rate.
            const current = Math.floor((now-start)*30/1000);
            if (!done) frame=requestAnimationFrame(paint);
            if (!done && current === lastFrame) return;
            lastFrame = current;
            const fx = getState();
            const time = done ? .4 : Math.max(0,(now-start)/3400);
            const intro = fx.entrance === "None" || !fx.in_ms ? 0 : Math.max(0, 1-time*3400/fx.in_ms);
            const outro = fx.exit === "None" || !fx.out_ms ? 0 : Math.max(0, 1-(1-time)*3400/fx.out_ms);
            const accent = "#74f5cd";
            ctx.clearRect(0,0,680,220);
            ctx.save();
            ctx.translate(340,110);
            ctx.globalAlpha = 1-Math.max(intro,outro);
            for (const [effect,progress,sign] of [[fx.entrance,intro,1],[fx.exit,outro,-1]]) {
                const dist = 80*progress*sign;
                if (effect === "Slide left") ctx.translate(dist,0);
                if (effect === "Slide right") ctx.translate(-dist,0);
                if (effect === "Slide up") ctx.translate(0,dist);
                if (effect === "Slide down") ctx.translate(0,-dist);
                if (effect === "Pop") ctx.scale(1-.35*progress,1-.35*progress);
            }
            ctx.font = "bold 44px Arial";
            ctx.textBaseline = "middle";
            ctx.lineJoin = "round";
            let x = -ctx.measureText(words.join(" ")).width/2, offset = 0;
            for (const word of words) {
                const width = ctx.measureText(word).width;
                const p = (total*time-offset)/word.length;
                offset += word.length;
                const active = p>=0 && p<1;
                const pieces = ["Typewriter","Wave","Arc"].includes(fx.effect) || fx.gradient || fx.exit==="Dissolve" ? [...word] : [word];
                let cursor = x;
                for (const [idx,part] of pieces.entries()) {
                    const w = ctx.measureText(part).width;
                    const local = ["Wave","Arc","Typewriter"].includes(fx.effect) ? p*pieces.length-idx : p;
                    if (fx.effect==="Typewriter" && local<0) break;
                    const pulse = Math.sin(Math.PI*Math.max(0, Math.min(1,local)));
                    ctx.save();
                    const lift = Math.max(fx.bounce,{Bounce:32,Wave:28,Float:14,Arc:58}[fx.effect]||0);
                    ctx.translate(cursor+w/2+(fx.effect==="Arc"?Math.sin(2*Math.PI*local)*12*(pulse>0):0),-pulse*lift*.8);
                    if(fx.exit==="Dissolve") {
                        const n=offset-word.length+idx;
                        ctx.translate(Math.sin(n*2.4)*22*outro,-(1+Math.cos(n*1.37)*.55)*46*outro);
                        ctx.scale(1-.75*outro,1-.75*outro);
                    }
                    const scale = 1+pulse*Math.max(fx.scale-100,fx.effect==="Pop"?16:0)/100;
                    ctx.scale(scale,scale);
                    if (fx.effect==="Spin") ctx.rotate(.32*pulse);
                    const ink = fx.gradient ? "rgb("+Math.round(255-130*(cursor+300)/600)+",250,232)" : "white";
                    const sweep = fx.effect==="Karaoke sweep";
                    ctx.fillStyle = (sweep ? p>=1 : active && !["None","Typewriter"].includes(fx.effect)) ? accent : ink;
                    ctx.shadowColor=accent;
                    ctx.shadowBlur=fx.glow*(active ? .19 : .08);
                    ctx.strokeStyle=accent;
                    ctx.lineWidth=7;
                    if (fx.double_outline) ctx.strokeText(part,-w/2,0);
                    ctx.strokeStyle="#11192b";
                    ctx.lineWidth=3;
                    ctx.strokeText(part,-w/2,0);
                    ctx.fillText(part,-w/2,0);
                    if (sweep && active) {
                        ctx.beginPath(); ctx.rect(-w/2,-42,p*w,84); ctx.clip();
                        ctx.fillStyle=accent;
                        ctx.fillText(part,-w/2,0);
                    }
                    ctx.restore();
                    cursor+=w;
                }
                if (fx.particles && active) {
                    ctx.save();ctx.fillStyle=accent;ctx.globalAlpha*=1-p;
                    for(let i=0;i<5;i++) {
                        ctx.fillRect(x+(i+1)*width/6+(i-2)*14*p,-22-p*(46+i%3*15),5,5);
                    }
                    ctx.restore();
                }
                x+=width+ctx.measureText(" ").width;
            }
            ctx.restore();
        }
        if (animate) frame=requestAnimationFrame(paint);
        else paint(start);
    }
    return replay;
}

function editor(node,name,[,spec]) {
    const defaults=JSON.parse(spec.default);
    let state={...defaults};
    const root=document.createElement("div");
    const panel=root.attachShadow({mode:"open"});
    panel.innerHTML=`
        <style>
            :host{display:block;color-scheme:dark}
            *{box-sizing:border-box}
            section{font:13px system-ui;color:#e4e9f3;background:#171a21;padding:12px;border-radius:10px}
            label,.row{display:flex;align-items:center;gap:8px;margin-bottom:8px}
            label span{width:92px}
            select,button{background:#292f3b;color:inherit;border:1px solid #3a4251;font:inherit;padding:5px;border-radius:5px}
            select,input[type=range]{min-width:0;flex:1}
            input,button,select{accent-color:#86dcc5;cursor:pointer}
            button:hover,select:hover{border-color:#86dcc5}
            output{width:58px;text-align:right;color:#abddda}
            canvas{width:100%;height:104px;border-radius:6px;background:linear-gradient(110deg,#132140,#195869 55%,#4f3565)}
            .toggles{display:flex;justify-content:space-between;font-size:12px}
            .toggles label{gap:2px}
            .row{justify-content:space-between;margin:6px 0 0}
            small{color:#acc2d6}
        </style>
        <section><div class="fields"></div><div class="toggles"></div>
        <canvas width="680" height="220"></canvas>
        <div class="row"><small>Motion sample · Run for final styling</small><button>▶ Replay</button></div></section>`;
    const find=s=>panel.querySelector(s);
    const replay=samplePlayer(find("canvas"),()=>state);
    find("button").onclick=()=>replay();
    const controls={};
    function refresh(animate = false) {
        for(const [key,control] of Object.entries(controls)) {
            if(key==="preset"){
                control.value=Object.keys(spec.presets).find(p=>Object.entries({...defaults,...spec.presets[p]}).every(([k,v])=>state[k]===v))||"Custom";
            } else if(control.type==="checkbox") control.checked=state[key];
            else {
                control.value=state[key];
                if(control.type==="range") control.nextSibling.value=state[key]+(key.endsWith("_ms")?" ms":key==="bounce"?" px":"%");
            }
        }
        replay(animate);
    }
    for(const [key,title] of Object.entries({preset:"Preset",entrance:"Entrance",in_ms:"Duration",effect:"Active word",
        scale:"Scale",bounce:"Bounce",glow:"Glow",exit:"Exit",out_ms:"Duration",
        double_outline:"Double outline",gradient:"Gradient",particles:"Particles"})) {
        const label=document.createElement("label");
        const items=key==="preset"?["Custom",...Object.keys(spec.presets)]:spec.choices[key];
        const control=document.createElement(items?"select":"input");
        controls[key]=control;
        control.setAttribute("aria-label",key);
        if(items) for(const item of items) control.add(new Option(item,item));
        else if(spec.ranges[key]) {
            const [min,max]=spec.ranges[key];
            Object.assign(control,{type:"range",min,max,step:key.endsWith("_ms")?10:1});
        } else control.type="checkbox";
        if(control.type==="checkbox"){
            label.append(control,title);
            find(".toggles").append(label);
        }else{
            const caption=document.createElement("span");caption.textContent=title;
            label.append(caption,control);
            if(!items) label.append(document.createElement("output"));
            find(".fields").append(label);
        }
        control.oninput=()=>{
            if(key==="preset") {
                if(control.value==="Custom") return;
                state={...defaults,...spec.presets[control.value]};
            } else state[key]=items?control.value:control.type==="checkbox"?control.checked:control.valueAsNumber;
            refresh(true);
            node.graph?.change();node.setDirtyCanvas(true,true);
        };
    }
    for(const event of ["pointerdown","mousedown","keydown"]) root.addEventListener(event,e=>e.stopPropagation());
    const widget=node.addDOMWidget(name,"TTS_EFFECTS_EDITOR",root,{
        serialize:true,hideOnZoom:false,getValue:()=>JSON.stringify(state),
        setValue(value){if(value){state={...defaults,...JSON.parse(value)};refresh();}},
        getMinHeight:()=>520,getHeight:()=>520,
    });
    widget.computeLayoutSize=()=>({minWidth:350,minHeight:520});
    widget.computeSize=width=>[Math.max(350,width),520];
    refresh();
    return {widget};
}

function importCaptions(node) {
    const input=document.createElement("input");
    input.type="file";input.accept=".ass,.srt";
    input.onchange=async()=>{
        const file=input.files[0];
        if(!file)return;
        const widget=node.widgets.find(w=>w.name==="srt");
        widget.value=await file.text();
        widget.callback?.(widget.value);
        node.graph?.change();node.setDirtyCanvas(true,true);
    };
    input.click();
}

app.registerExtension({
    name:"TTSAudioSuite.SubtitleEffects",
    getCustomWidgets(){return {TTS_EFFECTS_EDITOR:editor};},
    beforeRegisterNodeDef(type,data){
        if(data.name==="TTSSubtitleEffects")data.input.required.effects_json[0]="TTS_EFFECTS_EDITOR";
        if(data.name==="TTSSubtitleOverlay"){
            const original=type.prototype.getExtraMenuOptions;
            type.prototype.getExtraMenuOptions=function(_,options){
                const result=original?.apply(this,arguments);
                options.unshift({content:"Import subtitles (.srt / .ass)…",callback:()=>importCaptions(this)});
                return result;
            };
        }
    },
    nodeCreated(node){if(node.comfyClass==="TTSSubtitleEffects")node.setSize([385,570]);},
});
