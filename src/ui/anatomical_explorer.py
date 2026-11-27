"""Self-contained WebGL anatomical explorer embedded in the Streamlit home page."""

from __future__ import annotations

import html
import json

import streamlit as st


_REGIONS = {
    "Head": (0.50, 0.16, "The head contains the brain and sensory structures.", "What general information is available about headaches?"),
    "Chest": (0.50, 0.38, "The chest contains the lungs, heart, and other structures.", "What are common causes of chest discomfort?"),
    "Heart region": (0.55, 0.40, "The heart is one of several organs in the chest.", "What general information is available about heart health?"),
    "Lungs region": (0.43, 0.39, "The lungs are paired organs in the chest that support breathing.", "How do the lungs support breathing?"),
    "Abdomen": (0.50, 0.57, "The abdomen contains digestive organs and other structures.", "What general information is available about digestion?"),
    "Arms": (0.23, 0.42, "The arms include bones, joints, muscles, and nerves.", "What can cause general arm muscle soreness?"),
    "Legs": (0.50, 0.80, "The legs support movement and include bones, joints, and muscles.", "What helps support general leg mobility?"),
}

_REGION_TRANSLATIONS = {
    "हिन्दी": {
        "Head": ("सिर", "सिर में मस्तिष्क और इंद्रिय-संबंधी संरचनाएँ होती हैं।", "सिरदर्द के बारे में सामान्य जानकारी क्या है?"),
        "Chest": ("छाती", "छाती में फेफड़े, हृदय और अन्य संरचनाएँ होती हैं।", "सीने में असहजता के सामान्य कारण क्या हैं?"),
        "Heart region": ("हृदय क्षेत्र", "हृदय छाती में स्थित कई अंगों में से एक है।", "हृदय स्वास्थ्य के बारे में सामान्य जानकारी क्या है?"),
        "Lungs region": ("फेफड़ों का क्षेत्र", "फेफड़े छाती में स्थित जोड़ीदार अंग हैं और साँस लेने में मदद करते हैं।", "साँस लेने में फेफड़ों की क्या भूमिका है?"),
        "Abdomen": ("पेट", "पेट में पाचन अंग और अन्य संरचनाएँ होती हैं।", "पाचन के बारे में सामान्य जानकारी क्या है?"),
        "Arms": ("बाँहें", "बाँहों में हड्डियाँ, जोड़, मांसपेशियाँ और नसें होती हैं।", "बाँह की मांसपेशियों में सामान्य दर्द के कारण क्या हो सकते हैं?"),
        "Legs": ("पैर", "पैर चलने-फिरने में सहारा देते हैं और इनमें हड्डियाँ, जोड़ व मांसपेशियाँ होती हैं।", "पैरों की सामान्य गतिशीलता में क्या मदद करता है?"),
    },
    "Hinglish": {
        "Head": ("Sir", "Sir mein brain aur senses se judi structures hoti hain.", "Headache ke baare mein general jaankari kya hai?"),
        "Chest": ("Chest", "Chest mein lungs, heart aur doosri structures hoti hain.", "Chest discomfort ke common causes kya hain?"),
        "Heart region": ("Heart region", "Heart chest mein maujood kai organs mein se ek hai.", "Heart health ke baare mein general information kya hai?"),
        "Lungs region": ("Lungs region", "Lungs chest mein paired organs hain jo breathing mein madad karte hain.", "Breathing mein lungs ka kya role hai?"),
        "Abdomen": ("Pet", "Pet mein digestive organs aur doosri structures hoti hain.", "Digestion ke baare mein general information kya hai?"),
        "Arms": ("Arms", "Arms mein bones, joints, muscles aur nerves hote hain.", "Arm muscle soreness ke common causes kya ho sakte hain?"),
        "Legs": ("Legs", "Legs movement ko support karte hain; inmein bones, joints aur muscles hote hain.", "Leg mobility ko support karne ke liye kya madadgar hai?"),
    },
}

_COPY = {
    "English": {
        "brand": "MEDDRIFTGUARD / ANATOMICAL EXPLORER", "badge": "INTERACTIVE 3D MODEL",
        "hint": "Drag to rotate · Scroll or use controls to zoom", "disclaimer": "EDUCATIONAL MODEL · NOT A MEDICAL SCAN",
        "pause": "Pause rotation", "resume": "Resume rotation", "reset": "Reset view",
        "front": "Front view", "side": "Side view", "example": "Example:",
        "example_hint": "Example health-information question:", "open_chat": "Open Health Chat to enter it.",
        "fallback": "3D rendering is unavailable in this browser. Try enabling WebGL or using a supported browser.",
        "alt": "Interactive educational 3D anatomical explorer. This illustration does not diagnose.",
    },
    "हिन्दी": {
        "brand": "MEDDRIFTGUARD / शारीरिक संरचना परिचय", "badge": "इंटरैक्टिव 3D मॉडल",
        "hint": "घुमाने के लिए खींचें · ज़ूम के लिए स्क्रॉल या बटन दबाएँ", "disclaimer": "शैक्षिक मॉडल · चिकित्सा जाँच नहीं",
        "pause": "घुमाव रोकें", "resume": "घुमाव जारी रखें", "reset": "दृश्य रीसेट करें",
        "front": "सामने का दृश्य", "side": "पार्श्व दृश्य", "example": "उदाहरण:",
        "example_hint": "उदाहरण स्वास्थ्य प्रश्न:", "open_chat": "इसे पूछने के लिए Health Chat खोलें।",
        "fallback": "इस ब्राउज़र में 3D दृश्य उपलब्ध नहीं है। WebGL सक्षम करें या समर्थित ब्राउज़र आज़माएँ।",
        "alt": "शैक्षिक इंटरैक्टिव 3D शरीर संरचना मॉडल। यह निदान नहीं करता।",
    },
    "Hinglish": {
        "brand": "MEDDRIFTGUARD / ANATOMICAL EXPLORER", "badge": "INTERACTIVE 3D MODEL",
        "hint": "Rotate ke liye drag karein · Zoom ke liye scroll ya buttons use karein", "disclaimer": "EDUCATIONAL MODEL · MEDICAL SCAN NAHI",
        "pause": "Rotation rokein", "resume": "Rotation jaari karein", "reset": "View reset karein",
        "front": "Front view", "side": "Side view", "example": "Example:",
        "example_hint": "Example health question:", "open_chat": "Poochhne ke liye Health Chat kholen.",
        "fallback": "Is browser mein 3D rendering available nahi hai. WebGL enable karein ya supported browser try karein.",
        "alt": "Interactive educational 3D body model. Yeh diagnosis nahi karta.",
    },
}


def render_anatomical_explorer(
    theme: str = "System", language: str = "English", height: int = 480
) -> None:
    """Render a lightweight procedural 3D silhouette without remote assets or CDN calls."""
    copy = _COPY.get(language, _COPY["English"])
    localized_regions = _REGION_TRANSLATIONS.get(language, {})
    region_data = [
        {
            "name": localized_regions.get(name, (name, description, question))[0],
            "x": x,
            "y": y,
            "description": localized_regions.get(name, (name, description, question))[1],
            "question": localized_regions.get(name, (name, description, question))[2],
        }
        for name, (x, y, description, question) in _REGIONS.items()
    ]
    region_json = json.dumps(region_data).replace("<", "\\u003c")
    copy_json = json.dumps(copy, ensure_ascii=False).replace("<", "\\u003c")
    st.iframe(
        f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{{box-sizing:border-box}}body{{margin:0;background:transparent;font:13px/1.4 system-ui,-apple-system,Segoe UI,sans-serif}}
.shell{{--bg:#edf2e8;--surface:#fafcf6;--ink:#25382e;--muted:#637568;--border:#cbd8cb;--halo:#d8e8d8;color:var(--ink);height:{height-8}px;position:relative;overflow:hidden;border:1px solid var(--border);border-radius:18px;background:radial-gradient(ellipse at 50% 42%,var(--halo) 0,transparent 55%),var(--bg)}}
.shell[data-theme="dark"]{{--bg:#062d25;--surface:#0b3a30;--ink:#eaf3e8;--muted:#b2c7b7;--border:#315c4b;--halo:#174638}}
@media(prefers-color-scheme:dark){{.shell[data-theme="system"]{{--bg:#062d25;--surface:#0b3a30;--ink:#eaf3e8;--muted:#b2c7b7;--border:#315c4b;--halo:#174638}}}}
.top{{position:absolute;z-index:2;left:16px;right:16px;top:13px;display:flex;justify-content:space-between;gap:8px;align-items:center;pointer-events:none}}
.brand{{font-size:10px;font-weight:800;letter-spacing:.13em;color:#4bc796}}.pill{{border:1px solid var(--border);border-radius:30px;padding:4px 8px;background:color-mix(in srgb,var(--surface) 88%,transparent);color:var(--muted);font-size:9px;letter-spacing:.08em}}
canvas{{width:100%;height:100%;display:block;touch-action:none;cursor:grab}}canvas:active{{cursor:grabbing}}
.controls{{position:absolute;z-index:2;left:12px;right:12px;bottom:12px;display:flex;flex-wrap:wrap;justify-content:center;gap:6px}}
button{{font:600 11px system-ui;color:var(--ink);border:1px solid var(--border);background:color-mix(in srgb,var(--surface) 94%,transparent);border-radius:9px;padding:7px 10px;cursor:pointer;box-shadow:0 3px 12px #0018}}
button:hover,button:focus-visible{{border-color:#50c592;outline:2px solid #50c59255;outline-offset:1px}}
.info{{position:absolute;z-index:3;right:12px;top:48px;width:min(190px,48%);padding:11px;border:1px solid var(--border);border-radius:13px;background:var(--surface);box-shadow:0 8px 26px #0018;display:none}}
.info.show{{display:block}}.info b{{font-size:13px}}.info p{{color:var(--muted);font-size:11px;margin:6px 0}}.info button{{width:100%;color:#087f89;border-color:#55c1c5}}
.hint{{position:absolute;z-index:2;left:14px;top:42px;color:var(--muted);font-size:10px;max-width:145px;pointer-events:none}}
.disclaimer{{position:absolute;z-index:2;right:14px;bottom:54px;color:var(--muted);font-size:9px;text-align:right;pointer-events:none}}
.fallback{{position:absolute;inset:0;display:none;place-items:center;text-align:center;color:var(--muted);padding:30px}}
@media(max-width:520px){{.shell{{height:{height-30}px}}.pill{{display:none}}.info{{width:48%;top:44px}}button{{padding:7px 8px}}}}
@media(prefers-reduced-motion:reduce){{*{{scroll-behavior:auto!important}}}}
</style></head><body><div class="shell" data-theme="{theme.lower()}" id="shell">
<div class="top"><span class="brand">{html.escape(copy['brand'])}</span><span class="pill">{html.escape(copy['badge'])}</span></div>
<div class="hint">{html.escape(copy['hint'])}</div><canvas id="scene" aria-label="{html.escape(copy['alt'], quote=True)}"></canvas>
<div class="info" id="info" aria-live="polite"><b id="regionName"></b><p id="regionDescription"></p><button id="askButton" type="button"></button></div>
<div class="disclaimer">{html.escape(copy['disclaimer'])}</div>
<div class="fallback" id="fallback">{html.escape(copy['fallback'])}</div>
<div class="controls"><button id="toggle" type="button">{html.escape(copy['pause'])}</button><button id="reset" type="button">{html.escape(copy['reset'])}</button><button id="zoomIn" type="button" aria-label="Zoom in">＋</button><button id="zoomOut" type="button" aria-label="Zoom out">−</button><button id="front" type="button">{html.escape(copy['front'])}</button><button id="side" type="button">{html.escape(copy['side'])}</button></div>
</div><script>
(()=>{{
const canvas=document.getElementById('scene'),gl=canvas.getContext('webgl',{{alpha:true,antialias:true,powerPreference:'low-power'}});
if(!gl){{canvas.style.display='none';document.getElementById('fallback').style.display='grid';return}}
const regions={region_json};
const copy={copy_json};
const vs=`attribute vec3 p;attribute vec3 n;uniform mat4 mvp;uniform mat4 model;varying float light;varying vec3 pos;void main(){{vec3 nn=normalize(mat3(model)*n);light=.36+.64*max(dot(nn,normalize(vec3(-.4,.7,1.0))),0.0);pos=(model*vec4(p,1.0)).xyz;gl_Position=mvp*vec4(p,1.0);}}`;
const fs=`precision mediump float;uniform vec3 tint;uniform float alpha;uniform float scanY;uniform float selected;uniform vec3 target;varying float light;varying vec3 pos;void main(){{float band=exp(-abs(pos.y-scanY)*12.0)*.34;float pulse=.94+.06*sin(scanY*9.0);vec3 col=tint*(light*pulse+band);float hi=selected*exp(-distance(pos,target)*7.0);col=mix(col,vec3(.2,1.0,1.0),hi*.88);gl_FragColor=vec4(col,alpha);}}`;
function shader(type,src){{let s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s}}
try{{const prog=gl.createProgram();gl.attachShader(prog,shader(gl.VERTEX_SHADER,vs));gl.attachShader(prog,shader(gl.FRAGMENT_SHADER,fs));gl.linkProgram(prog);if(!gl.getProgramParameter(prog,gl.LINK_STATUS))throw Error('link');gl.useProgram(prog);
const loc={{p:gl.getAttribLocation(prog,'p'),n:gl.getAttribLocation(prog,'n'),mvp:gl.getUniformLocation(prog,'mvp'),model:gl.getUniformLocation(prog,'model'),tint:gl.getUniformLocation(prog,'tint'),alpha:gl.getUniformLocation(prog,'alpha'),scan:gl.getUniformLocation(prog,'scanY'),sel:gl.getUniformLocation(prog,'selected'),target:gl.getUniformLocation(prog,'target')}};
const sph=[];function sphere(cx,cy,cz,rx,ry,rz,seg=24,rings=16){{let v=[],ix=[];for(let j=0;j<=rings;j++){{let t=j*Math.PI/rings;for(let i=0;i<=seg;i++){{let q=i*2*Math.PI/seg,x=Math.sin(t)*Math.cos(q),y=Math.cos(t),z=Math.sin(t)*Math.sin(q);v.push(x*rx,y*ry,z*rz,x,y,z)}}}}for(let j=0;j<rings;j++)for(let i=0;i<seg;i++){{let a=j*(seg+1)+i,b=a+seg+1;ix.push(a,b,a+1,b,b+1,a+1)}}sph.push({{v:new Float32Array(v),ix:new Uint16Array(ix),center:[cx,cy,cz]}})}}
function capsule(ax,ay,az,bx,by,bz,r,segments=16){{const mid=[(ax+bx)/2,(ay+by)/2,(az+bz)/2],len=Math.hypot(bx-ax,by-ay,bz-az),mesh=[];let v=[],ix=[],rings=12;for(let j=0;j<=rings;j++){{let t=j/rings,yy=(t-.5)*len;for(let i=0;i<=segments;i++){{let a=i*2*Math.PI/segments;v.push(Math.cos(a)*r,yy,Math.sin(a)*r,Math.cos(a),0,Math.sin(a))}}}}for(let j=0;j<rings;j++)for(let i=0;i<segments;i++){{let a=j*(segments+1)+i,b=a+segments+1;ix.push(a,b,a+1,b,b+1,a+1)}}let angle=Math.atan2(bx-ax,by-ay);sph.push({{v:new Float32Array(v),ix:new Uint16Array(ix),center:mid,angle}});sphere(ax,ay,az,r,r,r,12,8);sphere(bx,by,bz,r,r,r,12,8)}}
function orbit(radius,tube,y,angle=0){{let v=[],ix=[],around=48,side=6;for(let i=0;i<=around;i++){{let a=i*2*Math.PI/around;for(let j=0;j<=side;j++){{let b=j*2*Math.PI/side,c=Math.cos(b),s=Math.sin(b);v.push((radius+tube*c)*Math.cos(a),tube*s,(radius+tube*c)*Math.sin(a),c*Math.cos(a),s,c*Math.sin(a))}}}}for(let i=0;i<around;i++)for(let j=0;j<side;j++){{let a=i*(side+1)+j,b=a+side+1;ix.push(a,b,a+1,b,b+1,a+1)}}sph.push({{v:new Float32Array(v),ix:new Uint16Array(ix),center:[0,y,0],angle}})}}
// Original procedural, anatomy-inspired mesh made from shaded 3D primitives (not a scan/model).
sphere(0,1.55,0,.23,.29,.20);sphere(0,1.18,0,.13,.12,.13);sphere(0,.90,0,.34,.38,.20);sphere(0,.53,0,.29,.18,.18);
capsule(-.32,1.12,0,-.63,.78,0,.105);capsule(-.63,.78,0,-.74,.42,.02,.075);capsule(.32,1.12,0,.63,.78,0,.105);capsule(.63,.78,0,.74,.42,.02,.075);
capsule(-.16,.42,0,-.19,-.12,0,.14);capsule(-.19,-.12,0,-.2,-.78,.02,.105);capsule(.16,.42,0,.19,-.12,0,.14);capsule(.19,-.12,0,.2,-.78,.02,.105);
orbit(.68,.012,.52);orbit(.86,.007,.52,.72);
let rot=0,tilt=.04,zoom=4.7,auto=true,drag=null,start=null,selected='',last=performance.now(),scan=-1.1;
function mul(a,b){{let o=new Float32Array(16);for(let c=0;c<4;c++)for(let r=0;r<4;r++)o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];return o}}
function persp(fov,aspect,near,far){{let f=1/Math.tan(fov/2),nf=1/(near-far);return new Float32Array([f/aspect,0,0,0,0,f,0,0,0,0,(far+near)*nf,-1,0,0,2*far*near*nf,0])}}
function rotY(a){{return new Float32Array([Math.cos(a),0,-Math.sin(a),0,0,1,0,0,Math.sin(a),0,Math.cos(a),0,0,0,0,1])}}
function rotX(a){{return new Float32Array([1,0,0,0,0,Math.cos(a),Math.sin(a),0,0,-Math.sin(a),Math.cos(a),0,0,0,0,1])}}
function trans(x,y,z){{return new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,x,y,z,1])}}
function scale(x,y,z){{return new Float32Array([x,0,0,0,0,y,0,0,0,0,z,0,0,0,0,1])}}
function resize(){{let d=Math.min(devicePixelRatio||1,1.5),w=canvas.clientWidth,h=canvas.clientHeight;if(canvas.width!==w*d||canvas.height!==h*d){{canvas.width=w*d;canvas.height=h*d;gl.viewport(0,0,canvas.width,canvas.height)}}}}
function drawMesh(mesh,base){{let model=mul(mul(base,trans(...mesh.center)),mesh.angle?rotZ(mesh.angle):new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]));gl.bindBuffer(gl.ARRAY_BUFFER,mesh.vbo);gl.enableVertexAttribArray(loc.p);gl.vertexAttribPointer(loc.p,3,gl.FLOAT,false,24,0);gl.enableVertexAttribArray(loc.n);gl.vertexAttribPointer(loc.n,3,gl.FLOAT,false,24,12);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,mesh.ibo);gl.uniformMatrix4fv(loc.model,false,model);gl.uniformMatrix4fv(loc.mvp,false,mul(persp(.72,canvas.width/canvas.height,.1,30),mul(trans(0,-.45,-zoom),model)));gl.uniform1f(loc.scan,scan);gl.uniform1f(loc.alpha,.94);gl.uniform1f(loc.selected,selected?1:0);let r=regions.find(a=>a.name===selected);let t=r?[(r.x-.5)*2.5,1.95-r.y*3.1,0]:[99,99,99];gl.uniform3f(loc.target,...t);gl.uniform3f(loc.tint,.19,.69,.76);gl.drawElements(gl.TRIANGLES,mesh.ix.length,gl.UNSIGNED_SHORT,0)}}
function rotZ(a){{return new Float32Array([Math.cos(a),Math.sin(a),0,0,-Math.sin(a),Math.cos(a),0,0,0,0,1,0,0,0,0,1])}}
function project(x,y,z){{let m=mul(persp(.72,canvas.width/canvas.height,.1,30),mul(trans(0,-.45,-zoom),mul(rotX(tilt),mul(rotY(rot),new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1])))));let X=m[0]*x+m[4]*y+m[8]*z+m[12],Y=m[1]*x+m[5]*y+m[9]*z+m[13],W=m[3]*x+m[7]*y+m[11]*z+m[15];return[(X/W*.5+.5)*canvas.width,(.5-Y/W*.5)*canvas.height]}}
function frame(now){{resize();let dt=Math.min((now-last)/1000,.05);last=now;if(auto)rot+=dt*.22;scan+=dt*.48;if(scan>1.25)scan=-1.25;gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);let base=mul(rotX(tilt),rotY(rot));for(const m of sph)drawMesh(m,base);requestAnimationFrame(frame)}}
canvas.addEventListener('pointerdown',e=>{{drag=[e.clientX,e.clientY];start=[...drag];canvas.setPointerCapture(e.pointerId)}});canvas.addEventListener('pointermove',e=>{{if(drag){{rot+=(e.clientX-drag[0])*.009;tilt=Math.max(-.35,Math.min(.35,tilt+(e.clientY-drag[1])*.006));drag=[e.clientX,e.clientY]}}}});canvas.addEventListener('pointerup',e=>{{if(!drag)return;let dx=e.clientX-start[0],dy=e.clientY-start[1];drag=null;start=null;if(Math.hypot(dx,dy)<8){{let r=canvas.getBoundingClientRect(),x=(e.clientX-r.left)*canvas.width/r.width,y=(e.clientY-r.top)*canvas.height/r.height;let found=regions.map(a=>{{let p=project((a.x-.5)*2.5,1.95-a.y*3.1,0);return[a,Math.hypot((p[0]-x)*.85,p[1]-y)]}}).sort((a,b)=>a[1]-b[1])[0];if(found&&found[1]<Math.min(canvas.width,canvas.height)*.14)show(found[0])}}}});canvas.addEventListener('wheel',e=>{{e.preventDefault();zoom=Math.max(2.7,Math.min(5.5,zoom+e.deltaY*.003))}},{{passive:false}});
function show(r){{selected=r.name;document.getElementById('regionName').textContent=r.name;document.getElementById('regionDescription').textContent=r.description;document.getElementById('askButton').textContent=copy.example+' '+r.question;document.getElementById('info').classList.add('show')}}
document.getElementById('askButton').onclick=()=>{{let q=regions.find(r=>r.name===selected)?.question;if(q)document.getElementById('regionDescription').textContent=copy.example_hint+' '+q+' '+copy.open_chat}};
document.getElementById('toggle').onclick=e=>{{auto=!auto;e.target.textContent=auto?copy.pause:copy.resume}};document.getElementById('reset').onclick=()=>{{rot=0;tilt=.04;zoom=4.7;selected='';document.getElementById('info').classList.remove('show')}};document.getElementById('zoomIn').onclick=()=>zoom=Math.max(3.8,zoom-.25);document.getElementById('zoomOut').onclick=()=>zoom=Math.min(6.5,zoom+.25);document.getElementById('front').onclick=()=>rot=0;document.getElementById('side').onclick=()=>rot=Math.PI/2;
if(matchMedia('(prefers-reduced-motion: reduce)').matches)auto=false;sph.forEach(m=>{{m.vbo=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,m.vbo);gl.bufferData(gl.ARRAY_BUFFER,m.v,gl.STATIC_DRAW);m.ibo=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,m.ibo);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,m.ix,gl.STATIC_DRAW)}});let running=false;new IntersectionObserver(entries=>{{if(entries[0].isIntersecting&&!running){{running=true;requestAnimationFrame(frame)}}else if(!entries[0].isIntersecting)running=false}}).observe(document.getElementById('shell'));
}}catch(error){{canvas.style.display='none';document.getElementById('fallback').style.display='grid'}}
}})();
</script></body></html>""",
        height=height,
        alt="Interactive educational 3D anatomical explorer. This illustration does not diagnose.",
    )
