"""Build a full-window WebGL2 explorer from test or training PCA points.

The test HTML embeds its million points and opens offline. Training points
are exported in ten class-wise binary chunks, served locally over HTTP.
"""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GDS-ParT | __COUNT__ __SPLIT__ jet latent space</title>
<style>
@font-face{font-family:"IBM Plex Sans";src:url(data:font/woff2;base64,__SANS_REG__) format("woff2");
  font-style:normal;font-weight:400;font-display:swap}
@font-face{font-family:"IBM Plex Sans";src:url(data:font/woff2;base64,__SANS_MED__) format("woff2");
  font-style:normal;font-weight:500;font-display:swap}
@font-face{font-family:"IBM Plex Mono";src:url(data:font/woff2;base64,__MONO_REG__) format("woff2");
  font-style:normal;font-weight:400;font-display:swap}
*{box-sizing:border-box}html,body{height:100%;margin:0;overflow:hidden}
body{background:#121516;color:#eceeea;font-family:"IBM Plex Sans",system-ui,sans-serif}
button,select{font:inherit}button:focus-visible,select:focus-visible,canvas:focus-visible,summary:focus-visible{
outline:2px solid #e8ce72;outline-offset:3px}
#space,#axes{position:fixed;inset:0;width:100vw;height:100dvh;display:block}
#space{cursor:grab;touch-action:none}#space:active{cursor:grabbing}
#axes{pointer-events:none}
.over{position:fixed;z-index:2;background:#1a2021;border:1px solid #536061;color:#eceeea}
.intro{left:16px;top:16px;padding:12px 14px;max-width:min(350px,calc(100vw - 32px))}
.name{font-size:20px;line-height:1.15;letter-spacing:-.01em;font-weight:500}
.sub,.caption,.status,.meta{font-family:"IBM Plex Mono",monospace;font-size:11px;line-height:1.6}
.sub{color:#bdc7c5;margin-top:5px}.status{color:#e8ce72;margin-top:7px;white-space:pre-line}
details.key{right:16px;top:16px;width:222px;max-width:calc(100vw - 32px)}
details.compare{left:16px;bottom:40px;width:270px;max-width:calc(100vw - 32px)}
summary{cursor:pointer;list-style:none;padding:10px 12px;font-size:12px}
summary::-webkit-details-marker{display:none}summary::after{content:" +";color:#e8ce72}
details[open] summary::after{content:" −"}
.key-body,.compare-body{border-top:1px solid #536061;padding:8px 11px 12px}
.class{width:100%;display:flex;gap:8px;align-items:center;text-align:left;background:none;border:0;
  color:#eceeea;padding:5px 3px;cursor:pointer;font-size:12px}
.class:hover,.class[aria-pressed=true]{color:#fff;background:#303a39}
.class[aria-pressed=false]{opacity:.48}
.dot{width:9px;height:9px;background:var(--color);border-radius:50%;flex:none}
.code{min-width:36px;font:11px "IBM Plex Mono",monospace}
.semantic{color:#bac5bf;font-size:10px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.class b{margin-left:auto;font-size:10px;font-weight:400;font-family:"IBM Plex Mono",monospace;color:#b8c2bd}
.row{display:flex;gap:7px;margin-top:8px}
.small{background:#283131;border:1px solid #74817d;color:#eceeea;padding:6px 9px;
  cursor:pointer;font-size:11px}
.small:hover,.small[aria-pressed=true]{border-color:#e8ce72;color:#e8ce72}
.small:active{background:#4b5752}
.compare-body label{display:block;color:#bdc7c5;font-size:11px;margin:6px 0}
select{width:100%;background:#283131;color:#f5f5ee;border:1px solid #74817d;
padding:5px 6px;margin-top:3px;font-size:12px}
#distance{font-size:26px;font-weight:500;margin:10px 0 2px}
.meta{color:#bdc7c5}
.toolbar{right:16px;bottom:40px;display:flex;gap:6px;padding:7px}
.zoom-btn{min-width:36px;min-height:36px;padding:0;border-color:#d99066;font-size:21px;line-height:1}
.zoom-value{align-self:center;min-width:35px;text-align:center;color:#eceeea;
  font:11px "IBM Plex Mono",monospace}
.caption{position:fixed;left:16px;right:16px;bottom:9px;color:#bdc7c5;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;pointer-events:none}
#hit{position:fixed;z-index:3;display:none;background:#f1eee8;color:#232923;padding:7px 9px;
border:1px solid #abb8aa;pointer-events:none;font:11px/1.5 "IBM Plex Mono",monospace}
@media(max-width:670px){.intro{padding:9px 10px}.name{font-size:19px}
  .sub,.status,.caption{font-size:10px}details.key{top:116px;width:175px}
  details.compare{bottom:100px;width:210px}.toolbar{bottom:42px}
  .toolbar .small{padding:5px 6px}.caption{bottom:6px}}
</style></head>
<body>
<canvas id="space" tabindex="0" aria-label="__SCOPE__ __COUNT__ __SPLIT__ jets as a rotatable WebGL 3D PCA point cloud"></canvas>
<canvas id="axes" aria-hidden="true"></canvas>
<div class="over intro"><div class="name">Jet latent space</div>
  <div class="sub" id="description">__SCOPE__ __COUNT__ __SPLIT__ jets · __PER_CLASS__ per class · 128D CLS → 3D PCA</div>
  <div class="status" id="status">Decoding and uploading points…</div></div>
<details class="over key" id="key" open><summary>Jet classes · filter</summary>
  <div class="key-body"><div id="classes"></div><div class="row">
    <button class="small" id="show-all" type="button">All</button>
    <button class="small" id="clear" type="button">None</button>
  </div></div></details>
<details class="over compare" id="compare"><summary>Class centers in 128D</summary>
  <div class="compare-body"><label>Class A <select id="a"></select></label>
    <label>Class B <select id="b"></select></label>
    <div id="distance"></div><div class="meta">Euclidean distance between class means in the original 128D CLS space.</div>
    <div class="meta" id="projected"></div>
    <div class="meta">Center distance does not measure overlap or accuracy.</div>
  </div></details>
<div class="over toolbar"><button class="small zoom-btn" id="zoom-out" type="button"
  aria-label="Zoom out" title="Zoom out (−)">−</button>
  <span class="zoom-value" id="zoom-value" aria-live="polite"></span>
  <button class="small zoom-btn" id="zoom-in" type="button"
    aria-label="Zoom in" title="Zoom in (+)">+</button>
  <button class="small" id="orbit" aria-pressed="false" type="button">Orbit</button>
  <button class="small" id="reset" type="button">Reset</button></div>
<div class="caption" id="caption">Drag to rotate · +/−, scroll or pinch to zoom · click a point for its __SPLIT__-cache index.
  Points can overlap on screen; PCA loses information.</div>
<div id="hit"></div>
<script id="metadata" type="application/json">__META__</script>
<script id="font-license" type="application/json">__LICENSE__</script>
<script id="coords" type="application/octet-stream">__XYZ__</script>
<script id="predictions" type="application/octet-stream">__PRED__</script>
<script id="density" type="application/octet-stream">__DENSITY__</script>
<script>
"use strict";
const m=JSON.parse(document.getElementById("metadata").textContent);
const N=m.n_jets, classSize=m.counts_per_class[0], labels=m.classes,
  status=document.getElementById("status");
const canvas=document.getElementById("space"), overlay=document.getElementById("axes"),
  overlay2d=overlay.getContext("2d"), hit=document.getElementById("hit");
const gl=canvas.getContext("webgl2",{antialias:false,preserveDrawingBuffer:false});
if(!gl){status.textContent="WebGL2 is required; try a current Chrome, Edge, or Firefox browser.";
  throw new Error("WebGL2 is required");}
const color=["#d4ccb4","#e5ac72","#cb7c69","#e8ce72","#a4c868",
  "#60b29b","#6fa5d7","#9a8dd1","#c688b3","#91b9c1"];
const meaning=["QCD jets","H → bb","H → cc","H → gg","H → 4q",
  "H → WW → qqℓ","Z → qq","W → qq","top → bqq","top → bℓν"];
const numberFormat=new Intl.NumberFormat("en-US");
const defaultZoom=()=>innerWidth<670?(N>1_000_000?1:1.5):2.8;
const visible=Array(10).fill(true), camera={yaw:-.74,pitch:.28,zoom:defaultZoom(),orbit:false};
if(innerWidth<670)document.getElementById("key").open=false;
document.getElementById("description").textContent=
  `${m.source_n_jets?`${numberFormat.format(N)} of ${numberFormat.format(m.source_n_jets)} selected`:
    `All ${numberFormat.format(N)}`} `+
  `${m.split==="train"?"simulated training":"held-out test"} jets · `+
  `${numberFormat.format(classSize)}/class · ${m.pca_fit_n_jets?"10M-fit ":""}PCA ${(m.retained*100).toFixed(1)}%`;
if(m.split==="train")document.getElementById("caption").textContent=
  "Drag to rotate · +/−, scroll or pinch to zoom · click for original training-cache index. In-sample projection, not physical space.";
const center=[0,0,0];
const extent=Math.max(...m.xyz_bounds.flat().map(Math.abs))*1.03;
const shaderVertex=`#version 300 es
precision highp float; precision highp int;
layout(location=0) in vec3 a_position;
layout(location=1) in float a_density;
uniform vec3 u_center; uniform float u_extent,u_yaw,u_pitch,u_zoom,u_aspect;
uniform int u_mask,u_selected,u_class; uniform bool u_pick,u_preview;
flat out uint v_id; flat out int v_cls; out float v_depth;
out float v_density;
void main(){
  int id=gl_VertexID;
  int cls=u_preview?u_class:id/__CLASS_SIZE__;
  int rawId=u_preview?-1:id;
  v_id=uint(rawId);v_cls=cls;v_density=a_density;
  if((u_mask & (1<<cls))==0){gl_Position=vec4(3.,3.,1.,1.);gl_PointSize=0.;return;}
  vec3 p=(a_position-u_center)/u_extent;
  float cy=cos(u_yaw),sy=sin(u_yaw),cp=cos(u_pitch),sp=sin(u_pitch);
  float xx=p.x*cy-p.y*sy,yy=p.x*sy+p.y*cy;
  float vert=p.z*cp-yy*sp,depth=p.z*sp+yy*cp;
  float scale=u_zoom*1.7/(3.8-depth);
  gl_Position=vec4(xx*scale/u_aspect,vert*scale,-depth/4.,1.);
  gl_PointSize=u_pick?9.:(u_preview?clamp(3.4*scale,2.5,6.):
    rawId==u_selected?12.:max(2.0,3.8*scale));
  v_depth=depth;
}`;
const shaderFragment=`#version 300 es
precision highp float;precision highp int;
flat in uint v_id;flat in int v_cls;in float v_depth,v_density;
uniform bool u_pick,u_preview;uniform int u_selected;
out vec4 outColor;
void main(){
  vec2 q=gl_PointCoord*2.-1.;if(dot(q,q)>1.)discard;
  if(u_pick){
    uint id=v_id+1u;
    outColor=vec4(float(id&255u)/255.,float((id>>8u)&255u)/255.,
                  float((id>>16u)&255u)/255.,1.);return;
  }
  vec3 palette[10]=vec3[10](
    vec3(.831,.800,.706),vec3(.898,.675,.447),vec3(.796,.486,.412),
    vec3(.910,.808,.447),vec3(.643,.784,.408),vec3(.376,.698,.608),
    vec3(.435,.647,.843),vec3(.604,.553,.820),vec3(.776,.533,.702),
    vec3(.569,.725,.757));
  float brightness=clamp(.83+v_depth*.12,.67,1.);
  if(int(v_id)==u_selected){
    outColor=vec4(mix(vec3(.96,.93,.84),palette[v_cls],.45),1.);return;
  }
  outColor=vec4(palette[v_cls]*brightness,u_preview?1.:.64);
}`;
function compile(type,source){
  const shader=gl.createShader(type);gl.shaderSource(shader,source);gl.compileShader(shader);
  if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))
    throw new Error(gl.getShaderInfoLog(shader));
  return shader;
}
const program=gl.createProgram();
gl.attachShader(program,compile(gl.VERTEX_SHADER,shaderVertex));
gl.attachShader(program,compile(gl.FRAGMENT_SHADER,shaderFragment));gl.linkProgram(program);
if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw new Error(gl.getProgramInfoLog(program));
gl.useProgram(program);
const u=Object.fromEntries(["center","extent","yaw","pitch","zoom","aspect","mask","selected","pick","preview","class"]
  .map(k=>[k,gl.getUniformLocation(program,"u_"+k)]));
const buffer=gl.createBuffer(),vao=gl.createVertexArray();gl.bindVertexArray(vao);
gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.bufferData(gl.ARRAY_BUFFER,N*3*4,gl.STATIC_DRAW);
gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,3,gl.FLOAT,false,0,0);
const densityOffsets=[0];
for(const count of m.density_counts)densityOffsets.push(densityOffsets.at(-1)+count);
const previewVao=gl.createVertexArray(), previewBuffer=gl.createBuffer();
gl.bindVertexArray(previewVao);gl.bindBuffer(gl.ARRAY_BUFFER,previewBuffer);
gl.bufferData(gl.ARRAY_BUFFER,densityOffsets.at(-1)*16,gl.STATIC_DRAW);
gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,3,gl.FLOAT,false,16,0);
gl.enableVertexAttribArray(1);gl.vertexAttribPointer(1,1,gl.FLOAT,false,16,12);
gl.disable(gl.DITHER);
const target=gl.createFramebuffer(),colorTarget=gl.createTexture(),depthTarget=gl.createRenderbuffer();
let loaded=0, selection=-1, prediction=null, sourceIndices=null,
  needDraw=true, pointer=null, pinchDistance=0;
let cursor=null;
let motionUntil=0,lastDrawPreview=false,loading=true,loadError=null;
const pointers=new Map();
function setZoom(value){
  camera.zoom=Math.max(.55,Math.min(8,value));
  document.getElementById("zoom-value").textContent=camera.zoom.toFixed(1)+"×";
  motionUntil=performance.now()+250;needDraw=true;
}
setZoom(camera.zoom);
function updateStatus(preview=false){
  if(loadError){status.textContent="Load error: "+loadError;return;}
  const drawn=visible.reduce((count,on,i)=>count+(on?
    Math.max(0,Math.min(classSize,loaded-i*classSize)):0),0);
  const cells=visible.reduce((count,on,i)=>count+(on&&loaded>=(i+1)*classSize?
    m.density_counts[i]:0),0);
  status.textContent=`${numberFormat.format(loaded)} / ${numberFormat.format(N)} loaded · `+
    `${numberFormat.format(drawn)} active\n`+
    (preview?`MOVING / ${numberFormat.format(cells)} cells summarize ${numberFormat.format(drawn)} jets`:
      "STILL / individual jets; pixels overlap");
}
function drawPoints(preview=false){
  for(let cls=0;cls<10;cls++){
    if(!visible[cls])continue;
    const count=Math.max(0,Math.min(classSize,loaded-cls*classSize));
    if(count&&(!preview||count===classSize)){
      if(preview)gl.uniform1i(u.class,cls);
      gl.drawArrays(gl.POINTS,preview?densityOffsets[cls]:cls*classSize,
        preview?m.density_counts[cls]:count);
    }
  }
}
function uploadDensity(bytes,cls){
  if(bytes.byteLength!==m.density_counts[cls]*16)
    throw new Error(`Incomplete density cells for class ${cls}`);
  gl.bindBuffer(gl.ARRAY_BUFFER,previewBuffer);
  gl.bufferSubData(gl.ARRAY_BUFFER,densityOffsets[cls]*16,bytes);
}
function resize(){
  const dpr=Math.min(devicePixelRatio||1,2),w=Math.round(innerWidth*dpr),h=Math.round(innerHeight*dpr);
  canvas.width=overlay.width=w;canvas.height=overlay.height=h;
  canvas.style.width=overlay.style.width=innerWidth+"px";
  canvas.style.height=overlay.style.height=innerHeight+"px";
  gl.bindTexture(gl.TEXTURE_2D,colorTarget);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,w,h,0,gl.RGBA,gl.UNSIGNED_BYTE,null);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
  gl.bindRenderbuffer(gl.RENDERBUFFER,depthTarget);
  gl.renderbufferStorage(gl.RENDERBUFFER,gl.DEPTH_COMPONENT16,w,h);
  gl.bindFramebuffer(gl.FRAMEBUFFER,target);
  gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,colorTarget,0);
  gl.framebufferRenderbuffer(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.RENDERBUFFER,depthTarget);
  if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)
    throw new Error("Picking framebuffer unavailable");
  gl.bindFramebuffer(gl.FRAMEBUFFER,null);
  needDraw=true;
}
function setUniforms(pick,preview=false){
  gl.useProgram(program);gl.bindVertexArray(preview?previewVao:vao);
  gl.uniform3fv(u.center,center);gl.uniform1f(u.extent,extent);
  gl.uniform1f(u.yaw,camera.yaw);gl.uniform1f(u.pitch,camera.pitch);
  gl.uniform1f(u.zoom,camera.zoom);gl.uniform1f(u.aspect,canvas.width/canvas.height);
  gl.uniform1i(u.mask,visible.reduce((acc,b,i)=>acc+(b?1<<i:0),0));
  gl.uniform1i(u.selected,selection);gl.uniform1i(u.pick,pick?1:0);
  gl.uniform1i(u.preview,preview?1:0);
}
function pointOnScreen(p){
  const x=(p[0]-center[0])/extent,y=(p[1]-center[1])/extent,z=(p[2]-center[2])/extent;
  const xx=x*Math.cos(camera.yaw)-y*Math.sin(camera.yaw);
  const yy=x*Math.sin(camera.yaw)+y*Math.cos(camera.yaw);
  const vert=z*Math.cos(camera.pitch)-yy*Math.sin(camera.pitch);
  const depth=z*Math.sin(camera.pitch)+yy*Math.cos(camera.pitch);
  const s=camera.zoom*1.7/(3.8-depth);
  return [(1+xx*s/(canvas.width/canvas.height))*canvas.width/2,
          (1-vert*s)*canvas.height/2];
}
function axes(){
  overlay2d.clearRect(0,0,overlay.width,overlay.height);
  const origin=pointOnScreen(center); const l=extent*.8;
  const end=[[center[0]+l,center[1],center[2]],[center[0],center[1]+l,center[2]],
    [center[0],center[1],center[2]+l]];
  const dpr=Math.min(devicePixelRatio||1,2);
  overlay2d.lineWidth=1.3*dpr;
  overlay2d.font=`${11*dpr}px "IBM Plex Mono",Consolas,monospace`;
  overlay2d.fillStyle="#aab4ae";
  overlay2d.beginPath();overlay2d.arc(...origin,2.5*dpr,0,Math.PI*2);overlay2d.fill();
  for(let i=0;i<3;i++){
    const tip=pointOnScreen(end[i]);overlay2d.strokeStyle="#788783";
    overlay2d.beginPath();overlay2d.moveTo(...origin);overlay2d.lineTo(...tip);overlay2d.stroke();
    overlay2d.fillStyle="#e1e7e1";
    overlay2d.fillText(`PC${i+1} ${(m.explained_variance_ratio[i]*100).toFixed(1)}%`,
      Math.max(12*dpr,Math.min(canvas.width-118*dpr,tip[0]+6*dpr)),
      Math.max(100*dpr,Math.min(canvas.height-54*dpr,tip[1]-5*dpr)));
  }
  if(cursor&&!pointers.size){
    const [x,y]=cursor.map(v=>v*dpr);
    overlay2d.strokeStyle="rgba(238,244,249,.7)";
    overlay2d.lineWidth=dpr;
    overlay2d.beginPath();overlay2d.arc(x,y,7*dpr,0,Math.PI*2);overlay2d.stroke();
    overlay2d.beginPath();overlay2d.moveTo(x-12*dpr,y);
    overlay2d.lineTo(x-9*dpr,y);overlay2d.moveTo(x+9*dpr,y);
    overlay2d.lineTo(x+12*dpr,y);overlay2d.stroke();
  }
}
function draw(time){
  if(!needDraw)return;needDraw=false;
  const preview=Boolean(loading||camera.orbit||pointers.size||time<motionUntil);
  gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.viewport(0,0,canvas.width,canvas.height);
  gl.clearColor(.071,.082,.086,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LEQUAL);
  if(preview)gl.disable(gl.BLEND);else gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
  setUniforms(false,preview);drawPoints(preview);
  lastDrawPreview=preview;updateStatus(preview);
  axes();
}
function pick(clientX,clientY){
  if(!loaded)return -1;
  const dpr=canvas.width/innerWidth;
  const x=Math.floor(clientX*dpr),y=canvas.height-1-Math.floor(clientY*dpr);
  if(x<0||y<0||x>=canvas.width||y>=canvas.height)return -1;
  gl.bindFramebuffer(gl.FRAMEBUFFER,target);gl.viewport(0,0,canvas.width,canvas.height);
  gl.enable(gl.SCISSOR_TEST);gl.scissor(x,y,1,1);
  gl.disable(gl.BLEND);gl.enable(gl.DEPTH_TEST);
  gl.clearColor(0,0,0,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  setUniforms(true);drawPoints();
  const pixel=new Uint8Array(4);gl.readPixels(x,y,1,1,gl.RGBA,gl.UNSIGNED_BYTE,pixel);
  gl.disable(gl.SCISSOR_TEST);
  gl.bindFramebuffer(gl.FRAMEBUFFER,null);needDraw=true;
  const id=pixel[0]+(pixel[1]<<8)+(pixel[2]<<16)-1;
  return id>=0 && id<loaded?id:-1;
}
function detail(id,x,y,clicked=false){
  if(id<0){if(!clicked)hit.style.display="none";return;}
  const cls=Math.floor(id/classSize);
  const original=sourceIndices?sourceIndices[id]:id;
  hit.textContent=`${m.split} jet ${numberFormat.format(original)} · ${labels[cls]}${prediction?
    " · model → "+labels[prediction[id]]:""}`;
  hit.style.display="block";hit.style.left=Math.max(8,Math.min(innerWidth-280,x+12))+"px";
  hit.style.top=Math.max(8,Math.min(innerHeight-48,y-28))+"px";
  if(clicked){selection=id;needDraw=true;}
}
for(const [i,name] of labels.entries()){
  const b=document.createElement("button");b.className="class";b.type="button";
  b.style.setProperty("--color",color[i]);b.setAttribute("aria-pressed","true");
  b.setAttribute("aria-label",`${name}, ${meaning[i]}, toggle visibility`);
  const dot=document.createElement("span");dot.className="dot";
  const text=document.createElement("span");text.className="code";text.textContent=name;
  const detail=document.createElement("span");detail.className="semantic";detail.textContent=meaning[i];
  const count=document.createElement("b");count.textContent=classSize===1_000_000?"1M":
    classSize===500_000?"500k":"100k";
  b.append(dot,text,detail,count);b.onclick=()=>{
    visible[i]=!visible[i];b.setAttribute("aria-pressed",String(visible[i]));needDraw=true;
    updateStatus();
  };document.getElementById("classes").append(b);
  for(const select of [document.getElementById("a"),document.getElementById("b")]){
    const option=document.createElement("option");option.value=i;option.textContent=name;select.append(option);
  }
}
function chooseAll(value){
  visible.fill(value);document.querySelectorAll(".class").forEach(b=>b.setAttribute("aria-pressed",String(value)));
  updateStatus();
  needDraw=true;
}
document.getElementById("show-all").onclick=()=>chooseAll(true);
document.getElementById("clear").onclick=()=>chooseAll(false);
function compare(){
  const a=+document.getElementById("a").value,b=+document.getElementById("b").value;
  document.getElementById("distance").textContent=m.distance128[a][b].toFixed(2)+" latent units";
  document.getElementById("projected").textContent=
    `Projected 3D center distance: ${m.distance3[a][b].toFixed(2)} (not equivalent)`;
}
let nearest=[0,1];
for(let i=0;i<10;i++)for(let j=i+1;j<10;j++)
  if(m.distance128[i][j]<m.distance128[nearest[0]][nearest[1]])nearest=[i,j];
document.getElementById("a").value=String(nearest[0]);
document.getElementById("b").value=String(nearest[1]);
document.getElementById("a").onchange=compare;document.getElementById("b").onchange=compare;compare();
document.getElementById("zoom-in").onclick=()=>setZoom(camera.zoom*1.3);
document.getElementById("zoom-out").onclick=()=>setZoom(camera.zoom/1.3);
document.getElementById("reset").onclick=()=>{
  camera.yaw=-.74;camera.pitch=.28;setZoom(defaultZoom());
};
const orbitButton=document.getElementById("orbit");
orbitButton.onclick=()=>{camera.orbit=!camera.orbit;
  orbitButton.setAttribute("aria-pressed",String(camera.orbit));
  orbitButton.textContent=camera.orbit?"Pause":"Orbit";};
function stopOrbit(){camera.orbit=false;orbitButton.setAttribute("aria-pressed","false");
  orbitButton.textContent="Orbit";}
canvas.addEventListener("pointerdown",e=>{
  canvas.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});
  if(pointers.size===1)pointer={x:e.clientX,y:e.clientY,moved:false};
  else{
    pointer=null;
    if(pointers.size===2){
      const [a,b]=[...pointers.values()];
      pinchDistance=Math.hypot(a.x-b.x,a.y-b.y);
    }
  }
  stopOrbit();
});
canvas.addEventListener("pointermove",e=>{
  if(!pointers.has(e.pointerId))return;
  pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});
  if(pointers.size===2){
    const [a,b]=[...pointers.values()];
    const distance=Math.hypot(a.x-b.x,a.y-b.y);
    if(pinchDistance>0)setZoom(camera.zoom*distance/pinchDistance);
    pinchDistance=distance;hit.style.display="none";return;
  }
  if(pointer){const dx=e.clientX-pointer.x,dy=e.clientY-pointer.y;
    if(Math.abs(dx)+Math.abs(dy)>1)pointer.moved=true;
    camera.yaw+=dx*.008;camera.pitch=Math.max(-1.35,Math.min(1.35,camera.pitch+dy*.007));
    pointer.x=e.clientX;pointer.y=e.clientY;
    motionUntil=performance.now()+250;needDraw=true;hit.style.display="none";
  }
});
canvas.addEventListener("pointerup",e=>{
  if(pointer&&!pointer.moved)detail(pick(e.clientX,e.clientY),e.clientX,e.clientY,true);
  pointers.delete(e.pointerId);pointer=null;pinchDistance=0;
});
canvas.addEventListener("pointercancel",e=>{
  pointers.delete(e.pointerId);pointer=null;pinchDistance=0;
});
canvas.addEventListener("wheel",e=>{
  e.preventDefault();setZoom(camera.zoom*Math.exp(-e.deltaY*.001));
},{passive:false});
canvas.addEventListener("keydown",e=>{
  if(e.key==="ArrowLeft")camera.yaw-=.12;else if(e.key==="ArrowRight")camera.yaw+=.12;
  else if(e.key==="ArrowUp")camera.pitch=Math.min(1.35,camera.pitch+.12);
  else if(e.key==="ArrowDown")camera.pitch=Math.max(-1.35,camera.pitch-.12);
  else if(e.key==="+"||e.key==="=")setZoom(camera.zoom*1.3);
  else if(e.key==="-")setZoom(camera.zoom/1.3);else return;
  e.preventDefault();motionUntil=performance.now()+250;needDraw=true;
});
let hoverTimer=null;
canvas.addEventListener("pointermove",e=>{
  if(m.split==="train"){
    cursor=[e.clientX,e.clientY];
    axes();
  }
  clearTimeout(hoverTimer);
  if(N>1_000_000||pointers.size)return;
  const x=e.clientX,y=e.clientY;
  hoverTimer=setTimeout(()=>{
    if(!pointers.size)detail(pick(x,y),x,y);
  },350);
});
canvas.addEventListener("pointerleave",()=>{
  clearTimeout(hoverTimer);hit.style.display="none";cursor=null;axes();
});
let lastOrbitDraw=0;
function tick(time){
  if(camera.orbit&&time-lastOrbitDraw>=70){
    camera.yaw+=Math.min((time-lastOrbitDraw)*.00016,.018);
    lastOrbitDraw=time;needDraw=true;
  }
  if(lastDrawPreview&&!loading&&!camera.orbit&&!pointers.size&&time>=motionUntil)needDraw=true;
  draw(time);requestAnimationFrame(tick);
}
resize();window.addEventListener("resize",resize);requestAnimationFrame(tick);
async function decode(){
  if(m.chunks){
    if(location.protocol==="file:")
      throw new Error("Training view requires a local HTTP server; see README.");
    if(m.source_indices_file){
      const response=await fetch(m.source_indices_file);
      if(!response.ok)throw new Error(`Failed to load ${m.source_indices_file}: HTTP ${response.status}`);
      const bytes=await response.arrayBuffer();
      if(bytes.byteLength!==N*4)throw new Error("Incomplete original training-cache indices");
      sourceIndices=new Uint32Array(bytes);
    }
    for(const [cls,name] of m.chunks.entries()){
      const response=await fetch(name);
      if(!response.ok)throw new Error(`Failed to load ${name}: HTTP ${response.status}`);
      const bytes=new Uint8Array(await response.arrayBuffer());
      if(bytes.byteLength!==classSize*12)throw new Error(`Incomplete ${name}`);
      gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
      gl.bufferSubData(gl.ARRAY_BUFFER,cls*classSize*12,bytes);
      const densityResponse=await fetch(m.density_files[cls]);
      if(!densityResponse.ok)
        throw new Error(`Failed to load ${m.density_files[cls]}: HTTP ${densityResponse.status}`);
      uploadDensity(new Uint8Array(await densityResponse.arrayBuffer()),cls);
      if(gl.getError()!==gl.NO_ERROR)throw new Error(`GPU upload failed at class ${cls}`);
      loaded+=classSize;
      updateStatus();needDraw=true;
      await new Promise(resolve=>setTimeout(resolve,40));
    }
    const response=await fetch(m.predictions_file);
    if(!response.ok)throw new Error(`Failed to load predictions: HTTP ${response.status}`);
    prediction=new Uint8Array(await response.arrayBuffer());
  }else{
    const densityBytes=atob(document.getElementById("density").textContent.trim());
    const cells=Uint8Array.from(densityBytes,c=>c.charCodeAt(0));
    if(cells.byteLength!==densityOffsets.at(-1)*16)
      throw new Error("Incomplete density cells");
    gl.bindBuffer(gl.ARRAY_BUFFER,previewBuffer);gl.bufferSubData(gl.ARRAY_BUFFER,0,cells);
    const encoded=document.getElementById("coords").textContent.trim();
    for(let offset=0;offset<encoded.length;offset+=1_600_000){
      const raw=atob(encoded.slice(offset,offset+1_600_000));
      const bytes=Uint8Array.from(raw,c=>c.charCodeAt(0));
      gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.bufferSubData(gl.ARRAY_BUFFER,loaded*3*4,bytes);
      if(gl.getError()!==gl.NO_ERROR)throw new Error("GPU upload failed");
      loaded+=bytes.length/(3*4);
      updateStatus();needDraw=true;
      await new Promise(resolve=>setTimeout(resolve,0));
    }
    const predBytes=atob(document.getElementById("predictions").textContent.trim());
    prediction=Uint8Array.from(predBytes,c=>c.charCodeAt(0));
  }
  if(loaded!==N)throw new Error(`Loaded ${loaded} points, expected ${N}`);
  if(prediction.length!==N)throw new Error("Prediction bytes incomplete");
  loading=false;needDraw=true;
  updateStatus(lastDrawPreview);
  document.getElementById("coords").remove();
  document.getElementById("predictions").remove();
  document.getElementById("density").remove();
}
decode().catch(error=>{loadError=error.message;updateStatus();console.error(error);});
window.spaceDebug={camera,visible,get loaded(){return loaded;},get selection(){return selection;},
  get provenance(){return m;}};
</script></body></html>"""


def build(input_dir, output):
    input_dir = Path(input_dir)
    metadata = json.loads((input_dir / "full_provenance.json").read_text())
    split = metadata["split"]
    class_size = (100_000 if split == "test" else metadata["counts_per_class"][0]
                  if split == "train" else None)
    if class_size is None or metadata["n_jets"] != 10 * class_size or (
            metadata["counts_per_class"] != [class_size] * 10) or (
            split == "train" and class_size not in (500_000, 1_000_000)):
        raise ValueError("Complete test (1M) or balanced training (5M/10M) provenance required")
    n = metadata["n_jets"]
    selected = split == "train" and n == 5_000_000
    if selected:
        if (metadata.get("source_n_jets") != 10_000_000 or
                metadata.get("pca_fit_n_jets") != 10_000_000 or
                metadata.get("selection", {}).get("seed") is None):
            raise ValueError("Five-million view must identify its complete source and PCA fit")
        index_file = input_dir / "source_indices.u32"
        if index_file.stat().st_size != n * 4 or (
                hashlib.sha256(index_file.read_bytes()).hexdigest() !=
                metadata["selection"]["source_indices_sha256"]):
            raise ValueError("Incomplete or mismatched original-index mapping")
        indices = np.memmap(index_file, dtype=np.uint32, mode="r", shape=(n,))
        for cls in range(10):
            subset = indices[cls * class_size:(cls + 1) * class_size]
            if (subset[0] < cls * 1_000_000 or subset[-1] >= (cls + 1) * 1_000_000
                    or not np.all(subset[1:] > subset[:-1])):
                raise ValueError(f"Original indices must be sorted and unique in class {cls}")
    xyz_file = input_dir / "points_xyz.f32"
    pred_file = input_dir / "predictions.u8"
    if xyz_file.stat().st_size != n * 3 * 4 or pred_file.stat().st_size != n:
        raise ValueError(f"Complete {n:,}-jet coordinate and prediction binaries required")
    coords = np.memmap(xyz_file, dtype=np.float32, mode="r", shape=(n, 3))
    if not np.isfinite(coords).all():
        raise ValueError("Projected coordinates contain nonfinite values")
    if not np.all(np.isfinite(metadata["distance128"])):
        raise ValueError("Nonfinite original-space centroid distances")
    pred = pred_file.read_bytes()
    if max(pred) >= 10:
        raise ValueError("Invalid predicted class")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    page_metadata = {key: metadata[key] for key in (
        "split", "n_jets", "counts_per_class", "classes", "retained",
        "explained_variance_ratio", "xyz_bounds", "distance128", "distance3"
    )}
    if selected:
        page_metadata["source_n_jets"] = metadata["source_n_jets"]
        page_metadata["pca_fit_n_jets"] = metadata["pca_fit_n_jets"]
        page_metadata["source_indices_file"] = "source_indices.u32"
    grid = 64
    bounds = np.asarray(metadata["xyz_bounds"], dtype=np.float64)
    if np.any(bounds[1] <= bounds[0]):
        raise ValueError("Nonpositive PCA coordinate range")
    density_data = bytearray()
    density_counts = []
    density_files = []
    for cls in range(10):
        points = coords[cls * class_size:(cls + 1) * class_size]
        bins = np.clip(((points - bounds[0]) / (bounds[1] - bounds[0]) * grid).astype(np.int32),
                       0, grid - 1)
        keys = bins[:, 0] + grid * (bins[:, 1] + grid * bins[:, 2])
        permutation = np.random.default_rng(20261215 + cls).permutation(class_size)
        _, representatives, counts = np.unique(
            keys[permutation], return_index=True, return_counts=True
        )
        cells = np.empty((len(counts), 4), dtype=np.float32)
        cells[:, :3] = points[permutation[representatives]]
        cells[:, 3] = counts
        if int(counts.sum()) != class_size:
            raise ValueError(f"Incomplete density for class {cls}")
        density_counts.append(len(cells))
        if split == "train":
            name = f"density_{cls:02}.f32"
            (input_dir / name).write_bytes(cells.tobytes())
            density_files.append(name)
        else:
            density_data.extend(cells.tobytes())
    page_metadata["density_counts"] = density_counts
    page_metadata["density_grid"] = grid
    if split == "train":
        if output.parent.resolve() != input_dir.resolve():
            raise ValueError("Training page and binary chunks must share the output directory")
        chunks = []
        for cls in range(10):
            name = f"points_{cls:02}.f32"
            (input_dir / name).write_bytes(coords[cls * class_size:(cls + 1) * class_size].tobytes())
            chunks.append(name)
        page_metadata["chunks"] = chunks
        page_metadata["density_files"] = density_files
        page_metadata["predictions_file"] = pred_file.name
        if selected:
            page_metadata["selection_seed"] = metadata["selection"]["seed"]
        public_provenance = {key: metadata[key] for key in (
            "split", "n_jets", "counts_per_class", "classes",
            "checkpoint_epoch_zero_based", "weights", "representation", "projection",
            "explained_variance_ratio", "retained", "mean", "components",
            "xyz_bounds", "distance128", "distance3", "within_class_rms_128d", "note"
        )}
        public_provenance["checkpoint_sha256"] = metadata["fingerprint"]["checkpoint_sha256"]
        public_provenance["source_cache"] = "train_train_10M_all_128"
        public_provenance["source_root"] = "train_10M"
        if selected:
            public_provenance["source_n_jets"] = metadata["source_n_jets"]
            public_provenance["pca_fit_n_jets"] = metadata["pca_fit_n_jets"]
            public_provenance["selection"] = metadata["selection"]
        public_provenance["motion_density_grid"] = grid
        public_provenance["motion_density_cells_per_class"] = density_counts
        public_provenance["motion_density_representative"] = (
            "One seeded, uniformly selected real jet coordinate per occupied class/voxel cell; "
            "the cell count includes every selected jet."
        )
        public_provenance["root_preprocessing_verification"] = [
            {key: row[key] for key in (
                "class", "selected_cache_index", "root_entry",
                "particles", "features_and_vectors_equal"
            )} for row in metadata["root_preprocessing_verification"]
        ]
        (output.parent / "provenance.json").write_text(
            json.dumps(public_provenance, indent=2) + "\n", encoding="utf-8"
        )
        xyz_data = pred_data = density_encoded = ""
    else:
        xyz_data = base64.b64encode(coords.tobytes()).decode("ascii")
        pred_data = base64.b64encode(pred).decode("ascii")
        density_encoded = base64.b64encode(density_data).decode("ascii")
    meta = json.dumps(page_metadata, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    font_dir = Path(__file__).resolve().parent / "assets" / "fonts"
    fonts = {
        "__SANS_REG__": "IBMPlexSans-Regular.woff2",
        "__SANS_MED__": "IBMPlexSans-Medium.woff2",
        "__MONO_REG__": "IBMPlexMono-Regular.woff2",
    }
    page = (PAGE.replace("__SCOPE__", "Selected" if selected else "All")
            .replace("__SPLIT__", "training" if split == "train" else "test")
            .replace("__COUNT__", f"{n:,}").replace("__PER_CLASS__", f"{class_size:,}")
            .replace("__CLASS_SIZE__", str(class_size))
            .replace("__META__", meta).replace("__XYZ__", xyz_data)
            .replace("__PRED__", pred_data).replace("__DENSITY__", density_encoded))
    for placeholder, filename in fonts.items():
        page = page.replace(placeholder, base64.b64encode((font_dir / filename).read_bytes()).decode("ascii"))
    license_text = (font_dir / "LICENSE.txt").read_text(encoding="utf-8-sig")
    page = page.replace("__LICENSE__", json.dumps(license_text).replace("<", "\\u003c"))
    output.write_text(page, encoding="utf-8")
    print(f"Built {output}: {len(coords):,} {split} JetClass jets; "
          f"full-sample PCA retains {metadata['retained']:.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    build(args.input_dir, args.output)


if __name__ == "__main__":
    main()
