// Copyright (c) 2026, The Isaac Lab Project Developers. SPDX-License-Identifier: BSD-3-Clause
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';

const $ = id => document.getElementById(id);
const bundle = window.REPLAY_MANIFEST;
const query = new URLSearchParams(location.search);
const selectedModel = bundle.models?.find(model=>model.id===(query.get('model')||bundle.models[0].id));
const manifest = bundle.models ? selectedModel?.manifest : bundle;
const fail = error => { $('error').textContent = String(error.stack || error); console.error(error); };

async function unpack(encoded) {
  const compressed = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
  const buffer = await new Response(new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  const length = new DataView(buffer).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
  if (header.version !== 1) throw new Error('Unsupported replay version');
  const arrays = {};
  const types = {'<f4':Float32Array, '<u4':Uint32Array, '<i4':Int32Array, '|u1':Uint8Array};
  for (const [name, info] of Object.entries(header.arrays)) {
    if (!types[info.dtype]) throw new Error(`Unsupported array dtype: ${info.dtype}`);
    arrays[name] = new types[info.dtype](buffer, 4 + length + info.offset, info.shape.reduce((a,b)=>a*b,1));
  }
  return {arrays, metadata:header.metadata, directory:header.arrays};
}

async function main() {
  if (!manifest || manifest.version !== 1) throw new Error('Missing or unsupported replay manifest');
  if(bundle.models){
    $('model-control').hidden=false;
    bundle.models.forEach(model=>$('model').add(new Option(model.label,model.id)));
    $('model').value=selectedModel.id;
    $('model').onchange=()=>{
      const url=new URL(location.href);
      for(const [key,value] of Object.entries({model:$('model').value,task:$('task').value,reset:$('reset').value,idx:$('trial').value}))url.searchParams.set(key,value);
      location.href=url.href;
    };
    $('model-info').textContent=selectedModel.description;
  }
  if(!window.REPLAY_DATA?.scene){
    await new Promise((resolve,reject)=>{
      const script=document.createElement('script');script.src=manifest.scene_file||'scene.js';
      script.onload=resolve;script.onerror=()=>reject(new Error('Cannot load scene geometry'));
      document.head.appendChild(script);
    });
  }
  const {width, height, step_dt:dt} = manifest;
  const sceneData = await unpack(window.REPLAY_DATA.scene);
  // CAD surfaces can be very close together; ordinary near/far depth loses precision.
  const renderer = new THREE.WebGLRenderer({antialias:false,preserveDrawingBuffer:true,logarithmicDepthBuffer:true});
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.setSize(768, 576, false);
  renderer.setClearColor(0xeeeeee);
  const sceneCanvas = $('scene');
  const sceneContext = sceneCanvas.getContext('2d');
  sceneCanvas.width = 768; sceneCanvas.height = 576;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xeeeeee);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x657183, 2.0));
  const light = new THREE.DirectionalLight(0xffffff, 2.4);
  light.position.set(1,-1,3); scene.add(light);
  const observer = new THREE.PerspectiveCamera(0.85*180/Math.PI, 4/3, 0.005, 10);
  observer.up.set(0,0,1);
  observer.position.fromArray(manifest.overview.position);
  observer.lookAt(new THREE.Vector3().fromArray(manifest.overview.target));
  const controls = new OrbitControls(observer,sceneCanvas);
  controls.target.fromArray(manifest.overview.target);
  controls.minDistance=.03; controls.maxDistance=5;
  controls.update();

  // Six ordinary perspective rasterizations cover even fisheye rays behind 90°.
  // The optical center stays at the saved mount; gaze changes only the lookup rotation.
  const cubeTarget = new THREE.WebGLCubeRenderTarget(2048, {generateMipmaps:false, minFilter:THREE.LinearFilter, magFilter:THREE.LinearFilter});
  const cube = new THREE.CubeCamera(0.001, 5, cubeTarget);
  const views=(manifest.views||[{name:'eye',label:'Scene',projection:'foveated',width,height,directions:'directions',camera:'camera',mask:'mask'}]).map((view,index)=>{
    const lookup=new Float32Array(view.width*view.height*4), directions=sceneData.arrays[view.directions];
    for(let i=0;i<view.width*view.height;i++)lookup.set(directions.subarray(3*i,3*i+3),4*i);
    const texture=new THREE.DataTexture(lookup,view.width,view.height,THREE.RGBAFormat,THREE.FloatType);
    texture.needsUpdate=true;
    let canvas;
    if(index===0)canvas=$('retina');
    else {
      const section=document.createElement('section');section.className='panel retina';
      const title=document.createElement('h2');title.textContent=`${view.label} policy view · ${view.projection} · ${view.width} × ${view.height}`;
      canvas=document.createElement('canvas');canvas.id=`retina-${view.name}`;section.append(title,canvas);$('policy-views').append(section);
    }
    canvas.width=view.width;canvas.height=view.height;
    return {...view,lookup,texture,context:canvas.getContext('2d')};
  });
  const rotation = new THREE.Matrix3();
  const warpMaterial = new THREE.ShaderMaterial({
    uniforms:{source:{value:cubeTarget.texture}, lookup:{value:views[0].texture}, rotation:{value:rotation}, debugDirection:{value:false}},
    vertexShader:'varying vec2 uvOut; void main(){uvOut=uv;gl_Position=vec4(position.xy,0.0,1.0);}',
    fragmentShader:`uniform samplerCube source; uniform sampler2D lookup; uniform mat3 rotation;
      uniform bool debugDirection; varying vec2 uvOut;
      void main(){
        vec4 ray=texture2D(lookup,vec2(uvOut.x,1.0-uvOut.y));
        if(ray.a<0.5){gl_FragColor=vec4(0,0,0,1);return;}
        vec3 direction=rotation*ray.xyz;
        if(debugDirection){gl_FragColor=vec4(direction*0.5+0.5,1);return;}
        gl_FragColor=textureCube(source,direction);
        #include <colorspace_fragment>
      }`,
    depthTest:false, depthWrite:false,
  });
  const warpScene = new THREE.Scene();
  warpScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2,2),warpMaterial));
  const warpCamera = new THREE.OrthographicCamera(-1,1,1,-1,0,1);
  const geometries = new Map();
  for (const [key, values] of Object.entries(sceneData.arrays)) {
    if (!key.startsWith('v')) continue;
    const id = Number(key.slice(1));
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(values,3));
    geometry.setIndex(new THREE.BufferAttribute(sceneData.arrays[`i${id}`],1));
    geometry.computeVertexNormals(); geometries.set(id,geometry);
  }
  const materials = new Map();
  function material(color) {
    const key = color.join(',');
    if (!materials.has(key)) materials.set(key,new THREE.MeshStandardMaterial({
      color:new THREE.Color().setRGB(...color,THREE.SRGBColorSpace),side:THREE.DoubleSide,flatShading:true,
      roughness:1,metalness:0,
    }));
    return materials.get(key);
  }
  const setPose = (object, poses, offset) => {
    object.position.fromArray(poses, offset); object.quaternion.fromArray(poses,offset+3);
  };
  let current, groups=[], root, frame=0, playing=false, previous=0, carry=0, request=0;
  const episodeCache = new Map();
  function terminationFrame() {
    const step=current.metadata.first_training_termination?.step;
    if(step===undefined)return current.arrays.steps.length-1;
    const index=current.arrays.steps.findIndex(s=>s>=step);
    return index<0?current.arrays.steps.length-1:index;
  }
  function lastFrame() {
    return $('stop-at-termination').checked?terminationFrame():current.arrays.steps.length-1;
  }
  function setTerminationStop(value) {
    $('stop-at-termination').checked=Boolean(value);
    playing=false;carry=0;$('play').textContent='Play';
    frame=Math.min(frame,lastFrame());$('frame').max=lastFrame();draw();
  }
  $('stop-at-termination').onchange=()=>setTerminationStop($('stop-at-termination').checked);
  $('jump-termination').onclick=()=>{playing=false;carry=0;$('play').textContent='Play';frame=terminationFrame();draw();};

  async function loadEpisode(index) {
    const token = ++request;
    playing=false; $('play').textContent='Play';
    const info = manifest.cases[index];
    if (!episodeCache.has(info.id)) {
      const packet = new Promise((resolve,reject) => {
        const script = document.createElement('script');
        script.src = info.episode_file || `episodes/${encodeURIComponent(info.id)}.js`;
        script.onload = () => {
          script.remove();const encoded=window.REPLAY_DATA[info.id];delete window.REPLAY_DATA[info.id];
          resolve(unpack(encoded));
        };
        script.onerror = () => reject(new Error(`Cannot load episode ${info.id}`));
        document.head.appendChild(script);
      });
      episodeCache.set(info.id,packet);
      if(episodeCache.size>8)episodeCache.delete(episodeCache.keys().next().value);
    }
    const data = await episodeCache.get(info.id);
    if (token !== request) return;
    $('task').value=info.variant;$('reset').value=info.reset;$('trial').value=String(info.trial??0);
    if (root) scene.remove(root);
    root = new THREE.Group(); scene.add(root);
    groups = Array.from({length:info.body_count},()=>new THREE.Group());
    groups.forEach(group=>root.add(group));
    for (const shape of sceneData.metadata.cases[index].shapes) {
      const mesh = new THREE.Mesh(geometries.get(shape.geometry),material(shape.color));
      setPose(mesh,shape.pose,0);
      (shape.body < 0 ? root : groups[shape.body]).add(mesh);
    }
    current = {info,...data}; frame=0; carry=0;
    $('frame').max = lastFrame();
    const event=data.metadata.first_training_termination;
    $('stop-at-termination').disabled=!event;
    $('jump-termination').disabled=!event;
    $('termination-ticks').innerHTML=event?`<option value="${terminationFrame()}" label="Training termination"></option>`:'';
    const fmt=(v,d=2)=>Number.isFinite(v)?v.toFixed(d):'invalid';
    $('termination-event').textContent=event?
      `Training termination at ${(event.step*dt).toFixed(2)} s (step ${event.step}): ${event.reasons.join(', ')}.\n`+
      `${event.worst_joint}: ${fmt(event.worst_joint_speed_rad_s)} / ${fmt(event.worst_joint_limit_rad_s)} rad/s; held–fixed contact: ${fmt(event.assembly_contact_force_n)} N. `+
      `Assembly error: XY ${fmt(Number.isFinite(event.xy_m)?event.xy_m*1000:NaN)} mm, signed Z ${fmt(Number.isFinite(event.z_m)?event.z_m*1000:NaN)} mm, tilt ${fmt(event.tilt_rad,4)} rad.`:
      'This archive has no training-termination annotation.';
    $('play').disabled = false;
    const scores=data.metadata.scores;
    $('outcome').textContent=scores?
      `Training score: ${scores.training_success?'success':'failure'} · Timeout: ${scores.timeout_any_success?'reached success':'no success'}; ${scores.timeout_sustained_success?'sustained ≥1 s':'not sustained ≥1 s'} · ${info.frames} saved states`:
      `Outcome: ${info.outcome} · ${info.frames} saved states`;
    draw();
  }
  function drawScene() {
    if(!current)return;
    renderer.setRenderTarget(null);
    renderer.setSize(768,576,false);
    renderer.render(scene,observer);
    sceneContext.drawImage(renderer.domElement,0,0);
  }
  controls.addEventListener('change',drawScene);
  $('reset-view').onclick=()=>{
    observer.position.fromArray(manifest.overview.position);
    controls.target.fromArray(manifest.overview.target);controls.update();
  };
  function draw() {
    if (!current) return;
    const a = current.arrays;
    groups.forEach((group,i)=>setPose(group,a.bodies,(frame*groups.length+i)*7));
    drawScene();
    for(const view of views){
      cube.position.fromArray(a[view.camera],frame*7);
      const q=new THREE.Quaternion().fromArray(a[view.camera],frame*7+3);
      rotation.setFromMatrix4(new THREE.Matrix4().makeRotationFromQuaternion(q));
      const bytesPerFrame=Math.ceil(view.width*view.height/8);
      for(let i=0;i<view.width*view.height;i++)view.lookup[i*4+3]=(a[view.mask][frame*bytesPerFrame+(i>>3)]>>(i&7))&1;
      view.texture.needsUpdate=true;warpMaterial.uniforms.lookup.value=view.texture;
      cube.update(renderer,scene);
      renderer.setRenderTarget(null);renderer.setSize(view.width,view.height,false);
      renderer.render(warpScene,warpCamera);view.context.drawImage(renderer.domElement,0,0);
    }
    $('frame').value=frame;
    const first=current.metadata.first_training_termination, contact=current.metadata.first_excessive_contact_step;
    const after=first&&a.steps[frame]>first.step;
    $('continuation').textContent=(after?'After training termination — uninterrupted evaluation. ':'')+
      (contact!==undefined&&a.steps[frame]>=contact?'Excessive contact has occurred; subsequent motion may include penetration. ':'')+
      (current.metadata.capture_end_reason==='solver_reset_required'&&frame===current.arrays.steps.length-1?
        'Hard-stopped on invalid solver state; showing the last finite frame.':'');
    $('status').textContent=`${(a.steps[frame]*dt).toFixed(2)} s / ${(a.steps[lastFrame()]*dt).toFixed(2)} s · step ${a.steps[frame]}`;
  }
  function setSourceResolution(size) {
    if(![1024,2048,4096].includes(size)||size>renderer.capabilities.maxCubemapSize){
      throw new Error(`Unsupported source resolution: ${size}`);
    }
    // Hold the same simulation frame while comparing source-image sharpness.
    playing=false;carry=0;$('play').textContent='Play';
    cubeTarget.setSize(size,size);
    $('source-resolution').value=String(size);
    draw();
  }
  for(const option of $('source-resolution').options){
    if(Number(option.value)>renderer.capabilities.maxCubemapSize)option.disabled=true;
  }
  $('source-resolution').onchange=()=>{
    try{setSourceResolution(Number($('source-resolution').value));}catch(error){fail(error);}
  };
  const caseIndices=new Map();
  const caseKey=(task,reset,trial)=>JSON.stringify([task,reset,Number(trial)]);
  manifest.cases.forEach((c,i)=>{
    const key=caseKey(c.variant,c.reset,c.trial??0);
    if(caseIndices.has(key))throw new Error(`Duplicate task/reset/trial: ${key}`);
    caseIndices.set(key,i);
  });
  for(const [id,values] of [
    ['task',[...new Set(manifest.cases.map(c=>c.variant))]],
    ['reset',[...new Set(manifest.cases.map(c=>c.reset))]],
    ['trial',[...new Set(manifest.cases.map(c=>c.trial??0))].sort((a,b)=>a-b)],
  ]){
    $(id).innerHTML='';values.forEach(value=>$(id).add(new Option(String(value),String(value))));
    $(id).disabled=false;
    $(id).onchange=()=>{
      const index=caseIndices.get(caseKey($('task').value,$('reset').value,$('trial').value));
      if(index===undefined){fail(new Error('No recorded episode for this task/reset/trial'));return;}
      loadEpisode(index).catch(fail);
    };
  }
  $('play').onclick=()=>{if(frame===lastFrame())frame=0;playing=!playing;carry=0;$('play').textContent=playing?'Pause':'Play';draw();};
  $('frame').oninput=()=>{frame=Number($('frame').value);playing=false;$('play').textContent='Play';draw();};
  $('title').textContent=manifest.title;
  $('retina-title').textContent=`Scene policy view · ${views[0].projection} · ${width} × ${height}`;
  $('details').textContent=`Checkpoint ${manifest.checkpoint_iteration}. Each camera's executed pose, training pixel-to-direction lookup and visibility mask are recorded. Images are reconstructed with browser rasterization; lighting and edge filtering differ from training. Frame stepping preserves the captured simulation states.`;
  const initial=caseIndices.get(caseKey(query.get('task')||$('task').value,query.get('reset')||$('reset').value,query.get('idx')||$('trial').value));
  if(initial===undefined)throw new Error('The requested task/reset/trial is unavailable');
  await loadEpisode(initial);
  // Small diagnostic API for reproducible browser validation and screenshots.
  window.replay = {
    get frame(){return frame;}, get current(){return current.info;},
    select:loadEpisode, seek:value=>{frame=Math.max(0,Math.min(value,lastFrame()));draw();},
    pixels:(index=0)=>Array.from(views[index].context.getImageData(0,0,views[index].width,views[index].height).data),
    debugDirection:value=>{warpMaterial.uniforms.debugDirection.value=value;draw();},
    camera:(index=0)=>Array.from(current.arrays[views[index].camera].subarray(frame*7,frame*7+7)),
    mask:(index=0)=>Array.from(views[index].lookup.filter((_,i)=>i%4===3)),
    views:()=>views.map(({name,width,height,projection})=>({name,width,height,projection})),
    model:selectedModel?.id, manifest,
    sceneCamera:()=>observer.position.toArray(),
    sourceResolution:()=>cubeTarget.width,
    setSourceResolution, setTerminationStop, terminationFrame, lastFrame,
    get metadata(){return current.metadata;},
  };
  function animate(now) {
    const elapsed=previous?Math.min((now-previous)/1000,0.25):0;previous=now;
    if (playing&&current) {
      carry+=elapsed*Number($('speed').value);
      let changed=false;
      while(frame<lastFrame()&&carry>=(current.arrays.steps[frame+1]-current.arrays.steps[frame])*dt){
        carry-=(current.arrays.steps[frame+1]-current.arrays.steps[frame])*dt;frame++;changed=true;
      }
      if(changed)draw();
      if(frame===lastFrame()){playing=false;$('play').textContent='Play';}
    }
    requestAnimationFrame(animate);
  }
  requestAnimationFrame(animate);
}
main().catch(fail);
