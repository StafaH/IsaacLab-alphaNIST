// Validate offline model selection, independent camera rays, motion, and controls.
const {chromium}=require('playwright');
const fs=require('node:fs'), path=require('node:path'), zlib=require('node:zlib');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
function packet(file){
  const text=fs.readFileSync(file,'utf8'), raw=zlib.gunzipSync(Buffer.from(text.split(" = '").at(-1).split("'")[0],'base64'));
  const length=raw.readUInt32LE(0), header=JSON.parse(raw.subarray(4,4+length));
  const arrays={};
  for(const [name,info] of Object.entries(header.arrays)){
    const bytes=raw.subarray(4+length+info.offset,4+length+info.offset+info.shape.reduce((a,b)=>a*b,1)*(info.dtype==='|u1'?1:4));
    arrays[name]=info.dtype==='<f4'?Array.from(new Float32Array(Uint8Array.from(bytes).buffer)):
      info.dtype==='<u4'?Array.from(new Uint32Array(Uint8Array.from(bytes).buffer)):Array.from(bytes);
  }
  return arrays;
}
function directionRGB(ray,q){
  // Independent quaternion-vector formula (no Three.js math).
  const [x,y,z,w]=q, [a,b,c]=ray;
  const uv=[y*c-z*b,z*a-x*c,x*b-y*a];
  const uuv=[y*uv[2]-z*uv[1],z*uv[0]-x*uv[2],x*uv[1]-y*uv[0]];
  return ray.map((v,i)=>Math.round(127.5*(v+2*(w*uv[i]+uuv[i])+1)));
}
(async()=>{
  const root=path.resolve(process.argv[2]),out=path.resolve(process.argv[3]);fs.mkdirSync(out,{recursive:true});
  const bundle=JSON.parse(fs.readFileSync(path.join(root,'replay-manifest.js'),'utf8').split(' = ')[1].trim().replace(/;$/,''));
  assert.equal(bundle.models.length,3);
  const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--no-sandbox','--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader']});
  const errors=[],network=[],results=[];
  try{
    const page=await browser.newPage({viewport:{width:1280,height:1500}});
    page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url());});
    const url=pathToFileURL(path.join(root,'replay-index.html'));url.search='task=gear_mesh_medium&reset=start_grasped&idx=2';
    await page.goto(url.href);
    async function ready(id){
      await page.waitForFunction(id=>(window.replay?.model===id)||document.getElementById('error').textContent,id,{timeout:60000});
      assert.equal(await page.locator('#error').textContent(),'');
    }
    for(const model of bundle.models){
      if(await page.locator('#model').inputValue()!==model.id){
        await Promise.all([page.waitForEvent('domcontentloaded'),page.locator('#model').selectOption(model.id)]);
      }
      await ready(model.id);
      assert.deepEqual(await page.evaluate(()=>['task','reset','trial'].map(id=>document.getElementById(id).value)),['gear_mesh_medium','start_grasped','2']);
      assert.deepEqual(await page.evaluate(()=>['task','reset','trial'].map(id=>document.getElementById(id).options.length)),[20,6,3]);
      assert.equal(await page.evaluate(()=>window.replay.sourceResolution()),2048);
      await page.evaluate(()=>window.replay.setSourceResolution(1024));
      const views=await page.evaluate(()=>window.replay.views());
      assert.equal(views.length,model.id==='uniform-scene-wrist'?2:1);
      const info=await page.evaluate(()=>window.replay.current);
      const scene=packet(path.join(root,model.manifest.scene_file));
      const episode=packet(path.join(root,model.manifest.cases.find(c=>c.id===info.id).episode_file));
      const definitions=model.manifest.views||[{directions:'directions',camera:'camera',mask:'mask',width:128,height:128}];
      const initialCamera=await page.evaluate(()=>window.replay.camera(window.replay.views().length-1));
      for(const frame of [0,175,350]){
        await page.evaluate(f=>window.replay.seek(f),frame);
        const images=await page.evaluate(()=>window.replay.views().map((_,i)=>window.replay.pixels(i)));
        for(const pixels of images)assert(new Set(pixels).size>20,'Missing or constant observation image');
        await page.evaluate(()=>window.replay.debugDirection(true));
        const debug=await page.evaluate(()=>window.replay.views().map((_,i)=>window.replay.pixels(i)));
        let max=0;
        for(let v=0;v<definitions.length;v++){
          const view=definitions[v],dirs=scene[view.directions],masks=episode[view.mask];
          const pose=episode[view.camera].slice(frame*7,frame*7+7),count=view.width*view.height;
          assert.deepEqual(await page.evaluate(i=>window.replay.camera(i),v),pose);
          for(let i=0;i<count;i++){
            const valid=(masks[frame*Math.ceil(count/8)+(i>>3)]>>(i&7))&1;
            const expected=valid?directionRGB(dirs.slice(i*3,i*3+3),pose.slice(3)):[0,0,0];
            for(let c=0;c<3;c++)max=Math.max(max,Math.abs(expected[c]-debug[v][i*4+c]));
            if(!valid)assert.deepEqual(images[v].slice(i*4,i*4+3),[0,0,0]);
          }
        }
        assert(max<=1,`Camera ray projection mismatch: ${model.id} frame ${frame}, ${max}`);
        await page.evaluate(()=>window.replay.debugDirection(false));
        results.push({model:model.id,episode:info.id,frame,views:views.length,maxDirectionChannelError:max});
        if(frame===175){
          await page.screenshot({path:path.join(out,`${model.id}.png`),fullPage:true});
          await page.locator('.views').screenshot({path:path.join(out,`${model.id}-views.png`)});
        }
      }
      if(views.length===2)assert.notDeepEqual(await page.evaluate(()=>window.replay.camera(1)),initialCamera);
      const before=await page.evaluate(()=>({scene:window.replay.sceneCamera(),images:window.replay.views().map((_,i)=>window.replay.pixels(i))}));
      const box=await page.locator('#scene').boundingBox();
      await page.mouse.move(box.x+box.width*.4,box.y+box.height*.4);await page.mouse.down();await page.mouse.move(box.x+box.width*.7,box.y+box.height*.6,{steps:3});await page.mouse.up();
      const after=await page.evaluate(()=>({scene:window.replay.sceneCamera(),images:window.replay.views().map((_,i)=>window.replay.pixels(i))}));
      assert.notDeepEqual(before.scene,after.scene);assert.deepEqual(before.images,after.images);
      const termination=await page.evaluate(()=>{
        const r=window.replay;r.setTerminationStop(true);r.seek(350);
        const value={capped:r.frame,boundary:r.terminationFrame()};r.setTerminationStop(false);r.seek(350);value.restored=r.frame;return value;
      });
      assert.equal(termination.capped,termination.boundary);assert.equal(termination.restored,350);
      // Exercise independent selectors on different task geometry and reset types.
      for(const [id,value] of [['task',model.manifest.cases[0].variant],['reset','start_random'],['trial','0'],['task',model.manifest.cases.at(-1).variant],['reset','grasped_near_goal'],['trial','1'],['task','gear_mesh_medium'],['reset','start_grasped'],['trial','2']]){
        const expected=await page.evaluate(()=>Object.fromEntries(['task','reset','trial'].map(id=>[id,document.getElementById(id).value])));
        expected[id]=value;await page.locator('#'+id).selectOption(value);
        await page.waitForFunction(e=>{const c=window.replay.current;return c.variant===e.task&&c.reset===e.reset&&String(c.trial)===e.trial;},expected,{timeout:30000});
        assert.deepEqual(await page.evaluate(()=>Object.fromEntries(['task','reset','trial'].map(id=>[id,document.getElementById(id).value]))),expected);
      }
      await page.locator('#play').click();await page.waitForFunction(()=>window.replay.frame>0,{}, {timeout:20000});await page.locator('#play').click();
      console.log(`Validated ${model.id}: views, rays, motion, model/task/reset/trial controls`);
    }
    await page.setViewportSize({width:390,height:844});
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth),'Mobile overflow');
    await page.screenshot({path:path.join(out,'mobile.png'),fullPage:true});
    assert.deepEqual(errors,[]);assert.deepEqual(network,[]);
    fs.writeFileSync(path.join(out,'validation.json'),JSON.stringify({offline:true,models:3,episodesAvailable:1080,errors,network,results},null,2));
  }finally{await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
