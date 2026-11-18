// Copyright (c) 2026, The Isaac Lab Project Developers. SPDX-License-Identifier: BSD-3-Clause
// NODE_PATH=/path/to/node_modules node tools/check_browser_replay.cjs EXPORT_DIR EVIDENCE_DIR
const {chromium} = require('playwright');
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');

(async()=>{
  const root=path.resolve(process.argv[2]), output=path.resolve(process.argv[3]);
  fs.mkdirSync(output,{recursive:true});
  const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--no-sandbox','--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader']});
  try{
    const page=await browser.newPage({viewport:{width:1200,height:1000}});
    const errors=[], network=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url());});
    const entry=fs.statSync(root).isFile()?root:path.join(root,'index.html');
    await page.goto(pathToFileURL(entry).href);
    await page.waitForFunction(()=>window.replay || document.getElementById('error').textContent,{},{timeout:60000});
    assert.equal(await page.locator('#error').textContent(),'');
    assert.equal(await page.evaluate(()=>window.replay.sourceResolution()),2048);
    const resolutionIndex=process.argv.indexOf('--source-resolution');
    const sourceResolution=resolutionIndex<0?2048:Number(process.argv[resolutionIndex+1]);
    if(sourceResolution!==2048)await page.evaluate(size=>window.replay.setSourceResolution(size),sourceResolution);
    const cases=await page.evaluate(()=>window.REPLAY_MANIFEST.cases.length), results=[];
    const fixture=fs.existsSync(path.join(root,'expected.json'))?JSON.parse(fs.readFileSync(path.join(root,'expected.json'),'utf8')):null;
    const grid=process.argv.includes('--grid');
    const checkTermination=process.argv.includes('--termination');
    if(grid){
      const dimensions=await page.evaluate(()=>['task','reset','trial'].map(id=>document.getElementById(id).options.length));
      assert.deepEqual(dimensions,[20,6,3]);
      assert.equal(cases,360);
    }
    for(let i=0;i<cases;i++){
      if(grid){
        const info=await page.evaluate(i=>window.REPLAY_MANIFEST.cases[i],i);
        // Change only the differing dimension; other selectors must retain their values.
        for(const [id,value] of [['task',info.variant],['reset',info.reset],['trial',String(info.trial)]]){
          if(await page.locator('#'+id).inputValue()===value)continue;
          await page.locator('#'+id).selectOption(value);
          await page.waitForFunction(()=>{
            const c=window.replay.current;
            return c.variant===document.getElementById('task').value&&c.reset===document.getElementById('reset').value&&String(c.trial)===document.getElementById('trial').value;
          },{},{timeout:30000});
        }
        assert.equal(await page.evaluate(()=>window.replay.current.id),info.id);
      }else await page.evaluate(i=>window.replay.select(i),i);
      const count=await page.evaluate(()=>window.replay.current.frames);
      if(checkTermination){
        const check=await page.evaluate(()=>{
          const r=window.replay, event=r.metadata.first_training_termination;
          if(!event)throw new Error('Missing first training termination');
          r.setTerminationStop(false);r.seek(r.current.frames-1);
          const full=r.frame;
          r.setTerminationStop(true);r.seek(r.current.frames-1);
          const capped=r.frame, boundary=r.terminationFrame(), max=Number(document.getElementById('frame').max);
          r.setTerminationStop(false);r.seek(full);
          return {full,capped,boundary,max,restored:r.frame,event};
        });
        assert.equal(check.capped,check.boundary);assert.equal(check.max,check.boundary);
        assert.equal(check.restored,check.full);assert(check.event.reasons.length>0);
      }

      const extra=!grid||await page.evaluate(()=>window.replay.current.reset==='start_grasped'&&window.replay.current.trial===0);
      for(const frame of [...new Set(extra?[0,Math.floor((count-1)/2),count-1]:[0])]){
        await page.evaluate(f=>window.replay.seek(f),frame);
        const data=await page.evaluate(()=>({pixels:window.replay.pixels(),mask:window.replay.mask(),id:window.replay.current.id,camera:window.replay.camera()}));
        assert(data.pixels.some((x,i)=>i%4!==3&&x>0),'Empty image');
        for(let k=0;k<data.mask.length;k++)if(!data.mask[k])assert.deepEqual(data.pixels.slice(4*k,4*k+3),[0,0,0]);
        const item={episode:data.id,frame,camera:data.camera};
        if(fixture){
          await page.evaluate(()=>window.replay.debugDirection(true));
          const debug=await page.evaluate(()=>window.replay.pixels());
          let max=0;
          for(let k=0;k<data.mask.length;k++)for(let c=0;c<3;c++)max=Math.max(max,Math.abs(debug[k*4+c]-fixture[frame].direction_rgb[k*3+c]));
          assert(max<=1,`Pixel direction mismatch ${max}`);
          item.max_direction_channel_error=max;
          // Face colors encode signed axes independently of shading brightness.
          const palette=[[1,0,0],[0,1,1],[0,1,0],[1,0,1],[0,0,1],[1,1,0],[1,1,1],[0,0,0]];
          let mismatch=0;
          for(let k=0;k<data.mask.length;k++){
            const rgb=data.pixels.slice(k*4,k*4+3), peak=Math.max(...rgb);
            const norm=peak?rgb.map(x=>x/peak):[0,0,0];
            const distances=palette.map(color=>color.reduce((s,x,j)=>s+(x-norm[j])**2,0));
            if(distances.indexOf(Math.min(...distances))!==fixture[frame].face[k])mismatch++;
          }
          item.surface_mismatch_fraction=mismatch/data.mask.length;
          assert(item.surface_mismatch_fraction<.01,`Surface mismatch ${item.surface_mismatch_fraction}`);
          await page.evaluate(()=>window.replay.debugDirection(false));
        }
        results.push(item);
        if(i===0||(!fixture&&data.id==='gear_mesh_medium-start_grasped-trial-0')){
          await page.locator('#retina').screenshot({path:path.join(output,`${data.id}-${frame}-retina.png`)});
          await page.screenshot({path:path.join(output,`${data.id}-${frame}.png`)});
          fs.writeFileSync(path.join(output,`${data.id}-${frame}.json`),JSON.stringify(data));
        }
      }
      if(grid&&i%30===29)console.log(`Validated ${i+1}/${cases} selector combinations`);
    }
    // Moving the inspection camera must not alter the recorded observation.
    const before=await page.evaluate(()=>({camera:window.replay.sceneCamera(),retina:window.replay.pixels(),pose:window.replay.camera()}));
    const box=await page.locator('#scene').boundingBox();
    await page.mouse.move(box.x+box.width*.5,box.y+box.height*.5);
    await page.mouse.down();await page.mouse.move(box.x+box.width*.7,box.y+box.height*.6,{steps:10});await page.mouse.up();
    const after=await page.evaluate(()=>({camera:window.replay.sceneCamera(),retina:window.replay.pixels(),pose:window.replay.camera()}));
    assert.notDeepEqual(after.camera,before.camera);
    assert.deepEqual(after.retina,before.retina);assert.deepEqual(after.pose,before.pose);
    await page.locator('#reset-view').click();
    // Controls advance and pause, including rewind at the terminal frame.
    const longest=await page.evaluate(()=>window.REPLAY_MANIFEST.cases.reduce((best,c,i,a)=>c.frames>a[best].frames?i:best,0));
    await page.evaluate(i=>window.replay.select(i),longest);
    await page.locator('#play').click();
    await page.waitForFunction(()=>window.replay.frame>0,{},{timeout:10000});
    await page.locator('#play').click();
    await page.setViewportSize({width:390,height:844});
    await page.screenshot({path:path.join(output,'mobile.png')});
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth),'Mobile overflow');
    assert.deepEqual(errors,[]);assert.deepEqual(network,[]);
    fs.writeFileSync(path.join(output,'validation.json'),JSON.stringify({offline:true,network,errors,cases,sourceResolution,terminationControls:checkTermination,results},null,2));
    console.log(JSON.stringify({offline:true,cases,frames_checked:results.length,projection:fixture?results:undefined}));
  }finally{await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
