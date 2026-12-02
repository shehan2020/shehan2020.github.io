/* Healthcare AI walkthrough player. Built from src/ by build.py. */
// One state drives all cameras, captions, playback and clinical illustrations.
const STAGES = ['Acquire','Preprocess','Extract features','Generate output','Review'];
const CASES = {
  tb: {
    name:'Chest X-ray', subtitle:'TB classification', modality:'Radiograph', model:'TBFuseFormer',
    doi:'10.1007/s44257-026-00092-3', branches:['Swin V2','DINOv2'], output:'TB positive',
    steps:[
      ['Acquire the chest image','A scan plane crosses a schematic chest. The framed image represents the radiograph supplied to both model branches.'],
      ['Prepare one shared input','Resize the grayscale radiograph to 224 × 224, replicate it across three channels, and apply ImageNet normalization. Both branches receive this same input.'],
      ['Read the image two ways','Swin Transformer V2 extracts hierarchical features. A pretrained DINOv2 encoder contributes a global image representation.'],
      ['Fuse features and classify','Concatenate the two representations and apply channel attention. The classifier chooses between normal and TB positive. The displayed result is scripted.'],
      ['Review the radiograph','Compare the source image with the illustrative class output. A reviewer can inspect the image before completing the walkthrough.']
    ]
  },
  wbc: {
    name:'Blood smear', subtitle:'Cell classification', modality:'Microscopy',model:'Attention-guided WBC fusion',
    doi:'10.1007/s44257-026-00086-1',branches:['MobileNetV3','DenseNet121','DINOv2'],output:'Neutrophil',
    steps:[
      ['Acquire a cell field','A synthetic smear contains a nucleated white cell surrounded by red cells. The inset shows the field used throughout this example.'],
      ['Frame the target cell','This example uses the cropped, processed condition. Keep one cell region, resize its RGB image to 224 × 224, then apply channel-wise normalization.'],
      ['Build three representations','MobileNetV3 and DenseNet121 pool convolutional features. DINOv2 supplies a CLS token. Each branch projects its output to 512 dimensions.'],
      ['Attend across the branches','Self-attention combines the three embeddings. The five output classes are basophil, eosinophil, lymphocyte, monocyte and neutrophil. The illustrated output is neutrophil.'],
      ['Review cell morphology','Compare the cell image and the illustrative label. The lobed nucleus is visible in this deliberately simplified example.']
    ]
  },
  mri: {
    name:'Brain MRI', subtitle:'Tumor segmentation', modality:'Axial slice',model:'Illustrative segmentation',
    doi:null,branches:['Local features','Context'],output:'Region mask',
    steps:[
      ['Acquire an axial slice','The scan plane moves across a synthetic brain volume. The inset shows an axial slice with a region chosen for this demonstration.'],
      ['Standardize the slice','Map the synthetic slice to a consistent grayscale range and input grid while preserving the spatial position of the illustrative region.'],
      ['Encode tissue patterns','The illustration separates local intensity patterns and wider spatial context. A decoder can use both to produce a spatial output.'],
      ['Reveal the segmentation','A mask marks individual pixels on the slice. Adjust overlay opacity to inspect its boundary against the original grayscale anatomy.'],
      ['Inspect the mask boundary','Switch between the source and output, or adjust the mask opacity. This case demonstrates segmentation and is independent of the two cited classification studies.']
    ]
  }
};
function initial(){return {caseKey:'tb',step:0,camera:'auto',playing:false,reviewed:false,original:false,opacity:65};}
function visibleScene(s){return s.camera==='auto'?['lab','lab','orbit','orbit','ward'][s.step]:s.camera;}
function update(s,a){
  const move = n=>({...s,step:Math.max(0,Math.min(4,n)),playing:false,reviewed:false,original:false});
  switch(a.kind){
    case 'case': return Object.hasOwn(CASES,a.key)?{...initial(),caseKey:a.key}:s;
    case 'scene': return ['lab','orbit','ward','auto'].includes(a.key)?{...s,camera:a.key}:s;
    case 'jump': return Number.isFinite(a.step)?move(Math.round(a.step)):s;
    case 'next': return move(s.step+1);
    case 'back': return move(s.step-1);
    case 'advance':
      if(!s.playing)return s;
      // With loop on, the last step wraps back to acquisition and playback never stops.
      if(a.loop&&s.step===4)return {...initial(),caseKey:s.caseKey,camera:s.camera,opacity:s.opacity,playing:true};
      return {...move(s.step+1),playing:Boolean(a.loop)||s.step<3};
    case 'play': return s.step===4?{...initial(),caseKey:s.caseKey,camera:s.camera,playing:true}:{...s,playing:true};
    case 'pause': return {...s,playing:false};
    case 'replay': return {...initial(),caseKey:s.caseKey,camera:s.camera,playing:true};
    case 'review': return s.step===4?{...s,reviewed:true,playing:false}:s;
    case 'input': return s.step>=3?{...s,original:!s.original}:s;
    case 'overlay': return Number.isFinite(a.value)?{...s,opacity:Math.max(0,Math.min(100,a.value))}:s;
    default:return s;
  }
}
if(typeof module!=='undefined' && module.exports) module.exports={initial,update,visibleScene,CASES,STAGES};

// Orthographic software renderer. All geometry uses XYZ world coordinates;
// each frame is projected from the active camera and depth-sorted.
const TAU=Math.PI*2;
const blend=(a,b,t)=>a+(b-a)*t;
function seedRandom(seed){
  return ()=>{seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296;};
}
function frameRenderer(canvas,yaw,tilt){
  const ctx=canvas.getContext('2d');
  if(!ctx)return null;
  const w=canvas.clientWidth,h=canvas.clientHeight,dpr=Math.min(window.devicePixelRatio||1,Number(canvas.dataset&&canvas.dataset.dpr)||1.75);
  if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){
    canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
  }
  ctx.setTransform(dpr,0,0,dpr,0,0);
  const scale=Math.min(w/10.9,h/6.6);
  const cy=Math.cos(yaw),sy=Math.sin(yaw),ct=Math.cos(tilt),st=Math.sin(tilt);
  const paint=[],hits=[];
  function project([x,y,z]){
    const depth=z*cy+x*sy;
    return [w*.5+(x*cy-z*sy)*scale,h*(.52-.12*Math.max(0,tilt-.25)/.55)+(-(y-2)*ct+depth*st)*scale,depth*ct+(y-2)*st];
  }
  function enqueue(points,draw,bias=0){
    const projected=points.map(project);
    paint.push([projected.reduce((sum,p)=>sum+p[2],0)/points.length+bias,()=>draw(projected)]);
  }
  function path(points,fill,stroke,width=1,closed=true,bias=0){
    enqueue(points,ps=>{
      ctx.beginPath();ctx.moveTo(ps[0][0],ps[0][1]);
      for(const [x,y] of ps.slice(1))ctx.lineTo(x,y);
      if(closed)ctx.closePath();
      if(fill){ctx.fillStyle=fill;ctx.fill();}
      if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.stroke();}
    },bias);
  }
  function line(points,color,width=1,bias=0){path(points,null,color,width,false,bias);}
  // Batched primitives: many shapes, one sort entry and one fill/stroke call.
  // Used where order inside the group cannot matter (translucent point volumes,
  // floor grids, tick rings, front faces of a convex mesh).
  function groupDepth(polys,bias){
    let sum=0,n=0;
    for(const ps of polys)for(const q of ps){sum+=q[2];n++;}
    return (n?sum/n:0)+bias;
  }
  function lines(polys,color,width=1,bias=0){
    if(!polys.length)return;
    const projected=polys.map(ps=>ps.map(project));
    paint.push([groupDepth(projected,bias),()=>{
      ctx.beginPath();
      for(const ps of projected){ctx.moveTo(ps[0][0],ps[0][1]);for(let i=1;i<ps.length;i++)ctx.lineTo(ps[i][0],ps[i][1]);}
      ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke();
    }]);
  }
  function fills(polys,fill,stroke,width=1,bias=0){
    if(!polys.length)return;
    const projected=polys.map(ps=>ps.map(project));
    paint.push([groupDepth(projected,bias),()=>{
      ctx.beginPath();
      for(const ps of projected){ctx.moveTo(ps[0][0],ps[0][1]);for(let i=1;i<ps.length;i++)ctx.lineTo(ps[i][0],ps[i][1]);ctx.closePath();}
      if(fill){ctx.fillStyle=fill;ctx.fill();}
      if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.stroke();}
    }]);
  }
  function dots(points,r,color,bias=0){
    if(!points.length)return;
    const projected=points.map(project),px=Math.max(.7,r*scale);
    paint.push([groupDepth([projected],bias),()=>{
      ctx.fillStyle=color;
      for(const [x,y] of projected)ctx.fillRect(x-px,y-px,px*2,px*2);
    }]);
  }
  function dot(pos,r,color){
    const px=Math.max(.7,r*scale);
    // Sub-2px dots are squares: identical at this size and several times cheaper than arc().
    enqueue([pos],px<2?([[x,y]])=>{ctx.fillStyle=color;ctx.fillRect(x-px,y-px,px*2,px*2);}
      :([[x,y]])=>{ctx.beginPath();ctx.arc(x,y,px,0,TAU);ctx.fillStyle=color;ctx.fill();});
  }
  function ring(x,y,z,rx,rz,color,width=1){
    const p=Array.from({length:65},(_,i)=>[x+rx*Math.cos(TAU*i/64),y,z+rz*Math.sin(TAU*i/64)]);
    line(p,color,width);
  }
  function disc(x,y,z,r,height,top,side){
    const baseLayer=y<.4?-10+y:0;
    const surface=[],sides=[];
    for(let i=0;i<48;i++){
      const a=TAU*i/48,b=TAU*(i+1)/48;
      const p=[x+r*Math.cos(a),y,z+r*Math.sin(a)],q=[x+r*Math.cos(b),y,z+r*Math.sin(b)];
      surface.push(p);sides.push([p,q,[q[0],y-height,q[2]],[p[0],y-height,p[2]]]);
    }
    fills(sides,side,side,.6,baseLayer);
    path(surface,top,null,1,true,baseLayer+.01);
  }
  function box(x,y,z,dx,dy,dz,col){
    const v=(i,j,k)=>[x+dx*i/2,y+dy*j/2,z+dz*k/2];
    const face=(a,b,c,d,f)=>path([a,b,c,d],f);
    face(v(-1,1,-1),v(1,1,-1),v(1,1,1),v(-1,1,1),col[0]);
    face(v(-1,-1,1),v(1,-1,1),v(1,1,1),v(-1,1,1),col[1]);
    face(v(-1,-1,-1),v(1,-1,-1),v(1,1,-1),v(-1,1,-1),col[1]);
    for(const i of [-1,1])face(v(i,-1,-1),v(i,-1,1),v(i,1,1),v(i,1,-1),col[2]);
  }
  function ellipsoid(x,y,z,rx,ry,rz,base,bias=0){
    // Shaded mesh with the light above the camera and to its left.
    // Front faces of a convex mesh never overlap, so faces are grouped into a few
    // shading levels and drawn as one entry at the mesh's depth.
    const v=(a,b)=>[x+rx*Math.cos(b)*Math.cos(a),y+ry*Math.sin(b),z+rz*Math.cos(b)*Math.sin(a)];
    const buckets=new Map();
    for(let j=0;j<9;j++)for(let i=0;i<18;i++){
      const a=TAU*i/18,b=-Math.PI/2+j*Math.PI/9,am=a+TAU/36,bm=b+Math.PI/18;
      const nx=Math.cos(am)*Math.cos(bm),ny=Math.sin(bm),nz=Math.sin(am)*Math.cos(bm);
      if(nx*sy*ct+ny*st+nz*cy*ct<-.15)continue;
      const light=Math.round((.65+.33*Math.max(-.5,-.44*nx+.73*ny+.52*nz))*14)/14;
      if(!buckets.has(light))buckets.set(light,[]);
      buckets.get(light).push([v(a,b),v(a+TAU/18,b),v(a+TAU/18,b+Math.PI/9),v(a,b+Math.PI/9)].map(project));
    }
    const order=[...buckets.keys()].sort((m,n)=>m-n);
    paint.push([project([x,y,z])[2]+bias,()=>{
      for(const light of order){
        const color='rgb('+base.map(c=>Math.round(c*light)).join(',')+')';
        ctx.beginPath();
        for(const ps of buckets.get(light)){ctx.moveTo(ps[0][0],ps[0][1]);for(let i=1;i<4;i++)ctx.lineTo(ps[i][0],ps[i][1]);ctx.closePath();}
        ctx.fillStyle=color;ctx.fill();ctx.strokeStyle=color;ctx.lineWidth=.45;ctx.stroke();
      }
    }]);
  }
  function label(pos,txt,color='#c5fff0',size=11){
    enqueue([pos],([[x,y]])=>{ctx.font='600 '+size+'px monospace';ctx.fillStyle=color;ctx.textAlign='center';ctx.fillText(txt,x,y);},.08);
  }
  // A textured quadrilateral in 3D. Orthographic projection allows affine mapping.
  function panel(x,y,z,ww,hh,texture){
    const pts=[[x-ww/2,y+hh/2,z],[x+ww/2,y+hh/2,z],[x-ww/2,y-hh/2,z]];
    enqueue(pts,([a,b,c])=>{
      ctx.save();ctx.transform((b[0]-a[0])/texture.width,(b[1]-a[1])/texture.width,
        (c[0]-a[0])/texture.height,(c[1]-a[1])/texture.height,a[0],a[1]);
      ctx.drawImage(texture,0,0);ctx.restore();
    },.06); // drawn just after its own bezel at every camera angle
  }
  function floor(accent){
    const grid=[];
    for(let i=-8;i<=8;i++){grid.push([[i,-.21,-7],[i,-.21,7]]);grid.push([[-8,-.21,i],[8,-.21,i]]);}
    lines(grid,accent,.6,-1e6);
  }
  function flush(bg,glow){
    ctx.clearRect(0,0,w,h);
    const grad=ctx.createRadialGradient(w*.52,h*.53,2,w*.51,h*.48,w*.73);
    grad.addColorStop(0,glow);grad.addColorStop(1,bg);ctx.fillStyle=grad;ctx.fillRect(0,0,w,h);
    ctx.lineJoin='round';ctx.lineCap='round';
    paint.sort((a,b)=>a[0]-b[0]).forEach(item=>item[1]());
  }
  return {path,line,lines,fills,dot,dots,ring,disc,box,ellipsoid,label,panel,project,flush,floor,hits};
}

const textures=new Map();
function scanTexture(key,processed=false,mask=0){
  const cacheKey=key+'-'+processed+'-'+mask;
  if(textures.has(cacheKey))return textures.get(cacheKey);
  const c=document.createElement('canvas');c.width=240;c.height=240;
  const g=c.getContext('2d'), rnd=seedRandom(73);
  const el=(x,y,rx,ry,col,rot=0)=>{g.beginPath();g.ellipse(x,y,rx,ry,rot,0,TAU);g.fillStyle=col;g.fill();};
  g.fillStyle=key==='wbc'?'#e9cbd3':'#08141a';g.fillRect(0,0,240,240);
  if(key==='tb'){
    el(120,129,91,111,'#799196');
    for(const d of [-1,1]){
      el(120+d*39,124,32,77,'#192e37',d*.12);
      for(let i=0;i<10;i++){
        g.beginPath();g.moveTo(120+d*8,47+i*14);g.quadraticCurveTo(120+d*32,47+i*15,120+d*72,69+i*12);
        g.strokeStyle='#a3bdc09a';g.lineWidth=3.6;g.stroke();
      }
    }
    el(133,168,26,35,'#829b9e',.3);g.fillStyle='#a2b9b65c';g.fillRect(117,20,6,194);
  } else if(key==='wbc'){
    for(let i=0;i<80;i++){const x=rnd()*240,y=rnd()*240,r=6+rnd()*9;el(x,y,r*1.3,r,'#c87f95',rnd());el(x,y,r*.48,r*.5,'#ddb0b9');}
    el(121,122,52,48,'#ab8cba');el(121,122,48,44,'#dfcedf');
    for(let i=0;i<130;i++){const a=rnd()*TAU,r=Math.sqrt(rnd())*43;el(121+Math.cos(a)*r,122+Math.sin(a)*r,1.1,1.2,'#b695ae');}
    for(const [x,y,t] of [[102,117,-.4],[125,103,.6],[138,129,-.4]])el(x,y,12,20,'#684779',t);
    if(processed){const clipped=document.createElement('canvas');clipped.width=clipped.height=240;clipped.getContext('2d').drawImage(c,50,50,140,140,0,0,240,240);g.drawImage(clipped,0,0);}
  }else{
    el(120,120,83,103,'#c4cdcf');el(120,120,78,97,'#45545a');
    for(const d of [-1,1]){
      el(120+d*33,120,39,85,'#899295',d*.055);
      for(let i=0;i<15;i++){const y=48+i*10;g.beginPath();g.moveTo(120+d*9,y);
        g.bezierCurveTo(120+d*58,y-13,120+d*22,y+18,120+d*(47+12*Math.sin(i)),y+4);
        g.strokeStyle='#586267';g.lineWidth=2;g.stroke();}
      el(120+d*10,120,6,22,'#36434a',d*.3);
    }
    el(153,108,15,18,'#c4c9c6',.23);
  }
  if(key!=='wbc'){
    const im=g.getImageData(0,0,240,240);
    for(let i=0;i<im.data.length;i+=4){
      const noise=(rnd()-.5)*12;
      for(let j=0;j<3;j++)im.data[i+j]=Math.min(255,Math.max(0,(im.data[i+j]+noise)*(processed?1.06:1)));
    }g.putImageData(im,0,0);
  }
  if(key==='mri'&&mask){el(153,108,15,18,'rgba(250,132,97,'+mask/100+')',.23);}
  // Limit slider-generated texture retention.
  if(textures.size>40)textures.clear();
  textures.set(cacheKey,c);return c;
}

// Small always-on motion helpers: particles drifting upward and a bead travelling along a polyline.
function motes(r,t,color,n=26,seed=7){
  const rng=seedRandom(seed),pts=[];
  for(let i=0;i<n;i++){
    const x=(rng()-.5)*7.4,z=(rng()-.5)*4.6,speed=.18+rng()*.32,off=rng()*4.4;
    pts.push([x+.12*Math.sin(t*.7+i),.25+((off+t*speed)%4.4),z]);
  }
  r.dots(pts,.024,color,-5);
}
function pulse(r,pts,u,color,size=.05){
  const seg=[];let total=0;
  for(let i=1;i<pts.length;i++){const d=Math.hypot(...pts[i].map((v,k)=>v-pts[i-1][k]));seg.push(d);total+=d;}
  let left=((u%1)+1)%1*total;
  for(let i=0;i<seg.length;i++){
    if(left<=seg[i]||i===seg.length-1){
      const f=seg[i]?Math.min(1,left/seg[i]):0;
      r.dot(pts[i].map((v,k)=>v+(pts[i+1][k]-v)*f),size,color);return;
    }
    left-=seg[i];
  }
}
function lungVolume(r,phase){
  const breathe=1+.04*Math.sin((phase||0)*1.5);
  const pos=(d,t,a)=>{
    const radius=breathe*Math.pow(Math.max(0,Math.sin(Math.PI*Math.pow(t,.55))),.55)*(1.13-.15*t);
    const inner=Math.max(0,-d*Math.cos(a));
    const notch=(d===1?.20:.08)*inner*Math.exp(-Math.pow((t-.47)/.19,2));
    return [d*(.64+.15*(1-t)-.11*t)+.77*radius*Math.cos(a)+d*notch,
      .72+3.52*t+(.22*inner+.13*Math.sin(a))*(1-t),.74*radius*Math.sin(a)-.05];
  };
  for(const d of [-1,1]){
    const rings=[],points=[],meridians=[],bronchi=[];
    for(let j=1;j<30;j++){
      const t=j/30;
      rings.push(Array.from({length:45},(_,i)=>pos(d,t,i*TAU/44)));
      for(let i=0;i<38;i+=2)points.push(pos(d,t,(i+j*.4)*TAU/38));
    }
    for(let i=0;i<14;i++)meridians.push(Array.from({length:25},(_,j)=>pos(d,j/24,i*TAU/14)));
    for(let i=0;i<7;i++){
      const y=2.75-i*.23;
      bronchi.push([[d*.14,3.45,0],[d*.56,2.76,.12],[d*.65,y,.19],[d*(.96+i*.018),y-.25,.24]]);
    }
    r.lines(rings,'rgba(111,246,222,.32)',.9);
    r.lines(meridians,'#70dac553',.85);
    r.dots(points,.012,'#9effe3',.01);
    r.lines(bronchi,'#c0ffecb0',1.6,.02);
  }
  r.lines(Array.from({length:9},(_,i)=>Array.from({length:33},(_,k)=>[.13*Math.cos(TAU*k/32),3.5+i*.105,-.03+.13*Math.sin(TAU*k/32)])),'#c6fff5a8',1.6);
  r.line([[0,4.35,0],[0,3.45,0],[-.60,2.78,0]],'#b3f9e6',1.5);
  r.line([[0,3.45,0],[.60,2.78,0]],'#b3f9e6',1.5);
}
function cellVolume(r,time=0){
  r.ellipsoid(0,2.32,0,1.28,1.02,1.12,[191,156,205]);
  for(const [x,y,z] of [[-.44,2.36,.73],[.04,2.65,.88],[.48,2.23,.78]])r.ellipsoid(x,y,z,.39,.38,.32,[111,75,144]);
  const rng=seedRandom(49),granules=[];
  for(let i=0;i<78;i++){
    const a=rng()*TAU+time*.35,t=rng()*Math.PI;
    granules.push([1.29*Math.sin(t)*Math.cos(a),2.32+1.03*Math.cos(t),1.13*Math.sin(t)*Math.sin(a)]);
  }
  r.dots(granules,.025,'#e5cce5',.6);
  for(const [x,y,z] of [[-1.65,1.25,.1],[1.62,2.92,-.5],[.95,1.06,.95]])r.ellipsoid(x,y,z,.39,.12,.32,[200,130,153]);
}
function brainVolume(r,time=0){
  for(const d of [-1,1]){
    r.ellipsoid(d*.55,2.35,0,.70,1.00,.99,[174,180,203]);
    const gyri=[];
    for(let j=0;j<12;j++){
      const t=(j+.5)/12*Math.PI,y=2.35+Math.cos(t)*1.02,rad=Math.sin(t);
      gyri.push(Array.from({length:54},(_,i)=>{
        const a=TAU*i/53;
        return [d*.55+.705*rad*Math.cos(a),y+.06*Math.sin(6*a+j+time*1.6),rad*Math.sin(a)];
      }));
    }
    r.lines(gyri,'#656b8eb0',1.3,.02);
  }
}

function monitor(r,s,x,y,z,w,h){
  r.box(x,y,z-.08,w+.12,h+.12,.12,['#789eab','#284554','#597581']);
  r.panel(x,y,z+.01,w,h,scanTexture(s.caseKey,s.step>0&&!s.original,s.caseKey==='mri'&&s.step>=3&&!s.original?Math.round(s.opacity*(s.reveal??1)):0));
}
function lab(r,s,t){
  r.floor('#51adac2c');
  r.disc(0,.12,0,2.54,.28,'#25454f','#152a36');
  r.disc(0,.20,0,2.25,.08,'#173842','#395963');
  for(const radius of [1.63,1.87,2.17,2.48])r.ring(0,.23,0,radius,radius,'#78ecdd',radius===2.17?2.4:.95);
  r.lines(Array.from({length:60},(_,i)=>{
    const a=i*TAU/60+t*.14,inner=i%5===0?2.25:2.35;
    return [[Math.cos(a)*inner,.24,Math.sin(a)*inner],[Math.cos(a)*2.43,.24,Math.sin(a)*2.43]];
  }),'#8df7df',1);
  motes(r,t,'#9dfbe4b0');
  if(s.caseKey==='tb')lungVolume(r,t);else if(s.caseKey==='wbc')cellVolume(r,t);else brainVolume(r,t);
  if(s.step<2){
    const y=.9+3*(.5+.5*Math.sin(t*.95-.14));
    r.path([[-1.65,y,-1],[1.65,y,-1],[1.65,y,1],[-1.65,y,1]],'#74fbdb1c','#8cffdf9c',1.1);
  }else{
    for(let i=0;i<CASES[s.caseKey].branches.length;i++){
      const x=-.65+i*.62;
      const branch=[[x,3.35,-.8],[x,3.8,-1.1],[1.7,3.8,-1.1]];
      r.line(branch,'#8ef7df',1.7);
      pulse(r,branch,t*.55+i*.33,'#f2fffa',.06);
    }
  }
  monitor(r,s,-3.05,2.48,-.9,1.48,1.48);
  r.label([-3.04,3.48,-.87],s.step===0?'SOURCE IMAGE':'MODEL INPUT','#a4d6cf',10);
  r.box(-3.05,.79,-.9,.08,1.7,.09,['#537f80','#254552','#416371']);
  r.line([[1.05,2.4,.3],[1.92,2.94,.3],[3.32,2.94,.3]],'#8af5d897',1.1);
  r.dot([1.05,2.4,.3],.045+.02*Math.sin(t*3),'#d3fff1');
  pulse(r,[[1.05,2.4,.3],[1.92,2.94,.3],[3.32,2.94,.3]],t*.4,'#eafff6',.045);
  const label=s.step>=3&&!s.original?CASES[s.caseKey].output.toUpperCase():['SCAN PLANE','INPUT GRID','FEATURE MAP'][Math.min(s.step,2)];
  r.label([2.67,3.08,.3],label,'#bcf8e2',10);
}

function ward(r,s,t){
  r.floor('#ac89ca29');
  motes(r,t,'#e2c9ffa0',20,11);
  r.disc(0,.08,0,3.82,.20,'#363049','#25223a');
  r.ring(0,.10,0,3.64,3.64,'#a28db8',1);
  // Wheeled examination bed with pillow, patient, blanket, rails and caster frame.
  for(const x of [-1.55,1.55])for(const z of [-.56,.56]){
    r.box(x,.56,z,.12,.78,.12,['#acb1be','#7a8298','#555a76']);
    r.ellipsoid(x,.21,z,.17,.17,.11,[83,87,116]);
  }
  r.box(0,.95,0,4.1,.22,1.72,['#e0dee9','#aab4c6','#8692aa']);
  r.box(0,1.13,0,4.04,.19,1.66,['#d6d1e7','#c4bed7','#a397b6']);
  // Patient parts rest on the mattress: bias them past the bed faces.
  r.ellipsoid(-1.43,1.31,0,.43,.26,.6,[241,234,241],1);
  r.ellipsoid(-1.39,1.54,0,.31,.33,.30,[204,158,145],1.1);
  r.ellipsoid(-1.58,1.59,-.02,.21,.27,.28,[85,63,78],1.15);
  r.ellipsoid(.29,1.37,.02,1.35,.32,.65,[145,127,177],1);
  for(const z of [-.8,.8])r.line([[-.81,1.02,z],[-.81,1.43,z],[.96,1.43,z],[.96,1.02,z]],'#d1c8df',2.2);
  // Clinician in a coat, with arms pointing to the review screen.
  const x=1.64,z=-1.13;
  for(const dx of [-.19,.19]){r.box(x+dx,.72,z,.27,1.16,.3,['#5e697c','#536072','#434c63']);r.ellipsoid(x+dx,.2,z+.1,.20,.12,.27,[62,56,77]);}
  r.ellipsoid(x,2.01,z,.48,.91,.34,[224,221,236]);
  r.ellipsoid(x,3.03,z,.28,.35,.27,[200,151,134]);
  r.ellipsoid(x,3.25,z-.04,.28,.18,.28,[74,54,77]);
  r.line([[x-.35,2.47,z+.02],[x-.56,2.13,z+.2],[x-.94,2.39,z+.19]],'#c8c2d9',8);
  r.dot([x-.94,2.39,z+.19],.09,'#e1b6a5');
  // Coat lapels, pocket, badge and facial features remain attached while orbiting.
  r.path([[x-.20,2.67,z+.23],[x,2.49,z+.36],[x-.12,2.20,z+.35]],'#a1abc7');
  r.path([[x+.20,2.67,z+.23],[x,2.49,z+.36],[x+.10,2.20,z+.35]],'#bdc5d7');
  r.line([[x,2.40,z+.35],[x,1.64,z+.34]],'#c4c3d7',1.4);
  r.box(x+.23,2.24,z+.32,.16,.11,.035,['#92c8c3','#86c1b5','#56978b']);
  r.line([[x+.37,2.43,z],[x+.48,2.10,z+.12],[x+.40,1.92,z+.24]],'#c1bbd3',7);
  r.dot([x+.40,1.9,z+.24],.08,'#ddb1a1');
  for(const dx of [-.09,.09])r.dot([x+dx,3.06,z+.25],.018,'#59464b');
  // Companion robot from the bedside reference.
  r.ellipsoid(-2.62,.62,1.0,.3,.46,.27,[219,211,231]);r.ellipsoid(-2.62,1.23,1,.39,.29,.31,[223,221,233]);
  r.ellipsoid(-2.60,1.22,1.24,.28,.18,.10,[59,55,83]);
  const blink=Math.sin(t*1.3)>.96?.012:.04;
  for(const dx of [-.096,.096])r.dot([-2.61+dx,1.25,1.335],blink,'#b7fbeb');
  const mx=-.62,mz=-2.48;
  monitor(r,s,mx,2.95,mz,1.69,1.58);
  r.label([mx,4.03,mz],'REVIEW DISPLAY','#e2cdef',10);
  r.label([mx,1.9,mz+.02],s.step>=3&&!s.original?CASES[s.caseKey].output.toUpperCase():'SOURCE IMAGE','#f1dfff',11);
  r.ring(-2.62,.13,1,.52+.04*Math.sin(t*2),.52+.04*Math.sin(t*2),'#c8a3ef',1.8);
  r.ring(0,.11,0,3.3+.12*Math.sin(t*.8),3.3+.12*Math.sin(t*.8),'#c8a3ef66',1);
  pulse(r,[[mx,2.16,mz+.05],[.4,2.4,-1.8],[x-.94,2.39,z+.19]],t*.35,'#f4e6ff',.05);
}

const DASH_COLORS=['#65c5bd','#7fa5dd','#a19bcf','#e89375','#d4c684'];
function dashboard(r,s,t){
  r.floor('#57a5b229');
  r.disc(0,.24,0,3.47,.36,'#324955','#162b38');
  r.ring(0,.26,0,3.35,3.35,'#b9ddd9',1);
  motes(r,t,'#c9f3ecaa',18,23);
  r.lines(Array.from({length:48},(_,i)=>{
    const a=i*TAU/48-t*.1,o=i%4?3.62:3.72;
    return [[Math.cos(a)*3.55,.27,Math.sin(a)*3.55],[Math.cos(a)*o,.27,Math.sin(a)*o]];
  }),'#9fd6cf',1);
  function pt(a,rad,y){return [Math.cos(a)*rad,y,Math.sin(a)*rad];}
  for(let i=0;i<5;i++){
    const active=i===s.step,top=active?.81+.05*Math.sin(t*2.2):.52,from=-1.85+i*TAU/5+.028,to=from+TAU/5-.06;
    const upper=[],inner=[];
    for(let j=0;j<=20;j++){
      const a=blend(from,to,j/20);
      upper.push(pt(a,3.0,top));inner.push(pt(a,1.82,top));
      if(j>0){
        const prev=upper[j-1];
        r.path([prev,upper[j],pt(a,3.0,.25),[prev[0],.25,prev[2]]],active?'#367f7c':'#304955');
      }
    }
    r.path([...upper,...inner.reverse()],DASH_COLORS[i],active?'#ebfff8':'#44606c',active?2:1);
    const avg=(from+to)/2,anchor=pt(avg,2.42,top+.06);
    r.label(anchor,String(i+1),'#112c39',15);
    r.hits.push({step:i,polygon:[...upper,...inner].map(v=>r.project(v))});
    if(active)r.dot(pt(avg,3.16,top+.07),.055,'#eaffee');
  }
  r.disc(0,.84,0,1.43,.57,'#355361','#213b4a');
  r.ring(0,.86,0,1.29,1.29,'#abdace',1.8);
  // Outboard stage counter and a small input/output stack echo the analytics reference.
  for(let i=0;i<5;i++){
    const height=i<=s.step?.24+.19*i:.15;
    r.box(-3.60+i*.18,height/2+.3,-1.47,.10,height,.13,['#9bd6bf','#59988d','#477780']);
  }
  r.label([-3.25,1.72,-1.48],'PATHWAY','#a9cec7',9);
  r.line([[3.10,.38,-1.6],[3.39,1.36,-1.6],[3.96,1.36,-1.6]],'#91c6c5',1);
  r.label([3.64,1.56,-1.6],String(s.step+1)+' / 5','#d3e9df',10);
  const data=CASES[s.caseKey];
  if(s.step===2){
    data.branches.forEach((b,i)=>{
      const x=(i-(data.branches.length-1)/2)*1.58;
      r.box(x,2.67,-.31,1.38,.55,.30,['#87b4af','#2a5360','#487981']);
      r.label([x,2.62,-.135],b,'#f0fff6',10);
      r.line([[x,2.38,-.31],[x,2.08,0],[0,1.54,.12]],DASH_COLORS[i],2.2);
      const a=(t*.43+i*.3)%1;
      r.dot([x*(1-a),2.02-.48*a,.12*a],.055,'#ecffe8');
    });
    r.label([0,1.26,.22],s.caseKey==='mri'?'DECODER':'FEATURE FUSION','#ecfff3',10);
  }else{
    monitor(r,s,0,2.14,-.18,1.82,1.68);
    r.label([0,3.28,-.12],s.step>=3&&!s.original?data.output.toUpperCase():data.modality.toUpperCase(),'#dcfff1',11);
  }
}

// One player per walkthrough. The standalone page mounts a full player on `document`;
// the portfolio mounts three compact players, one per case, that all run at once.
// Motion (camera drift, particles, pulses) never stops while a player is on screen.
// Step playback autoplays and loops; Pause only freezes the step sequence.
const HC_SCENES={
  lab:{name:'Imaging lab',number:'01',yaw:.27,tilt:.25,background:'#091b27',glow:'#22444a',draw:lab},
  ward:{name:'Bedside review',number:'02',yaw:-.22,tilt:.29,background:'#241c38',glow:'#584864',draw:ward},
  orbit:{name:'Decision dashboard',number:'03',yaw:.14,tilt:.63,background:'#122334',glow:'#34545b',draw:dashboard}
};
const HC_STEP_TIME=4400;

function hcInside(x,y,poly){
  let result=false;
  for(let i=0,j=poly.length-1;i<poly.length;j=i++){
    const [a,b]=poly[i],[c,d]=poly[j];
    if((b>y)!==(d>y)&&x<(c-a)*(y-b)/(d-b)+a)result=!result;
  }
  return result;
}

function createPlayer(root,options={}){
  const opt={caseKey:'tb',autoplay:true,loop:true,compact:false,fps:60,...options};
  const q=name=>root.querySelector('[data-hc="'+name+'"]')||(root===document?document.getElementById(name):null);
  const set=(name,fn)=>{const el=q(name);if(el)fn(el);};
  const canvas=q('scene');
  const hasContext=Boolean(canvas&&canvas.getContext('2d'));
  const api={};
  let state=update(initial(),{kind:'case',key:opt.caseKey});
  let angle=0,elevation=0,drift=0,drag=null,hitAreas=[],frameId=0,elapsed=0,lastTime=null,lastDraw=-1e9,phase=0;
  let inView=true,reveal=1,flat=!hasContext,frames=0;

  function caption(model){
    if(state.reviewed)return ['Review complete','You have followed this case from acquisition through review. Replay the sequence or explore another case.'];
    return model.steps[state.step];
  }
  function render(){
    const model=CASES[state.caseKey],camera=visibleScene(state),info=HC_SCENES[camera];
    const [title,text]=caption(model);
    set('case',el=>{el.value=state.caseKey;});
    set('sceneTag',el=>{el.textContent='SCENE '+info.number+' / 03';});
    set('sceneName',el=>{el.textContent=info.name;});
    set('stepCounter',el=>{el.textContent='STEP '+String(state.step+1).padStart(2,'0')+' / 05';});
    set('stageName',el=>{el.textContent=STAGES[state.step];});
    set('caseTag',el=>{el.textContent=model.modality;});
    set('stepTitle',el=>{el.textContent=title;});
    set('explanation',el=>{el.textContent=text;});
    set('modelName',el=>{el.textContent=model.model;});
    set('modelLabel',el=>{el.textContent=model.doi?'Published model':'Educational example';});
    set('paper',el=>{el.hidden=!model.doi;if(model.doi)el.href='https://doi.org/'+model.doi;else el.removeAttribute('href');});
    set('toggleInput',el=>{el.hidden=state.step<3;el.textContent=state.original?'Show output':'Show source';});
    set('review',el=>{el.hidden=state.step!==4||state.reviewed;});
    set('opacityLabel',el=>{el.hidden=state.caseKey!=='mri'||state.step<3||state.original;});
    set('opacity',el=>{el.value=state.opacity;});
    set('percent',el=>{el.textContent=state.opacity+'%';});
    set('play',el=>{el.textContent=state.playing?'Ⅱ Pause':'▶ Play';el.setAttribute('aria-pressed',String(state.playing));});
    set('back',el=>{el.disabled=state.step===0;});
    set('next',el=>{el.disabled=state.step===4;});
    set('steps',el=>{
      for(const b of el.children){
        if(Number(b.dataset.step)===state.step)b.setAttribute('aria-current','step');else b.removeAttribute('aria-current');
      }
    });
    set('cameras',el=>{for(const b of el.children)b.setAttribute('aria-pressed',String(b.dataset.camera===state.camera));});
    set('viewHint',el=>{el.textContent=flat?'Source / output view':camera==='orbit'?'Drag to orbit · Select a ring segment':'Drag to orbit';});
    if(canvas)canvas.hidden=flat;
    set('fallback',el=>{el.hidden=!flat;});
    set('flat',el=>{el.disabled=!hasContext;el.setAttribute('aria-pressed',String(flat));el.textContent=flat?'3D view':'2D view';});
    set('resetView',el=>{el.disabled=flat;});
    if(flat){
      set('flatScan',el=>{
        el.hidden=!hasContext;
        if(hasContext)el.src=scanTexture(state.caseKey,state.step>0&&!state.original,state.step>=3&&!state.original?state.opacity:0).toDataURL();
      });
      const description=state.step===2?model.branches.join(' + '):state.step>=3&&!state.original?model.output:model.modality;
      set('flatCaption',el=>{el.textContent=description;});
    }
    progress();
    draw();
  }
  function progress(){
    set('progress',el=>{el.style.width=((state.step+Math.min(1,elapsed/HC_STEP_TIME))/5*100).toFixed(2)+'%';});
  }
  function draw(){
    if(flat||!canvas||!inView||document.hidden)return;
    const scene=HC_SCENES[visibleScene(state)];
    // Gentle automatic camera drift on top of any user orbit.
    const yaw=scene.yaw+angle+.34*Math.sin(drift*.32);
    const tilt=Math.max(.09,Math.min(1.1,scene.tilt+elevation+.05*Math.sin(drift*.41)));
    const r=frameRenderer(canvas,yaw,tilt);
    if(!r)return;
    scene.draw(r,{...state,reveal},phase);
    r.flush(scene.background,scene.glow);hitAreas=r.hits;frames++;
  }
  function act(action){
    const before=state,previousScene=visibleScene(state);
    state=update(state,action);
    if(before.step!==state.step||['case','replay'].includes(action.kind)||(action.kind==='play'&&before.step===4)){
      elapsed=0;
      reveal=action.kind==='advance'&&state.step===3?0:1;
    }
    if(visibleScene(state)!==previousScene||action.kind==='case'){angle=0;elevation=0;}
    render();schedule();
  }
  function tick(now){
    frameId=0;
    if(!inView||document.hidden){lastTime=null;return;}
    const dt=lastTime===null?0:Math.min(200,now-lastTime);
    lastTime=now;
    phase+=dt/1000;reveal=Math.min(1,reveal+dt/1100);
    if(!drag)drift+=dt/1000;
    if(state.playing){
      elapsed+=dt;
      if(elapsed>=HC_STEP_TIME){act({kind:'advance',loop:opt.loop});return;}
    }
    if(now-lastDraw>=1000/opt.fps-2){
      if(lastDraw>0)adapt(now-lastDraw);
      lastDraw=now;progress();draw();
    }
    schedule();
  }
  // Adaptive resolution: if this scene keeps drawing below ~20 fps, lower its pixel
  // ratio in steps down to 1 so slow devices keep smooth motion instead of stuttering.
  let slowSum=0,slowCount=0;
  function adapt(interval){
    if(!canvas||!canvas.dataset)return;
    slowSum+=interval;slowCount++;
    if(slowCount<45)return;
    const avg=slowSum/slowCount;slowSum=slowCount=0;
    const cap=Number(canvas.dataset.dpr)||Math.min(window.devicePixelRatio||1,1.75);
    if(avg>50&&cap>1)canvas.dataset.dpr=String(Math.max(1,cap-.25));
  }
  function schedule(){
    if(!inView||document.hidden||flat){cancelAnimationFrame(frameId);frameId=0;lastTime=null;return;}
    if(!frameId)frameId=requestAnimationFrame(tick);
  }
  // In compact players every manual jump keeps the sequence playing.
  function jump(step){
    act({kind:'jump',step});
    elapsed=0; // choosing a step, even the current one, restarts its timer
    if(opt.compact)act({kind:'play'});
  }

  set('steps',el=>{
    for(const [i,name] of STAGES.entries()){
      const b=document.createElement('button');
      b.type='button';b.dataset.step=i;
      const number=document.createElement('span');number.className='num';number.textContent=i+1;number.setAttribute('aria-hidden','true');
      const label=document.createElement('span');label.className='lbl';label.textContent=name;
      b.append(number,label);
      if(opt.compact)b.setAttribute('aria-label','Step '+(i+1)+': '+name);
      b.addEventListener('click',()=>jump(i));el.append(b);
    }
  });
  set('cameras',el=>{for(const b of el.children)b.onclick=()=>act({kind:'scene',key:b.dataset.camera});});
  function switchCase(key){act({kind:'case',key});if(opt.autoplay)act({kind:'play'});}
  set('case',el=>{el.onchange=e=>switchCase(e.target.value);});
  set('play',el=>{el.onclick=()=>act({kind:state.playing?'pause':'play'});});
  for(const k of ['next','back','review','replay'])set(k,el=>{el.onclick=()=>act({kind:k});});
  set('toggleInput',el=>{el.onclick=()=>act({kind:'input'});});
  set('opacity',el=>{el.oninput=e=>act({kind:'overlay',value:Number(e.target.value)});});
  set('flat',el=>{el.onclick=()=>{flat=!flat;render();schedule();};});
  set('resetView',el=>{el.onclick=()=>{angle=elevation=0;draw();};});

  if(canvas){
    canvas.onkeydown=e=>{
      const shifts={ArrowLeft:[-.12,0],ArrowRight:[.12,0],ArrowUp:[0,.08],ArrowDown:[0,-.08]};
      if(!shifts[e.key])return;e.preventDefault();
      angle+=shifts[e.key][0];elevation=Math.max(-.5,Math.min(.8,elevation+shifts[e.key][1]));draw();
    };
    canvas.onpointerdown=e=>{
      if(!e.isPrimary||e.button!==0)return;
      drag={id:e.pointerId,x:e.clientX,y:e.clientY,yaw:angle,pitch:elevation,moved:false};
      canvas.setPointerCapture(e.pointerId);
    };
    canvas.onpointermove=e=>{
      if(!drag||drag.id!==e.pointerId)return;
      const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
      if(Math.abs(dx)+Math.abs(dy)>5)drag.moved=true;
      if(drag.moved){angle=drag.yaw-dx*.008;elevation=Math.max(-.5,Math.min(.8,drag.pitch+dy*.004));draw();}
    };
    canvas.onpointerup=e=>{
      if(!drag||drag.id!==e.pointerId)return;
      if(!drag.moved&&visibleScene(state)==='orbit'){
        const rect=canvas.getBoundingClientRect();
        const hit=hitAreas.find(a=>hcInside(e.clientX-rect.left,e.clientY-rect.top,a.polygon));
        if(hit)jump(hit.step);
      }
      drag=null;
    };
    canvas.onpointercancel=canvas.onlostpointercapture=()=>{drag=null;};
  }
  document.addEventListener('visibilitychange',()=>{schedule();if(!document.hidden)draw();});
  const frame=q('frame')||canvas;
  if(frame&&typeof ResizeObserver!=='undefined')new ResizeObserver(()=>draw()).observe(frame);
  if(frame&&typeof IntersectionObserver!=='undefined'){
    new IntersectionObserver(entries=>{inView=entries[entries.length-1].isIntersecting;draw();schedule();}).observe(frame);
  }

  api.act=act;
  api.state=()=>state;
  api.hits=()=>hitAreas;
  api.canvas=canvas;
  api.isFlat=()=>flat;
  api.frames=()=>frames;
  api.setCase=switchCase;
  if(opt.autoplay)act({kind:'play'});else render();
  schedule();
  return api;
}
if(typeof module!=='undefined'&&module.exports)module.exports={createPlayer};
