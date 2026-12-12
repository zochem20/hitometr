// Use the arc's interpolated angle as the only clock for the percentage.
if (!window.hitometrScoreSync) {
  window.hitometrScoreSync = true;
  document.addEventListener('animationstart', event => {
    const track = event.target;
    if (event.animationName !== 'gauge-progress' || !track.matches('.gauge-track')) return;
    const label = track.parentElement.querySelector('.score')?.firstChild;
    if (!label) return;
    const finalText = label.data;
    const style = getComputedStyle(track, '::before');
    const target = parseFloat(style.getPropertyValue('--gauge-fill'));
    let frame;
    function finish() {
      cancelAnimationFrame(frame);
      label.data = finalText;
    }
    function update() {
      if (!track.isConnected) return;
      const angle = parseFloat(style.getPropertyValue('--shown-angle'));
      if (!Number.isFinite(angle) || angle >= target || style.animationName === 'none') {
        label.data = finalText;
        return;
      }
      label.data = (angle / 1.8).toFixed(1).replace('.', ',') + ' %';
      frame = requestAnimationFrame(update);
    }
    update();
    track.addEventListener('animationend', finish, {once:true});
    track.addEventListener('animationcancel', finish, {once:true});
  });
}

(async () => {
 await new Promise(resolve=>requestAnimationFrame(resolve));
 const el=document.querySelector('.pad-view');
 if (!el || el.dataset.live) return;
 el.dataset.live='1';
 if(window.CSS?.registerProperty && !window.hitometrAngle){
   CSS.registerProperty({name:"--shown-angle",syntax:"<angle>",inherits:false,initialValue:"0deg"});
   window.hitometrAngle=true;
 }
 const T=window.THREE, scene=new T.Scene(), camera=new T.PerspectiveCamera(28,1,.1,80);
 let renderer;
 try {renderer=new T.WebGLRenderer({canvas:el,alpha:true,antialias:true})}
 catch {el.parentElement.hidden=true;return}
 renderer.setPixelRatio(Math.min(window.devicePixelRatio,2));
 const pad=new T.Group();scene.add(pad);
 const material=(color,metalness=.25,roughness=.32)=>new T.MeshStandardMaterial({color,metalness,roughness});
 const shell=material(0xb5baff,.36,.25),dark=material(0x171a37),rubber=material(0x191c30,.08,.56),
 edge=material(0x565590,.6),panel=material(0x333465),base=material(0x090d20);
 const glow=c=>new T.MeshBasicMaterial({color:c});
 const ice=glow(0x69faff),pink=glow(0xff83c7),blue=glow(0x92adff),mint=glow(0x67ffca);
 function mesh(g,m,x=0,y=0,z=0,parent=pad){
   const obj=new T.Mesh(g,m);obj.position.set(x,y,z);parent.add(obj);return obj;
 }
 function slab(shape,m,z,d,b,parent=pad){
   return mesh(new T.ExtrudeGeometry(shape,{depth:d,bevelSegments:7,steps:1,bevelSize:b,bevelThickness:b,curveSegments:26}),m,0,0,z,parent);
 }
 function rounded(w,h,r){
   let a=w/2,b=h/2,s=new T.Shape();
   s.moveTo(-a+r,-b);s.lineTo(a-r,-b);s.quadraticCurveTo(a,-b,a,-b+r);s.lineTo(a,b-r);s.quadraticCurveTo(a,b,a-r,b);
   s.lineTo(-a+r,b);s.quadraticCurveTo(-a,b,-a,b-r);s.lineTo(-a,-b+r);s.quadraticCurveTo(-a,-b,-a+r,-b);return s;
 }
 function box(w,h,r,m,x,y,z,d=.03,b=.025,parent=pad){
   const o=slab(rounded(w,h,r),m,z,d,b,parent);o.position.set(x,y,z);return o;
 }
 function disc(r,h,m,x,y,z,parent=pad){
   const o=mesh(new T.CylinderGeometry(r,r,h,56),m,x,y,z,parent);o.rotation.x=Math.PI/2;return o;
 }
 const ring=(r,t,m,x,y,z,parent=pad)=>mesh(new T.TorusGeometry(r,t,12,60),m,x,y,z,parent);
 const mode=el.dataset.scene;
 const motions=[];
 function rod(a,b,r,m){
   const delta=b.clone().sub(a),center=a.clone().lerp(b,.5);
   const o=mesh(new T.CylinderGeometry(r,r,delta.length(),12),m,...center.toArray());
   o.quaternion.setFromUnitVectors(new T.Vector3(0,1,0),delta.normalize());
   return o;
 }
 const sphere=(v,r,m)=>mesh(new T.SphereGeometry(r,32,20),m,...v.toArray());
 if(mode==='market'){
   // Rounded columns, a luminous trend line and a layered plinth.
   box(4.15,.12,.06,panel,0,-1.23,-.64,1.28,.055);
   box(4.06,.02,.01,ice,0,-1.14,-.59,1.18,.009);
   box(4.1,.07,.03,edge,0,-1.08,-.62,1.24,.025);
   const colors=[0x4abde9,0x5389fa,0x7365e8,0xb47cff,0x66daf5];
   let prev;
   [.62,1.21,.95,1.74,2.25].forEach((h,i)=>{
     const x=(i-2)*.79;
     const m=material(colors[i],.24,.24);
     m.emissive.setHex(colors[i]);m.emissiveIntensity=.13;
     box(.49,h-.14,.052,m,x,-1+h*.5,-.29,.58,.064);
     const v=new T.Vector3(x,h-.63,.44);
     if(prev)rod(prev,v,.027,ice);
     sphere(v,.092,glow(0xecffff));
     ring(.117,.018,ice,x,v.y,.44);
     prev=v;
   });
 }else if(mode==='network'){
   // Three-dimensional layers with moving signals.
   const links=material(0x749bff,.3,.25);
   links.transparent=true;links.opacity=.56;links.depthWrite=false;
   const layers=[3,4,3,1].map((count,i)=>{
     const hue=[0x58ddff,0x7286ff,0xb080ff,0x6affeb][i];
     const m=material(hue,.38,.2);m.emissive.setHex(hue);m.emissiveIntensity=.3;
     return Array.from({length:count},(_,j)=>{
       const v=new T.Vector3((i-1.5)*1.31,(j-(count-1)/2)*.89,count===1?0:(j%2?-.48:.48));
       const r=count===1?.36:.225;
       sphere(v,r,m);
       ring(r+.022,.011,i===3?mint:blue,...v.toArray());
       return v;
     });
   });
   layers.slice(1).forEach((layer,i)=>layer.forEach((v,j)=>{
     layers[i].forEach((u,k)=>{
       rod(u,v,.013,links);
       if((j+k)%3===0||i===2){
         const pulse=sphere(u,.047,ice);
         motions.push(t=>pulse.position.lerpVectors(u,v,(t*.46+j*.35+k*.23+i*.18)%1));
       }
     });
   }));
   const halo=ring(.56,.023,mint,...layers[3][0].toArray());
   motions.push(t=>halo.rotation.y=.55*Math.sin(t));
 }else{
 // Mirrored grip contours and the gasket between the two case halves.
 const body=new T.Shape();
 body.moveTo(0,.92);body.bezierCurveTo(.8,.92,1.58,1.23,1.95,.62);
 body.bezierCurveTo(2.18,.25,2.52,-1.34,2.12,-1.45);
 body.bezierCurveTo(1.69,-1.62,1.38,-.57,.96,-.54);
 body.bezierCurveTo(.46,-.53,-.46,-.53,-.96,-.54);
 body.bezierCurveTo(-1.38,-.57,-1.69,-1.62,-2.12,-1.45);
 body.bezierCurveTo(-2.52,-1.34,-2.18,.25,-1.95,.62);
 body.bezierCurveTo(-1.58,1.23,-.8,.92,0,.92);
 slab(body,panel,-.31,.10,.197);
 slab(body,base,-.04,.04,.183);
 slab(body,shell,.16,.08,.196);
 const mask=new T.Shape();mask.moveTo(-.95,1);mask.lineTo(.95,1);
 mask.bezierCurveTo(.91,.34,1.45,-.08,1.16,-.52);
 mask.bezierCurveTo(.96,-.83,.58,-.54,0,-.55);
 mask.bezierCurveTo(-.58,-.54,-.96,-.83,-1.16,-.52);
 mask.bezierCurveTo(-1.45,-.08,-.91,.34,-.95,1);
 slab(mask,dark,.433,.026,.037);
 box(1.47,.62,.14,edge,0,.56,.499);
 box(1.41,.57,.13,panel,0,.56,.529);
 box(1.18,.014,.006,ice,0,.222,.512,.008,.006);
 for(const side of [-1,1]){
   const x=.81*side;
   box(.71,.18,.08,dark,1.44*side,1.115,-.09,.29,.066).rotation.z=-side*.11;
   box(.62,.27,.12,rubber,1.44*side,1.02,-.48,.24,.08);
   box(.075,.21,.03,dark,side*1.03,.73,.45).rotation.z=-side*.19;
   disc(.438,.085,base,x,-.24,.50);ring(.386,.046,edge,x,-.24,.55);ring(.35,.016,ice,x,-.24,.576);
   disc(.218,.18,dark,x,-.24,.63);disc(.306,.097,rubber,x,-.24,.745);
   ring(.269,.039,dark,x,-.24,.795);disc(.231,.021,rubber,x,-.24,.801);
   ring(.20,.006,edge,x,-.24,.815);
   box(.38,1.12,.18,rubber,1.87*side,-.55,-.51,.03,.046).rotation.z=side*.31;
   disc(.068,.022,base,side*1.32,.41,-.516);
 }
 disc(.145,.055,edge,0,-.15,.52);disc(.12,.046,base,0,-.15,.55);
 box(.11,.022,.008,ice,0,-.15,.578,.004,.004).rotation.z=.785;
 for(let i=-2;i<=2;i++)disc(.019,.02,base,i*.085,.084,.51);
 disc(.439,.021,edge,-1.54,.31,.441);
 for(let i=0;i<2;i++)box(.22,.75,.046,dark,-1.54,.31,.47,.12,.026).rotation.z=i*Math.PI/2;
 for(let i=0;i<4;i++){
   const a=i*Math.PI/2,x=1.54+.34*Math.cos(a),y=.31+.34*Math.sin(a);
   disc(.18,.044,edge,x,y,.458);disc(.157,.12,dark,x,y,.53);ring(.137,.017,panel,x,y,.59);
   if(i===0)ring(.08,.013,pink,x,y,.603);
   if(i===3)for(const d of [-1,1])box(.019,.19,.008,ice,x,y,.60,.004,.003).rotation.z=d*.785;
   if(i===1||i===2){
     const n=i===1?3:4;
     for(let j=0;j<n;j++){
       const t=2*Math.PI*j/n+(n===3?Math.PI/2:0);
       box(n===3?.17:.14,.016,.006,n===3?mint:blue,x+Math.cos(t)*.061,y+Math.sin(t)*.061,.601,.006,.003).rotation.z=t+Math.PI/2;
     }
   }
 }
 }
 scene.add(new T.HemisphereLight(0xfffaff,0x829aff,1.5));
 function light(c,x,y,z,intensity){
   const l=new T.DirectionalLight(c,intensity);l.position.set(x,y,z);scene.add(l);
 }
 light(0xfffaff,-3,6,6,2.15);light(0x47dfff,-6,1,-1,4);light(0xac65ff,5,2,0,4);light(0x656aff,0,-4,1,1.65);
 const toys=[];
 for(let i=0;i<3;i++){
   const toy=new T.Group();scene.add(toy);toys.push(toy);
   if(mode!=="pad")toy.scale.setScalar(.66);
   const m=material([0x64eaff,0xba78ff,0x8e93ff][i],.44,.2);
   if(!i)ring(.26,.073,m,0,0,0,toy);
   if(i===1)for(let k=0;k<2;k++)box(.11,.56,.03,m,0,0,0,.09,.024,toy).rotation.z=k*Math.PI/2;
   if(i===2)mesh(new T.OctahedronGeometry(.205),m,0,0,0,toy);
 }
 const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
 const [initialPitch,initialYaw,roll]=mode==='market'?[.28,-.38,.025]:mode==='network'?[.14,-.24,.08]:[-.34,-.32,.19];
 let pitch=initialPitch,yaw=initialYaw,drag=null,spin=0;
 function resize(){
   const w=el.clientWidth,h=el.clientHeight;if(!w||!h)return;
   renderer.setSize(w,h,false);camera.aspect=w/h;
   camera.position.z=Math.max(9.4,14/camera.aspect);camera.updateProjectionMatrix();
   const spread=Math.min(3.66,camera.aspect*camera.position.z*.197);
   toys[0].position.x=spread;toys[1].position.x=-spread;toys[2].position.x=spread*.83;
 }
 const observer=new ResizeObserver(resize);observer.observe(el);resize();
 function reset(){pitch=initialPitch;yaw=initialYaw;spin=0}
 el.ondblclick=reset;
 el.onpointerdown=e=>{el.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY];spin=0};
 el.onpointermove=e=>{
   if(!drag)return;
   const dx=e.clientX-drag[0],dy=e.clientY-drag[1];
   spin=Math.max(-.08,Math.min(.08,dx*.009));yaw+=dx*.014;pitch+=dy*.014;
   drag=[e.clientX,e.clientY];
 };
 el.onlostpointercapture=()=>{drag=null;if(reduced)spin=0};
 el.onkeydown=e=>{
   if(e.key==='Home')reset();
   else if(e.key.startsWith('Arrow')){
     yaw+=e.key==='ArrowRight'?.2:e.key==='ArrowLeft'?-.2:0;
     pitch+=e.key==='ArrowDown'?.2:e.key==='ArrowUp'?-.2:0;
   } else return;
   e.preventDefault();
 };
 let last=0;
 function render(now){
   if(!el.isConnected){
     observer.disconnect();scene.traverse(o=>{o.geometry?.dispose();o.material?.dispose()});renderer.dispose();return;
   }
   requestAnimationFrame(render);
   if(!drag && now-last<32)return;
   last=now;
   if(document.hidden||el.getBoundingClientRect().bottom<0)return;
   const t=reduced?0:now*.001;
   if(!drag){yaw+=spin;spin*=.88}
   pad.rotation.set(pitch,yaw+Math.sin(t*.68)*.08,roll,'YXZ');
   motions.forEach(step=>step(t));
   pad.position.y=(mode==='market'?-.18:mode==='network'?0:.12)+Math.sin(t*1.65)*.065;
   toys.forEach((o,i)=>{o.position.y=[.79,-.56,-1.13][i]+Math.sin(t*1.45+i)*.15;o.rotation.set(.36+t*.22,.43+yaw*.22+t*.37,.6+t*.22)});
   renderer.render(scene,camera);
 }
 requestAnimationFrame(render);
})().catch(err=>console.error(err));
