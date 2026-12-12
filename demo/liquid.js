// Refraction adapted from dashersw/liquid-glass-js, see vendor/LIQUID-GLASS-LICENSE.
(() => {
 const main=document.querySelector('[data-testid="stMain"]');
 const host=document.querySelector('.pad-view');
 if(!main||!host||host.dataset.glass)return;
 host.dataset.glass='1';
 const canvas=document.createElement('canvas');
 canvas.className='liquid-backdrop';
 canvas.setAttribute('aria-hidden','true');
 const T=window.THREE;
 let renderer;
 try{renderer=new T.WebGLRenderer({canvas,alpha:false})}catch{return}
 main.prepend(canvas);
 const scene=new T.Scene(),camera=new T.OrthographicCamera(-1,1,1,-1,0,2);
 camera.position.z=1;
 const uniforms={size:{value:new T.Vector2()},mouse:{value:new T.Vector2(-500,-500)},panels:{value:[new T.Vector4(),new T.Vector4()]}};
 const shader=new T.ShaderMaterial({uniforms,vertexShader:`
 varying vec2 uv0;
 void main(){uv0=vec2(uv.x,1.-uv.y);gl_Position=vec4(position.xy,0.,1.);}`,
 fragmentShader:`
 varying vec2 uv0;
 uniform vec2 size,mouse;
 uniform vec4 panels[2];
      // Function to calculate distance from rounded rectangle edge
      float roundedRectDistance(vec2 coord, vec2 size, float radius) {
        vec2 center = size * 0.5;
        vec2 pixelCoord = coord * size;
        vec2 toCorner = abs(pixelCoord - center) - (center - radius);
        float outsideCorner = length(max(toCorner, 0.0));
        float insideCorner = min(max(toCorner.x, toCorner.y), 0.0);
        return (outsideCorner + insideCorner - radius);
      }
 vec3 sky(vec2 p,float blur){
   vec2 q=p/size;
   vec3 col=vec3(.024,.037,.089);
   col+=vec3(.035,.12,.19)*exp(-6.*length((q-vec2(.1,.43))*vec2(.85,1.)));
   col+=vec3(.145,.076,.31)*exp(-4.3*length(q-vec2(.79,.29)));
   float y=q.y-.51+.14*sin(q.x*5.-3.)+.09*q.x;
   float x=q.x;
   vec3 ink=mix(vec3(.045,.47,.68),vec3(.49,.24,.92),smoothstep(.15,.83,x));
   col+=ink*.24*exp(-abs(y)*12.);
   for(int i=0;i<4;i++){
     float n=float(i);
     float d=abs(y+.026*n*sin(x*6.4+.9+n*.27)-.011*n);
     col+=ink*(.18/(1.+blur*5.))*exp(-d/(.003+blur*.024+n*.003));
   }
   col+=vec3(.045,.05,.11)*exp(-length(p-mouse)*.005);
   return col;
 }
 void main(){
   vec2 p=uv0*size;
   vec3 color=sky(p,0.);
   for(int i=0;i<2;i++){
     vec4 rect=panels[i];
     vec2 u_resolution=rect.zw;
     if(u_resolution.x<1.)continue;
     vec2 coord=(p-rect.xy)/u_resolution;
     float distFromEdgeShape=-roundedRectDistance(coord,u_resolution,27.);
     if(distFromEdgeShape<0.)continue;
     vec2 delta=p-rect.xy-.5*u_resolution;
     vec2 shapeNormal=normalize(sign(delta)*max(abs(delta)-.5*u_resolution+27.,0.)+.001*delta+vec2(.0001));
     const float u_baseDistance=.05,u_edgeDistance=.115,u_rimDistance=.65;
     const float u_warp=1.,u_baseIntensity=.002,u_edgeIntensity=.021,u_rimIntensity=.035,u_cornerBoost=.015,u_rippleEffect=.01;
        float distFromLeft = coord.x;
        float distFromRight = 1.0 - coord.x;
        float distFromTop = coord.y;
        float distFromBottom = 1.0 - coord.y;
        float distFromEdge = distFromEdgeShape / min(u_resolution.x, u_resolution.y);
        
        // Smooth glass refraction using shape-aware normal
        float normalizedDistance = distFromEdge * min(u_resolution.x, u_resolution.y);
        float baseIntensity = 1.0 - exp(-normalizedDistance * u_baseDistance);
        float edgeIntensity = exp(-normalizedDistance * u_edgeDistance);
        float rimIntensity = exp(-normalizedDistance * u_rimDistance);
        
        // Apply center warping only if warp is enabled, keep edge and rim effects always
        float baseComponent = u_warp > 0.5 ? baseIntensity * u_baseIntensity : 0.0;
        float totalIntensity = baseComponent + edgeIntensity * u_edgeIntensity + rimIntensity * u_rimIntensity;
        
        vec2 baseRefraction = shapeNormal * totalIntensity;
        
        float cornerProximityX = min(distFromLeft, distFromRight);
        float cornerProximityY = min(distFromTop, distFromBottom);
        float cornerDistance = max(cornerProximityX, cornerProximityY);
        float cornerNormalized = cornerDistance * min(u_resolution.x, u_resolution.y);
        
        float cornerBoost = exp(-cornerNormalized * 0.3) * u_cornerBoost;
        vec2 cornerRefraction = shapeNormal * cornerBoost;
        
        vec2 perpendicular = vec2(-shapeNormal.y, shapeNormal.x);
        float rippleEffect = sin(distFromEdge * 25.0) * u_rippleEffect * rimIntensity;
        vec2 textureRefraction = perpendicular * rippleEffect;
     vec2 refracted=p-(baseRefraction+cornerRefraction+textureRefraction)*600.;
     color=sky(refracted,1.-edgeIntensity)*.73+vec3(.042,.057,.092);
     float gloss=pow(abs(dot(shapeNormal,normalize(vec2(.56,.83)))),5.);
     color+=vec3(.61,.79,1.)*(.06*edgeIntensity+rimIntensity*(.1+.5*gloss));
     color+=vec3(.26,.41,.57)*exp(-length(p-mouse)*.006)*(.16+.48*edgeIntensity);
   }
   gl_FragColor=vec4(color,1.);
 }`});
 const plane=new T.PlaneGeometry(2,2);
 scene.add(new T.Mesh(plane,shader));
 // Touch scrolling is composited independently from WebGL. The glass on
 // these devices belongs to the card itself, leaving only the sky here.
 const localGlass=matchMedia('(max-width: 820px), (pointer: coarse)');
 let pending=false;
 const controller=new AbortController();
 const signal=controller.signal;
 function draw(){
   pending=false;
   if(!host.isConnected){
     controller.abort();observer.disconnect();watch.disconnect();
     plane.dispose();shader.dispose();renderer.dispose();canvas.remove();return;
   }
   const bounds=canvas.getBoundingClientRect();
   const w=Math.round(bounds.width),h=Math.round(bounds.height);
   if(!w||!h)return;
   if(canvas.width!==w||canvas.height!==h)renderer.setSize(w,h,false);
   uniforms.size.value.set(w,h);
   ['.st-key-game_card,.st-key-market_stats,.st-key-model_flow',
    '.st-key-score_card,.st-key-market_chart,.st-key-model_validation'].forEach((selector,i)=>{
     const card=main.querySelector(selector);
     const v=uniforms.panels.value[i];
     if(localGlass.matches||!card){v.set(0,0,0,0);return}
     observer.observe(card);
     const r=card.getBoundingClientRect();
     v.set(r.left-bounds.left,r.top-bounds.top,r.width,r.height);
   });
   renderer.render(scene,camera);
 }
 function invalidate(){if(!pending){pending=true;requestAnimationFrame(draw)}}
 const observer=new ResizeObserver(invalidate);
 const watch=new MutationObserver(invalidate);
 watch.observe(main,{childList:true,subtree:true});
 observer.observe(canvas);
 localGlass.addEventListener('change',invalidate,{signal});
 main.addEventListener('scroll',()=>{if(!localGlass.matches)invalidate()},{passive:true,signal});
 window.addEventListener('resize',invalidate,{signal});
 if(!matchMedia('(prefers-reduced-motion: reduce)').matches)
   main.addEventListener('pointermove',e=>{if(e.pointerType==="mouse"){uniforms.mouse.value.set(e.clientX,e.clientY);invalidate()}},{passive:true,signal});
 invalidate();
})();
