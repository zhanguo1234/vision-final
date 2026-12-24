'use strict';
const T=THREE,$=id=>document.getElementById(id),cam=$('cam'),V=T.Vector3;
const {sin,cos,exp,abs,min,max,floor,hypot,PI}=Math;
const renderer=new T.WebGLRenderer({canvas:cam,antialias:true,preserveDrawingBuffer:true});
renderer.setSize(1280,720,false);
const sea=new T.Scene(),eye=new T.PerspectiveCamera(2*Math.atan(360*Math.tan(40*PI/180)/640)*180/PI,16/9,.015,40);
sea.background=new T.Color(0x126586);sea.fog=null;
sea.add(new T.HemisphereLight(0xcafaff,0x679cbc,1.65));
const sun=new T.DirectionalLight(0xfff8df,2.1);sun.position.set(-3,8,4);sea.add(sun);
function at(parent,obj,x,y,z){parent.add(obj);obj.position.set(x,y,z);return obj}
const group=(p,x=0,y=0,z=0)=>at(p,new T.Group(),x,y,z);
const mats=new Map();
function material(m){
 if(m.isMaterial)return m;
 if(!mats.has(m))mats.set(m,new T.MeshPhongMaterial({color:m,shininess:47,specular:0x354956}));
 return mats.get(m)
}
const cube=new T.BoxGeometry(),ball=new T.SphereGeometry(1,28,18),tube=new T.CylinderGeometry(1,1,1,24);
function mesh(p,geo,m,x,y,z,w,h,d){const o=at(p,new T.Mesh(geo,material(m)),x,y,z);o.scale.set(w,h,d);return o}
const box=(p,m,x,y,z,w,h,d)=>mesh(p,cube,m,x,y,z,w,h,d);
const orb=(p,m,x,y,z,w,h=w,d=w)=>mesh(p,ball,m,x,y,z,w,h,d);
function rod(p,m,x,y,z,r,h,axis='y'){
 const o=mesh(p,tube,m,x,y,z,r,h,r);if(axis==='x')o.rotation.z=PI/2;if(axis==='z')o.rotation.x=PI/2;return o
}
let seed=7;
function rand(){seed=(seed*1664525+1013904223)>>>0;return seed/4294967296}
function texture(size,fn){
 let a=document.createElement('canvas');a.width=a.height=size;fn(a.getContext('2d'),size);
 let t=new T.CanvasTexture(a);t.wrapS=t.wrapT=T.RepeatWrapping;return t
}
// Periodic refracted light field, sampled twice with different drift.
const field=texture(512,(ctx,N)=>{
 let im=ctx.createImageData(N,N);
 for(let y=0;y<N;y++)for(let x=0;x<N;x++){
  let a=x*2*PI/N,b=y*2*PI/N,u=a+.21*sin(3*b+a)+.12*cos(5*a-b),v=b+.23*sin(3*a-b)+.1*sin(5*b+2*a);
  let w=sin(6*u+sin(5*v))+cos(7*v+sin(4*u))+.45*cos(9*u-5*v);
  let k=(y*N+x)*4;
  im.data.set([255/(1+26*w*w),128+60*sin(4*u+3*v)+48*cos(6*v)+18*sin(12*u),255*rand(),255],k)
 }
 ctx.putImageData(im,0,0)
});
const time={value:0};
function plane(w,h,x,y,z,rx,ry,kind){
 const mat=new T.ShaderMaterial({uniforms:{t:time,noise:{value:field},kind:{value:kind}},
 vertexShader:`varying vec3 P;void main(){P=(modelMatrix*vec4(position,1.)).xyz;gl_Position=projectionMatrix*viewMatrix*vec4(P,1.);}`,
 fragmentShader:`varying vec3 P;uniform sampler2D noise;uniform float t,kind;
 float stripe(float x,float width){return 1.-smoothstep(width,width+max(.001,fwidth(x)),abs(x));}
 void main(){
 vec3 dir=P-cameraPosition;float d=length(dir);
 vec2 p=kind<1.5?P.xz:(kind<2.5?P.xy:P.zy);
 vec3 a=texture2D(noise,p*.29+vec2(.012,.017)*t).rgb;
 vec3 b=texture2D(noise,p.yx*.325+vec2(.01,-.013)*t+.036*a.g).rgb;
 float sun=.22*a.r+.18*b.r+.15*a.g*b.g;
 vec3 col;
 if(kind<.5){
  vec2 s=p+.22*vec2(a.g,b.g);
  float lamp=stripe(mod(s.x+1.4,2.8)-1.4,.19)*stripe(mod(s.y+1.75,3.5)-1.75,.82);
    vec2 fine=texture2D(noise,p*.74+.062*a.g+vec2(.014,-.022)*t).rg;
  float ridge=pow(.52*a.g+.32*b.g+.16*fine.y,5.);
  float shimmer=1.45*ridge+.27*lamp+.12*fine.x;
  col=mix(vec3(.05,.39,.51),vec3(.58,.85,.88),a.g*.57+b.g*.35)+sun*.55+shimmer;
 }else{
  vec2 cell=p*6.;vec2 f=abs(fract(cell)-.5);
  float lines=max(smoothstep(.465-fwidth(cell.x),.5,f.x),smoothstep(.465-fwidth(cell.y),.5,f.y));
  float tint=texture2D(noise,(floor(cell)+.5)/512.).b;
  float lane=abs(mod(p.x,2.5)-1.25);
  float mark=kind<1.5?max(stripe(lane,.136)*step(abs(p.y),9.),stripe(abs(p.y)-8.9,.10)*step(lane,.51)):
   max(stripe(p.y-2.69,.094),max(stripe(lane,.09)*step(abs(p.y-1.45),.83),stripe(p.y-1.45,.08)*step(lane,.39)));
  float ao=kind<1.5?smoothstep(0.,.62,min(5.-abs(P.x),10.-abs(P.z))):smoothstep(0.,.48,P.y);
  col=mix(vec3(.60,.80,.77),vec3(.79,.92,.89),.22*tint+.23*a.g+sun);
  col*=vec3(.82,1.,1.)*(.84+.25*tint-.29*lines+.24*sun+.05*a.b)*(.58+.42*ao);
  float grit=texture2D(noise,p*.81).b;
  float stain=texture2D(noise,p*.36).g;
  col*=1.-.14*pow(stain,3.)-.06*grit-.08*lines*stain;
  col+=vec3(.8,.94,1.)*.11*pow(a.r*b.r,.6);
  if(kind>1.5)col*=.58+.12*P.y;
  col=mix(col,vec3(.025,.185,.25)+.19*sun,mark*.93);
 }
 if(kind<.5)col*=vec3(.86,.98,.9);
 else col*=.90+.07*sin(P.z*2.+P.x*1.7+t*.15);
 gl_FragColor=vec4(pow(max(col,vec3(0.)),vec3(2.2)),1.);
 }`});
 const o=at(sea,new T.Mesh(new T.PlaneGeometry(w,h),mat),x,y,z);o.rotation.set(rx,ry,0)
}
plane(10,20,0,0,0,-PI/2,0,1);plane(10,20,0,3,0,PI/2,0,0);
for(let s of [-1,1]){plane(10,3,0,1.5,s*10,0,s<0?0:PI,2);plane(20,3,s*5,1.5,0,0,-s*PI/2,3)}
const shadowTex=texture(128,(g,n)=>{const r=g.createRadialGradient(64,64,0,64,64,64);r.addColorStop(0,'#001628bb');r.addColorStop(1,'#00253100');g.fillStyle=r;g.fillRect(0,0,n,n)});
function shadow(p,x,z,w,d){
 const o=at(p,new T.Mesh(new T.PlaneGeometry(w,d),new T.MeshBasicMaterial({map:shadowTex,transparent:true,depthWrite:false})),x,.003,z);o.rotation.x=-PI/2;return o
}
const course=group(sea);
const metal=0x8ea9aa,navy=0x132c3e;
// Gate dimensions in metres, measured between pipe axes.
const redPipe=0xd33115,wrap=0x182225,coupler=0xe3e6d9;
function portal(x,z,angle){
 const p=group(course,x,0,z);p.rotation.y=angle;
 for(const side of [-1,1]){
  const u=side*.75;
  shadow(p,u,0,.17,1.45);
  rod(p,coupler,u,.025,0,.02,1.08,'z');
  rod(p,coupler,u,.315,0,.02,.59);
  rod(p,redPipe,u,1.2,0,.019,1.2);
  for(const k of [-1,1])rod(p,wrap,u,.025,k*.53,.022,.024,'z');
  for(const h of [.6,1.8]){
   orb(p,coupler,u,h,0,.028);
   rod(p,coupler,u-.027*side,h,0,.025,.056,'x');
   rod(p,coupler,u,h+(h<1?.004:-.022),0,.025,h<1?.095:.048);
   rod(p,wrap,u,h+(h<1?.071:-.071),0,.020,.055);
  }
  rod(p,coupler,u,.041,0,.029,.073);
 }
 for(const y of [.6,1.8]){
  rod(p,redPipe,0,y,0,.019,1.395,'x');
  for(let k of [-1,1])rod(p,wrap,k*.676,y,0,.020,.048,'x')
 }
 return p
}
const gate=portal(.12,2.3,-.16),gate2=portal(-.54,-1.65,.24),gate3=portal(.8,-6.1,-.33);

gate.position.set(-1.55,0,2);gate2.position.set(.09,0,.15);gate3.position.set(2.64,0,-1.65);
const extras=group(course);
for(let [x,y,z,m] of [[-1.5,1.7,3,0xf03833],[1.62,1.05,3.65,0xffda30],[2,1.85,-1,0x21bfc4],[-3,1.15,-2,0xffbc11],[2.4,1.4,7,0xdb3131]]){
 box(extras,navy,x,.05,z,.29,.1,.29);shadow(extras,x,z,.7,.6);rod(extras,navy,x,y/2,z,.007,y);
 orb(extras,m,x,y,z,.155,.177,.155);rod(extras,0xf6f4ce,x,y,z,.156,.028);rod(extras,navy,x,y-.17,z,.04,.065)
}
for(let z=-9;z<=9;z+=3){
 for(let s of [-1,1])box(course,0x1c4456,3.72*s,.006,z,.4,.01,.21);
}
for(let z of [2.5,3.1])rod(course,metal,-4.78,1.8,z,.022,2.4);
for(let i=0;i<8;i++)rod(course,metal,-4.78,.62+i*.31,2.8,.02,.6,'z');
const pts=new T.BufferGeometry();
pts.setAttribute('position',new T.Float32BufferAttribute(Array.from({length:14000},()=>[rand()*10-5,rand()*3,rand()*20-10]).flat(),3));
const dust=new T.Points(pts,new T.PointsMaterial({color:0xc3fafe,size:.008,transparent:true,opacity:.39,depthWrite:false}));sea.add(dust);
