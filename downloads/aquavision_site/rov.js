'use strict';
const body=group(sea),hull=group(body),skid=0x182532,yellow=0xffbc11,rubber=0x0b151f,steel=0x96b3ba;
const rotors=[];
const floatShape=new T.Shape();
floatShape.moveTo(-.04,-.04);floatShape.lineTo(.04,-.04);
floatShape.quadraticCurveTo(.056,-.04,.056,-.024);floatShape.lineTo(.056,.024);
floatShape.quadraticCurveTo(.056,.04,.04,.04);floatShape.lineTo(-.04,.04);
floatShape.quadraticCurveTo(-.056,.04,-.056,.024);floatShape.lineTo(-.056,-.024);
floatShape.quadraticCurveTo(-.056,-.04,-.04,-.04);
const floatGeo=new T.ExtrudeGeometry(floatShape,{depth:.48,bevelSize:.003,bevelThickness:.012,bevelSegments:4});
function thruster(x,y,z,vertical,yaw){
 const mount=group(hull,x,y,z);mount.rotation.order='YXZ';mount.rotation.set(vertical?PI/2:0,yaw,0);
 const rim=at(mount,new T.Mesh(new T.TorusGeometry(.063,.012,10,36),material(skid)),0,0,.04);
 for(let k=0;k<24;k++){
  const a=k*PI/12;box(mount,skid,.066*cos(a),.066*sin(a),0,.012,.019,.08).rotation.z=a
 }
 const fan=group(mount,0,0,.025);rotors.push(fan);
 for(let i=0;i<5;i++){
  let pivot=group(fan);pivot.rotation.z=i*PI*.4;orb(pivot,steel,.031,0,0,.026,.011,.004).rotation.x=.48
 }
 rod(mount,rubber,0,0,0,.021,.095,'z');rod(mount,steel,0,0,.052,.009,.012,'z')
}
const lamp=new T.MeshBasicMaterial({color:0xb9ffef});
for(let s of [-1,1]){
 let x=.171*s;
 box(hull,skid,x,-.134,0,.048,.025,.56);
 box(hull,steel,x,.075,0,.03,.015,.54);
 at(hull,new T.Mesh(floatGeo,material(yellow)),x,.117,-.24);
 for(let q of [-1,1]){
  orb(hull,yellow,x,.117,q*.24,.056,.04,.039);
  box(hull,skid,x,.119,q*.148,.12,.089,.019);
  box(hull,skid,x,-.029,q*.215,.028,.21,.036);
  rod(hull,steel,x,.165,q*.148,.006,.009);
  thruster(.24*s,-.018,q*.169,false,-s*q*.46)
 }
 thruster(.087*s,.126,0,true,0);
 rod(hull,skid,x,.033,-.264,.032,.075,'z');rod(hull,lamp,x,.033,-.303,.025,.006,'z');
 rod(hull,s<0?0xff3344:0x17fcb5,x,.117,.278,.019,.014,'z');
 let curve=new T.CatmullRomCurve3([new V(x,0,.21),new V(x*.8,.057,.266),new V(x*.45,.075,.24),new V(0,.04,.22)]);
 hull.add(new T.Mesh(new T.TubeGeometry(curve,18,.008,8,false),material(s<0?0xd74229:rubber)))
}
for(let z of [-.21,.21])box(hull,steel,0,-.111,z,.365,.018,.032);
rod(hull,steel,0,0,0,.091,.46,'z');
for(let z of [-.225,-.148,.148,.225])rod(hull,skid,0,0,z,.1,.031,'z');
for(let s of [-1,1]){
 rod(hull,navy,0,0,.245*s,.077,.026,'z');
 orb(hull,0x12344b,0,0,.258*s,.064,.064,.055);
}
for(let i=0;i<8;i++)rod(hull,steel,.086*cos(i*PI/4),.086*sin(i*PI/4),.244,.005,.012,'z');
rod(hull,navy,0,-.112,0,.046,.09);orb(hull,0x12344b,0,-.151,0,.04,.028,.04);
const shadowROV=shadow(sea,0,0,1.1,1.5);
const mounts={front:group(body,0,0,-.32),down:group(body,0,-.185,0)};
mounts.down.rotation.x=-PI/2;
const fx=640/Math.tan(40*PI/180);
let heading=0,pitch=0,view='down',lastDrive=0,vel=new V(),keys=new Set(),spin=0;
const clamp=T.MathUtils.clamp;
function halt(){keys.clear();vel.set(0,0,0)}
function reset(){halt();body.position.set(-3.46,.77,4.88);body.rotation.order='YXZ';pitch=heading=0;body.rotation.set(0,0,0)}
reset();
function drive(dt){
 const delta=(a,b)=>Number(keys.has(a))-Number(keys.has(b));
 heading+=delta('e','q')*dt*1.22;pitch=clamp(pitch+delta('t','g')*dt,-1.18,1.18);
 body.rotation.set(pitch,-heading,0);
 let direction=new V(delta('d','a'),0,delta('s','w')).applyQuaternion(body.quaternion);
 direction.y+=delta('r','f');direction.clampLength(0,1);
 vel.lerp(direction.multiplyScalar(.63),1-exp(-7*dt));
 body.position.addScaledVector(vel,dt).clamp(new V(-4.58,.54,-9.58),new V(4.58,2.58,9.58));
 spin+=dt*(1.5+vel.length()*37);rotors.forEach((r,i)=>r.rotation.z=spin*(i%2?1:-1));
 shadowROV.position.set(body.position.x,.004,body.position.z);shadowROV.rotation.z=-heading;
 shadowROV.material.opacity=1-body.position.y*.29
}
function viewpoint(){
 body.updateMatrixWorld();
 mounts[view].getWorldPosition(eye.position);mounts[view].getWorldQuaternion(eye.quaternion)
}
function draw(now){
 const dt=clamp((now-lastDrive)/1000,0,.09);lastDrive=now;
 drive(dt);viewpoint();
 time.value=now/1000;
 dust.position.x=.16*sin(time.value*.35);dust.position.y=.08*sin(time.value*.27);
 renderWater();
}
for(const m of mats.values()){
 m.onBeforeCompile=shader=>{
  shader.uniforms.lightMapPool={value:field};shader.uniforms.waterTime=time;
  shader.vertexShader='varying vec3 waterP;\n'+shader.vertexShader.replace('#include <project_vertex>',`
    waterP=(modelMatrix*vec4(transformed,1.)).xyz;
    #include <project_vertex>`);
  shader.fragmentShader='uniform sampler2D lightMapPool;uniform float waterTime;varying vec3 waterP;\n'+shader.fragmentShader.replace('#include <opaque_fragment>',`
    vec2 q=waterP.xz+vec2(.32,.23)*waterP.y;
    vec3 poolA=texture2D(lightMapPool,q*.29+vec2(.012,.017)*waterTime).rgb;
    vec3 poolB=texture2D(lightMapPool,q.yx*.325+vec2(.01,-.013)*waterTime+.036*poolA.g).rgb;
    outgoingLight*=vec3(.81,.93,1.)*(.8+.34*poolA.r+.25*poolB.r+.14*poolB.g);
    outgoingLight+=vec3(.008,.025,.032)*(poolA.r+poolB.r);
    #include <opaque_fragment>`)
 }
}




