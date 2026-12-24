'use strict';
const habitat=group(course,-3.46,0,0),grass=0x28974a;
const cord=0xe6bf65,nylon=0x273134,panelEdge=0xcac9b5;
const paperMat=(paint,gloss)=>{
 const map=texture(768,(g,n)=>{
  g.fillStyle='#eeeede';g.fillRect(0,0,n,n);paint(g,n);
  for(let i=0;i<n;i+=15){g.fillStyle='#635c4111';g.fillRect(i,0,3,n);g.fillStyle='#ffffff22';g.fillRect(i+4,0,2,n)}
  for(let i=0;i<220;i++){
   g.fillStyle=i%2?'#65462a20':'#fffde522';g.fillRect(rand()*n,rand()*n,rand()*8,rand()*4)
  }
  for(let i=0;i<45;i++){
   const x=rand()*n,y=rand()*n;
   g.strokeStyle='#fff7df37';g.beginPath();g.moveTo(x,y);g.lineTo(x+rand()*60,y+rand()*26);g.stroke()
  }
 });
 map.colorSpace=T.SRGBColorSpace;map.anisotropy=4;
 const m=new T.MeshPhongMaterial({map,shininess:gloss?42:12,specular:gloss?0x616866:0x192427});
 // Same moving light field as the gate tubing.
 m.onBeforeCompile=material(coupler).onBeforeCompile;
 return m
};
function printSurface(p,w,h,mat,y){
 const face=at(p,new T.Mesh(new T.PlaneGeometry(w,h),mat),0,y,0);
 face.rotation.x=-PI/2;return face
}
// An 8 m gently curved lay. The three rope strands share the same centreline.
const ropeX=z=>.032*sin(z*2.6)+.015*sin(3.8*z);
for(let strand=0;strand<3;strand++){
 const pts=[];
 for(let i=0;i<=2200;i++){
  const z=5-8*i/2200,a=2*PI*(z/.052+strand/3);
  pts.push(new V(ropeX(z)+.0035*cos(a),.009+.0035*sin(a),z))
 }
 habitat.add(new T.Mesh(new T.TubeGeometry(new T.CatmullRomCurve3(pts),1800,.0044,5,false),material(strand===0?0xbf9347:cord)))
}
for(const z of [5,-3]){
 rod(habitat,nylon,ropeX(z),.009,z,.009,.04,'z');
 box(habitat,0x485454,ropeX(z),.01,z,.12,.02,.055)
}
const cards=[],hinges=[],prints=[];
const fixedDigits=[3,7,1,6,0,8,4,9,2,5];

for(let i=0;i<10;i++){
 const z=4.8-i*7.6/9+(i===0?0:rand()*.084-.042),x=ropeX(z),side=i%3===1?-1:1;
 const tilt=[6,23,10,42,16,8,31,14,38,9][i]*PI/180;
 const hinge=group(habitat,x,.012,z);hinges.push([hinge,side,tilt]);
 hinge.rotation.order='YXZ';hinge.rotation.y=-Math.atan(.0832*cos(2.6*z)+.057*cos(3.8*z));hinge.rotation.z=side*tilt;
 const p=group(hinge,side*.063,0,0);cards.push(p);
 box(p,panelEdge,0,0,0,.112,.004,.095);
 const mat=paperMat((g,n)=>{
  g.fillStyle='#181b1c';g.textAlign='center';g.textBaseline='alphabetic';
  g.font='bold 500px Arial';let metric=g.measureText(String(i));
  const font=500*(n*.0508/.095)/(metric.actualBoundingBoxAscent+metric.actualBoundingBoxDescent);
  g.font='bold '+font+'px Arial';metric=g.measureText(String(i));
  g.fillText(String(i),n*.50,n/2+(metric.actualBoundingBoxAscent-metric.actualBoundingBoxDescent)/2);
  if(i===6||i===9)g.fillRect(n*.36,n*.82,n*.28,13);
  const stain=g.createLinearGradient(0,0,n,n);
  stain.addColorStop(0,'#85632c38');stain.addColorStop(.37,'#cbb58f00');stain.addColorStop(1,'#47351028');
  g.fillStyle=stain;g.fillRect(0,0,n,n)
 },false);
 prints.push(mat);printSurface(p,.112,.095,mat,.0021);
 for(let q of [-1,1]){
  const u=-side*.047;
  rod(p,nylon,u,.0023,q*.029,.0036,.0005);
  const tie=at(p,new T.Mesh(new T.TorusGeometry(.011,.00155,6,20),material(nylon)), -side*.056,0,q*.029);
  tie.scale.y=.76;box(p,nylon,u,.005,q*.029,.006,.004,.005)
 }
 shadow(habitat,x+side*.064,z+.005,.192,.165).material.opacity=.9-.38*tilt
}

function setDigits(order){
 cards.forEach((card,i)=>{
  card.children[1].material=prints[order[i]];
  const [mount,side,base]=hinges[i];mount.rotation.z=side*(order===fixedDigits?base:.08+Math.random()*.62)
 })
}
setDigits(fixedDigits);
// Rope contact, pooled grit and loose seagrass on the floor.
for(let j=0;j<42;j++){
 const z=4.96-j*.193;
 shadow(habitat,ropeX(z)+.003,z,.039,.4).material.opacity=.67;
}
const sediment=new T.InstancedMesh(ball,material(0x88764b),620),sample=new T.Object3D();
for(let i=0;i<620;i++){
 const size=.001+rand()**4*.006;
 sample.position.set((rand()-.5)*1.7,.001,5-rand()*8.4);
 sample.scale.set(size*1.65,.0015,size);sample.rotation.y=rand()*PI;
 sample.updateMatrix();sediment.setMatrixAt(i,sample.matrix)
}
habitat.add(sediment);
for(let j=0;j<26;j++){
 const x=(j%2?1:-1)*(.24+rand()*.55),z=5.1-rand()*8.5;
 const blade=group(habitat,x,.004,z);blade.rotation.y=rand()*PI;
 const path=new T.CatmullRomCurve3([new V(0,0,0),new V(.009,.004,.035),new V(-.009,.002,.08),new V(.01,.008,.13)]);
 const leaf=new T.Mesh(new T.TubeGeometry(path,14,.003,5),material(j%3?0x737236:0x33562a));blade.add(leaf)
}
