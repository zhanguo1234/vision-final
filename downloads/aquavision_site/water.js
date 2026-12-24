'use strict';
// Water parameters are visual presets, not measured optical properties.
const water=$('water');
const profiles={
 clear:['清水','清晰成像',.11,[.08,.51,.63],1.04,.25,1200],
 training:['青绿','参照训练快照',.198,[.055,.49,.47],1,.65,2600],
 overcast:['弱光','低照度、轻微颗粒',.32,[.045,.255,.29],.61,.83,3700],
 green:['浑浊','中距离轮廓减弱',.56,[.23,.41,.28],.88,1.15,7100],
};
for(let [k,p] of Object.entries(profiles))water.add(new Option(p[0],k));
water.value='training';
const buffer=new T.WebGLRenderTarget(1280,720,{depthTexture:new T.DepthTexture(1280,720),samples:0});
const uni={rgb:{value:buffer.texture},depthMap:{value:buffer.depthTexture},fogColor:{value:new V()},strength:{value:0},brightness:{value:1},spread:{value:0},t:time,planes:{value:new T.Vector2(eye.near,eye.far)}};
const quadScene=new T.Scene(),ortho=new T.OrthographicCamera(-1,1,1,-1,0,1);
quadScene.add(new T.Mesh(new T.PlaneGeometry(2,2),new T.ShaderMaterial({
 uniforms:uni,depthTest:false,depthWrite:false,
 vertexShader:`varying vec2 tex;void main(){tex=uv;gl_Position=vec4(position.xy,0.,1.);}`,
 fragmentShader:`
 varying vec2 tex;
 uniform float strength,brightness,spread,t;
 uniform vec3 fogColor;
 uniform vec2 planes;
 uniform sampler2D rgb,depthMap;
 float random(vec2 p){return fract(52.982*fract(dot(p,vec2(.06711056,.00583715))));}
 void main(){
  float z=texture2D(depthMap,tex).r;
  float d=planes.x*planes.y/(planes.y-z*(planes.y-planes.x));
  vec2 dir=(tex-.5)*vec2(1.6782,.944);
  d*=length(vec3(dir,1.));
  float tau=d*strength;
  tau*=1.+.07*sin(dir.x*8.+t*.4)*cos(dir.y*10.+t*.56);
  float light=exp(-tau*mix(.56+.20*tau,.21+.138*tau*tau,smoothstep(.32,.98,strength)));
  vec2 stepUV=vec2(1./1280.,1./720.)*min(3.,spread*(.4+tau*.65));
  vec3 c=texture2D(rgb,tex).rgb*4.;
  for(int i=0;i<8;i++){
   float a=float(i)*.785398;
   c+=texture2D(rgb,tex+stepUV*vec2(cos(a),sin(a))).rgb;
  }
  c=pow(c/12.,vec3(.454545))*brightness;
  c*=exp(-vec3(.39,.03,.06)*min(tau,2.));
  vec3 haze=fogColor*(.83+.29*tex.y+.018*sin(12.*tex.x+5.*tex.y+t*.3)+.018*cos(17.*tex.y+t*.23));
  vec3 outColor=mix(haze,c,light);
    float tick=mod(floor(t*17.),100.);
  float grain=fract(52.41*random(gl_FragCoord.xy+tick)+random(gl_FragCoord.yx*1.37+tick))-.5;
  outColor*=1.-.24*dot(dir,dir)+.017*sin(.8*t);
  outColor+=grain*(.019+.024*spread);
  gl_FragColor=vec4(outColor,1.);
 }`
})));
function renderWater(){
 renderer.setRenderTarget(buffer);renderer.render(sea,eye);
 renderer.setRenderTarget(null);renderer.render(quadScene,ortho)
}
function updateConditions(){
 const p=profiles[water.value];
 uni.strength.value=p[2];uni.fogColor.value.fromArray(p[3]);uni.brightness.value=p[4];uni.spread.value=p[5];
 dust.geometry.setDrawRange(0,p[6]);dust.material.size=.007+.006*p[5];
}
water.onchange=updateConditions;updateConditions();