// Décor procédural peint une fois par redimensionnement. Aucune texture distante.
function sky(canvas,w,h){
  canvas.width=w; canvas.height=h;
  const c=canvas.getContext('2d'), X=w*.565, Y=h*.473, r=Math.min(w*.125,h*.185);
  let seed=88;
  const random=()=> (seed=seed*16807%2147483647)/2147483647;
  let g=c.createLinearGradient(0,0,0,h);
  ['#06091d','#19164b','#542584','#df498e','#ff9768','#22133e'].forEach((v,i)=>g.addColorStop([0,.23,.37,.49,.59,1][i],v));
  c.fillStyle=g;c.fillRect(0,0,w,h);
  for(let i=0;i<900;i++){
    const x=random()*w,y=random()*h*.52,s=random()**5*1.7+.35;
    c.fillStyle='rgba(225,225,255,'+random()+')';c.fillRect(x,y,s,s);
    if(s>1.95){c.fillRect(x-3,y+.6,8,.7);c.fillRect(x+.6,y-3,.7,8)}
  }
  g=c.createRadialGradient(X,Y,r*.4,X,Y,r*2.9);
  g.addColorStop(0,'#ff8877');g.addColorStop(.36,'#ff586b66');g.addColorStop(1,'#fc307300');
  c.fillStyle=g;c.fillRect(0,0,w,h);
  c.save();c.beginPath();c.arc(X,Y,r,0,7);c.clip();
  g=c.createLinearGradient(0,Y-r,0,Y+r);
  ['#fff8b1','#ffad62','#ff5385','#f22496'].forEach((v,i)=>g.addColorStop(i/3,v));
  c.fillStyle=g;c.fillRect(X-r,Y-r,2*r,r*.73);
  for(let i=0;i<14;i++)c.fillRect(X-r,Y+r*(-.27+i*.096),2*r,r*(.093-i*.005));
  c.restore();
  // Crêtes fractales en plans successifs et facettes éclairées.
  ['#a04588','#75377e','#462569','#241953','#101337'].forEach((col,k)=>{
    let points=[];
    function ridge(a,b,n){
      if(!n){points.push(a);return}
      const mid=[(a[0]+b[0])/2,(a[1]+b[1])/2+(random()-.5)*(b[0]-a[0])*.6];
      ridge(a,mid,n-1);ridge(mid,b,n-1);
    }
    const y=x=>h*(.57+k*.055-.26*Math.abs(x/w-.56)*1.7);
    for(let x=0;x<w;x+=w/16)ridge([x,y(x)+h*(random()-.5)*.11],[x+w/16,y(x+w/16)],5);
    c.beginPath();c.moveTo(0,h);
    points.forEach(([x,v])=>c.lineTo(x,v));c.lineTo(w,h);c.fillStyle=col;c.fill();
    for(let i=0;i<points.length-9;i+=4){
      const [x,v]=points[i];
      c.beginPath();c.moveTo(x,v);
      points.slice(i,i+5).forEach(p=>c.lineTo(...p));c.lineTo(x+(x-X)*.12,v+h*.18);
      c.fillStyle=points[i+4][1]>v?'#ff95cd13':'#100d421f';c.fill();
    }
  });
}

function buildScene(host){
  const T=THREE, renderer=new T.WebGLRenderer({alpha:true,antialias:true,powerPreference:'high-performance'});
  host.append(renderer.domElement);
  const scene=new T.Scene(), camera=new T.PerspectiveCamera(36,1,.1,150);
  scene.fog=new T.FogExp2(0x402070,.013);
  const valley=new T.Group(), brain=new T.Group();
  scene.add(valley,brain,new T.HemisphereLight(0xfff2fa,0x856adf,1.95));
  const key=new T.DirectionalLight(0xffe1ba,2.4);key.position.set(4,8,3);scene.add(key);
  const X=x=>(x+.3)*12, Y=x=>Math.sin(3*x)*2.45;
  const vec=(x,z=0,dy=0)=>new T.Vector3(X(x),Y(x)+dy,z);
  const basic=(color,opacity=1)=>new T.MeshBasicMaterial({color,transparent:opacity<1,opacity,side:T.DoubleSide,depthWrite:opacity===1});
  function mesh(parent,geo,mat,x=0,y=0,z=0){
    const m=new T.Mesh(geo,mat);m.position.set(x,y,z);parent.add(m);return m;
  }
  const box=(p,w,h,d,col,...pos)=>mesh(p,new T.BoxGeometry(w,h,d),basic(col),...pos);
  function line(points,color,opacity=1,parent=valley){
    const l=new T.Line(new T.BufferGeometry().setFromPoints(points),new T.LineBasicMaterial({color,opacity,transparent:true}));
    parent.add(l);return l;
  }
  // Rubans paramétriques : la chaussée reste exactement sur sin(3x).
  function band(z1,z2,dy,col,opacity=1,terrain=false){
    const geo=new T.PlaneGeometry(1,1,240,1), pos=geo.attributes.position;
    for(let i=0;i<pos.count;i++){
      const x=(i%241)/240*2.4-1.5,z=i>=241?z2:z1;
      pos.setXYZ(i,X(x),Y(x)+dy-(terrain?Math.abs(z)*.22:0),z);
    }
    mesh(valley,geo,basic(col,opacity));
  }
  band(-1,1,0,0x32245b);
  for(let side of [-1,1]){
    band(side,side*15,0,0x100e30,1,true);
    for(let i=1;i<23;i++){
      const z=side*(1+i*.6);
      line(Array.from({length:161},(_,k)=>vec(k*.015-1.5,z,-Math.abs(z)*.22+.015)),0x9660ff,.51);
    }
    for(let i=0;i<=64;i++){
      const x=i*.0375-1.5;
      line([vec(x,side,-.21),vec(x,side*15,-3.29)],0x8851f7,.52);
    }
    for(let d of [.17,.09,.037])band(side-d,side+d,d===.037?.042:.02,side>0?0x43ffff:0xfd4cc9,d===.037?1:.18);
    band(side*.85,side*.87,.03,0xf4faff);
  }
  for(let x=-1.3;x<.7;x+=.055)line([vec(x,0,.024),vec(x+.027,0,.024)],0xffc9ff,.94);
  // Portique et fanion damier.
  const pole=new T.Group();valley.add(pole);pole.position.copy(vec(DATA.params.goal,-.65));
  box(pole,.055,1.62,.055,0xf6fcff,0,.81,0);
  for(let i=0;i<6;i++)for(let j=0;j<4;j++)
    box(pole,.115,.115,.025,(i+j)%2?0xffffff:0x15112e,.08+i*.115,1.57-j*.115+.05*Math.sin(i),0);
  for(let i=0;i<3;i++)box(pole,.28,.08,1.9,0xffdb66,-i*.34,.04,.65);
  const colors=['#ffcd48','#fa60bd','#9083ff','#46f6ff'];
  function car(color,n){
    const p=new T.Group();valley.add(p);
    const body=new T.MeshStandardMaterial({color,roughness:.3,metalness:.12,flatShading:true});
    const shadow=mesh(p,new T.CircleGeometry(.68,32),basic(0x070317,.85),0,.05);
    shadow.rotation.x=-Math.PI/2;shadow.scale.y=.58;
    // Silhouette de coupé, habitacle vitré, pneus, jantes, feux et aileron.
    function shell(points,depth,mat){
      const shape=new T.Shape(points.map(([x,y])=>new T.Vector2(x,y)));
      mesh(p,new T.ExtrudeGeometry(shape,{depth,bevelSize:.018,bevelThickness:.02,bevelSegments:1}),mat,0,0,-depth/2);
    }
    shell([[-.62,.16],[-.61,.36],[-.28,.41],[-.16,.56],[.14,.55],[.36,.39],[.58,.32],[.63,.18]],.53,body);
    shell([[-.31,.4],[-.16,.55],[.12,.54],[.31,.39]],.56,basic(0x171839));
    box(p,.04,.17,.59,color,-.075,.47,0);
    box(p,1.21,.062,.58,0x201631,0,.17,0);
    box(p,.21,.04,.67,color,-.55,.46,0);
    box(p,.05,.11,.5,0x201631,-.55,.41,0);
    for(let s of [-1,1]){
      box(p,.1,.065,.18,0xfffcda,.58,.28,s*.21);
      box(p,.06,.085,.18,0xff2651,-.62,.275,s*.21);
      for(let u of [-1,1])for(let [r,d,col] of [[.156,.12,0x090923],[.093,.13,0xe3e6fa],[.055,.14,0x372d58]]){
        const wheel=mesh(p,new T.CylinderGeometry(r,r,d,16),basic(col),u*.39,.18,s*.286);
        wheel.rotation.x=Math.PI/2;
      }
    }
    p.userData.spokes=[];
    for(const u of [-1,1]){
      const hub=new T.Group();hub.position.set(u*.39,.18,.36);p.add(hub);
      for(let i=0;i<3;i++)box(hub,.18,.015,.01,0xa4aac8).rotation.z=i*Math.PI/3;
      p.userData.spokes.push(hub);
    }
    if(n) p.traverse(m=>{if(m.material){m.material.transparent=true;m.material.opacity=.68}});
    return p;
  }
  const cars=colors.map(car), light=new T.PointLight(0x37eaff,4,3);
  valley.add(light);
  const thrust=new T.ArrowHelper(new T.Vector3(1,0,0),new T.Vector3(),1.25,0xffec67,.35,.24);
  valley.add(thrust);
  const trail=Array.from({length:5},(_,i)=>line(Array.from({length:14},()=>vec(0)),0x65ffff,1-i*.18));
  const dust=new T.BufferGeometry().setFromPoints(Array.from({length:370},()=>new T.Vector3(Math.random()*30-15,Math.random()*13-5,-Math.random()*7)));
  const stars=new T.Points(dust,new T.PointsMaterial({size:.035,color:0xffdbdd,transparent:true,opacity:.82}));valley.add(stars);
  const sparks=new T.Points(new T.BufferGeometry().setFromPoints(Array.from({length:90},()=>new T.Vector3())),new T.PointsMaterial({size:.085,color:0xffe052}));
  sparks.frustumCulled=false;valley.add(sparks);
  const N=DATA.params.N, gap=10/N;
  const columns=new T.InstancedMesh(new T.BoxGeometry(gap*.93,1,gap*.93),new T.MeshStandardMaterial(),N*N);
  brain.add(columns);brain.add(new T.GridHelper(10,N,0x54ffff,0x714fbc));
  const dummy=new T.Object3D(), tint=new T.Color();
  let previous=null,ratio,zoom=1.14,pan=0,angle=0;
  function resize(){
    const w=host.clientWidth,h=host.clientHeight;
    ratio=w/h;camera.aspect=ratio;camera.updateProjectionMatrix();
    renderer.setPixelRatio(Math.min(devicePixelRatio,1.6));renderer.setSize(w,h);
    sky(document.querySelector('#sky'),w,h);
  }
  new ResizeObserver(resize).observe(host);resize();
  function render({tracks,t,step,mode,snap,reduced,time,split,demo}){
    const isBrain=mode===2;
    valley.visible=!isBrain;brain.visible=isBrain;
    if(isBrain){
      if(previous!==snap){
        previous=snap;
        const values=snap.q.flat().map(row=>Math.max(...row));
        const lo=Math.min(-1,...DATA.snapshots.flatMap(s=>s.q.flat().map(row=>Math.max(...row))));
        values.forEach((v,k)=>{
          const u=1-v/lo, height=.12+u*4;
          dummy.scale.y=height;dummy.position.set((Math.floor(k/N)-(N-1)/2)*gap,height/2,((N-1)/2-k%N)*gap);
          dummy.updateMatrix();columns.setMatrixAt(k,dummy.matrix);
          columns.setColorAt(k,tint.setHSL(.87-.39*u,.85,.5));
        });
        columns.instanceMatrix.needsUpdate=columns.instanceColor.needsUpdate=true;
        columns.computeBoundingSphere();
      }
      brain.rotation.y=.55+(reduced?0:time*.07);
      camera.position.set(0,14,Math.max(20,24/ratio));camera.lookAt(0,3,0);
    }else{
      cars.forEach((car,i)=>{
        car.visible=!!tracks[i];if(!car.visible)return;
        car.scale.setScalar(demo?1.95:tracks.length>1?1.04:split?1.65:1.38);
        const path=tracks[i].path, k=Math.min(path.length-1,Math.floor(t));
        const x=path[k][0]+((path[k+1]||path[k])[0]-path[k][0])*(t%1);
        car.position.copy(vec(x,tracks.length>1?.78-i*.51:0,.025));
        car.rotation.z=Math.atan(2.45/4*Math.cos(3*x));
        for(const hub of car.userData.spokes)hub.rotation.z=-X(x)/(.156*car.scale.x);
      });
      const path=tracks[0].path,k=Math.min(path.length-1,Math.floor(t)),[,v,a]=path[k];
      const car=cars[0];light.position.copy(car.position);light.position.y+=.48;
      light.intensity=3+Math.abs(v)*60;
      thrust.visible=step===1&&mode===0&&a!==1&&a!==null;
      thrust.position.copy(car.position);thrust.position.y+=.85;
      thrust.setDirection(new T.Vector3(a===0?-1:1,0,0));
      trail.forEach((l,i)=>{
        const pos=l.geometry.attributes.position;
        for(let j=0;j<14;j++){
          const x=path[Math.max(0,k-j)][0];
          pos.setXYZ(j,X(x),Y(x)+.22+i*.028,car.position.z);
        }
        pos.needsUpdate=true;l.frustumCulled=false;l.material.color.setHSL(.52-Math.abs(v)*6,1,.63);
      });
      const win=tracks.find(r=>r.success&&t>=r.path.length-1);
      sparks.visible=!!win&&!reduced;
      if(sparks.visible){
        const pos=sparks.geometry.attributes.position;
        for(let i=0;i<pos.count;i++){
          const u=Math.min(1,(t+1-win.path.length)/28);
          pos.setXYZ(i,X(.5)+Math.sin(i*13)*u*2,Y(.5)+u*(3+i%7*.65)-4*u*u,Math.cos(i)*u*2);
        }
        pos.needsUpdate=true;
      }
      stars.position.y=reduced?0:Math.sin(time*.3)*.48;
      const ease=reduced?1:.055;
      zoom+=((1+.028*Math.sin(step*2)+(split?.02:0))-zoom)*ease;
      pan+=((reduced?0:car.position.x*.075)-pan)*ease;
      angle+=((reduced?0:Math.sin(step*1.6+.4)*1.6)-angle)*ease;
      const d=Math.max(15.2,38/ratio)*zoom;
      camera.position.set(pan+angle,1.1+d*(.155+.035*Math.cos(step)),d);
      camera.lookAt(pan,1.1,0);
      if(demo){
        // Suivi partiel : la voiture traverse l'écran et gagne visiblement en hauteur.
        const distance=Math.max(15.4,30/ratio);
        const follow=reduced?0:Math.max(.39,1-ratio*.3);
        const cx=car.position.x*follow;
        const cy=.92+car.position.y*(reduced?0:.12);
        const z=reduced?Math.max(17,40/ratio):distance;
        camera.position.set(cx+.45,cy+z*.13,z);
        camera.lookAt(cx,cy,0);
      }
    }
    renderer.render(scene,camera);
  }
  return {render,colors};
}
