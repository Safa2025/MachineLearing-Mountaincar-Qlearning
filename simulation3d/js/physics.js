// État interne en double précision, observation float32 comme Gymnasium.
const Physics = (() => {
  const p = DATA.params;
  const clip = (x,l,h) => Math.max(l,Math.min(h,x));
  function step(x,v,a){
    v=clip(v+(a-1)*.001+Math.cos(3*x)*(-.0025),...p.velocity);
    x=clip(x+v,...p.position);
    if(x===p.position[0] && v<0) v=0;
    return [x,v];
  }
  function cell(state){
    return DATA.edges.map((edges,d)=>edges.reduce((i,t)=>i+(state[d]>=t),0));
  }
  function greedy(q,state){
    const [i,j]=cell(state), row=q[i][j];
    return row.indexOf(Math.max(...row));
  }
  function live(start=p.start[0]+Math.random()*(p.start[1]-p.start[0])){
    const q=DATA.snapshots.at(-1).q, path=[];
    let x=start,v=0;
    while(path.length<p.limit && x<p.goal){
      const obs=[Math.fround(x),Math.fround(v)], a=greedy(q,obs);
      path.push([...obs,a]);
      [x,v]=step(x,v,a);
    }
    const reward=-path.length;
    path.push([Math.fround(x),Math.fround(v),null]);
    return {path,reward,success:x>=p.goal,start};
  }
  return {step,cell,greedy,live,clip};
})();
