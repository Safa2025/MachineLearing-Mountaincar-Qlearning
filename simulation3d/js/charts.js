// Dessin haute résolution. Le fond des séries longues est mis en cache.
function chart(canvas){
  let base,signature='';
  return function draw(step,snap,path,k,episode,layer){
    const w=canvas.clientWidth,h=canvas.clientHeight,key=[w,h,step,snap.episode,layer].join('/');
    if(!w||!h)return;
    const ctx=canvas.getContext('2d'), left=45,right=w-12,bottom=h-28;
    const grid=[3,4,8].includes(step), size=Math.min(w-64,h-48), N=DATA.params.N, unit=size/N;
    const ox=(w-size)/2, oy=(h-size)/2-2;
    const eps=step===6, ymax=eps?1:Math.max(-100,...DATA.rewards)+5,ymin=eps?0:-200;
    const x=i=>left+i/10000*(right-left),y=v=>bottom-(v-ymin)/(ymax-ymin)*(bottom-15);
    const point=(i,j)=>[ox+i*unit,oy+(N-1-j)*unit];
    const text=(s,a,b,align='left',color='#c6cbe4')=>{
      ctx.fillStyle=color;ctx.textAlign=align;ctx.font='11px Plex,monospace';ctx.fillText(s,a,b);
    };
    function stroke(points,c,width=1){
      ctx.beginPath();points.forEach(([a,b],i)=>i?ctx.lineTo(a,b):ctx.moveTo(a,b));
      ctx.strokeStyle=c;ctx.lineWidth=width;ctx.stroke();
    }
    if(key!==signature){
      signature=key;canvas.width=w*2;canvas.height=h*2;ctx.scale(2,2);
      if(grid){
        for(let i=0;i<N;i++)for(let j=0;j<N;j++){
          const q=snap.q[i][j],val=q[layer];
          ctx.fillStyle=step===3?'#283054':step===8?(q.every(v=>v===0)?'#313857':palette[q.indexOf(Math.max(...q))]):
            'hsl('+(186+130*Math.min(1,-val/100))+' 81% '+(val===0?16:58)+'%)';
          ctx.fillRect(...point(i,j),unit-.8,unit-.8);
        }
        text('v  +0,07',ox-6,oy+8,'right');text('−0,07',ox-6,oy+size,'right');
        text('−1,2',ox,oy+size+17);text('position →',w/2,oy+size+17,'center');text('0,6',ox+size,oy+size+17,'right');
      }else{
        for(const v of eps?[0,.25,.5,.75,1]:[-200,-170,-140,-110,ymax]){
          stroke([[left,y(v)],[right,y(v)]],v===DATA.threshold?'#ffcd65':'#303752');
          text(fmt(v),left-6,y(v)+4,'right',v===DATA.threshold?'#ffcd65':'#b9c6e9');
        }
        for(let i=0;i<=10000;i+=2500)text(fmt(i),x(i),h-6,i===10000?'right':'center');
        const curve=(values,color,lw)=>stroke(values.flatMap((v,i)=>v==null?[]:[[x(i+1),y(v)]]),color,lw);
        if(eps)curve(DATA.epsilon,'#5ef5ff',2);
        else{curve(DATA.rewards,'#855aed88',.65);curve(DATA.rolling,'#62efff',2)}
      }
      base=document.createElement('canvas');base.width=canvas.width;base.height=canvas.height;
      base.getContext('2d').drawImage(canvas,0,0);
    }
    ctx.clearRect(0,0,w,h);ctx.drawImage(base,0,0,w,h);
    if(grid){
      if(step===3){
        ctx.fillStyle='#337f9e';
        for(let i=0;i<=k;i++)ctx.fillRect(...point(...Physics.cell(path[i])),unit-1,unit-1);
      }
      if(step!==4){
        stroke(path.slice(0,k+1).map(([a,b])=>[ox+(a+1.2)/1.8*size,oy+(.07-b)/.14*size]),'#fff',1.6);
      }
      const [a,b]=point(...Physics.cell(path[k]));
      ctx.strokeStyle='#ffdf55';ctx.lineWidth=2.5;ctx.strokeRect(a,b,unit,unit);
    }else{
      ctx.fillStyle=eps?'#0e112985':'#0e1129f9';ctx.fillRect(x(episode),0,right-x(episode),bottom+1);
      if(!eps)stroke([[left,y(DATA.threshold)],[right,y(DATA.threshold)]],'#ffcd65');
      stroke([[x(episode),12],[x(episode),bottom]],'#ff81bf',1.5);
      if(eps){
        const floor=DATA.epsilon.indexOf(DATA.params.minimum)+1;
        ctx.fillStyle='#ffdc6e';ctx.beginPath();ctx.arc(x(floor),y(DATA.params.minimum),4,0,7);ctx.fill();
      }
    }
  };
}
