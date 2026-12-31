// Affichage vectoriel indépendant du GPU : une seule horloge pour les deux vues.
function roadView(host){
  const colors=['#ffce35','#ff66ba','#a292ff','#4af5ff'];
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
  svg.id='road';svg.setAttribute('role','img');
  svg.setAttribute('aria-label','Voiture jaune sur le profil sinusoïdal de MountainCar');
  host.appendChild(svg);
  const X=x=>100+(x+1.2)*1000/1.8;
  const Y=x=>340-116*Math.sin(3*x);
  const path=Array.from({length:241},(_,i)=>{
    const x=-1.38+i*.009;
    return (i?'L':'M')+X(x).toFixed(2)+' '+Y(x).toFixed(2);
  }).join(' ');
  const wheel=x=>'<g transform="translate('+x+' -14)"><circle r="15" fill="#111328" stroke="#090817" stroke-width="3"/><circle r="10" fill="#9eabc9"/><path class="rim" d="M-8 0H8 M0 -8V8 M-6 -6L6 6 M-6 6L6 -6" stroke="#25324c" stroke-width="3"/><circle r="3" fill="white"/></g>';
  svg.innerHTML=`<defs>
    <linearGradient id="slope" x2="0" y2="1"><stop stop-color="#3e2275"/><stop offset="1" stop-color="#090b22"/></linearGradient>
    <linearGradient id="glass" x2="0" y2="1"><stop stop-color="#8bcffb"/><stop offset=".8" stop-color="#22284c"/></linearGradient>
    <clipPath id="ground"><path d="${path}V650H0Z"/></clipPath>
    <path id="profile" d="${path}"/>
  </defs>
  <g id="drive">
    <g clip-path="url(#ground)">
      <rect width="1200" height="650" fill="url(#slope)"/>
      <g stroke="#9061f6" stroke-opacity=".48" fill="none">
        ${Array.from({length:15},(_,i)=>'<use href="#profile" y="'+(i*26+26)+'"/>').join('')}
        ${Array.from({length:41},(_,i)=>'<path d="M'+i*30+' 190l'+(i-20)*14+' 460"/>').join('')}
      </g>
    </g>
    <use href="#profile" stroke="#ff6eb8" fill="none" stroke-width="32"/>
    <use href="#profile" stroke="#42faff" fill="none" stroke-width="29" y="3"/>
    <use href="#profile" stroke="#272744" fill="none" stroke-width="25"/>
    <use href="#profile" stroke="#fff" stroke-width="2" stroke-dasharray="17 16" fill="none"/>
    <g transform="translate(${X(.5)} ${Y(.5)})">
      <path d="M0 0V-109" stroke="white" stroke-width="4"/>
      ${Array.from({length:24},(_,i)=>'<rect x="'+i%6*9+'" y="'+(-109+Math.floor(i/6)*9)+'" width="9.1" height="9.1" fill="'+((i+Math.floor(i/6))%2?'#161530':'#fff')+'"/>').join('')}
    </g>
    <polyline id="trace" fill="none" stroke-width="5" stroke-linecap="round"/>
    ${colors.map((c,i)=>`<g class="vehicle" opacity="${i?.83:1}">
      <ellipse cy="1" rx="65" ry="6" fill="#08081d" opacity=".8"/>
      <path d="M-67 -16L-67 -36L-43 -40L-25 -58L9 -58L35 -40L60 -34L68 -24L66 -12H-61Z" fill="${c}" stroke="#15122e" stroke-width="3"/>
      <path d="M-35 -40L-22 -54H7L28 -40Z" fill="url(#glass)" stroke="#15152d" stroke-width="2"/>
      <path d="M-10 -54V-40" stroke="${c}" stroke-width="4"/>
      <path d="M-64 -36V-45H-71H-49" stroke="${c}" stroke-width="5" stroke-linejoin="round"/>
      <path d="M-66 -16H66" stroke="#222139" stroke-width="5"/>
      <path d="M-63 -31H-52" stroke="#fe2456" stroke-width="7"/>
      <path d="M51 -29H63" stroke="#fffdd7" stroke-width="6"/>
      <path d="M-25 -32H32" stroke="#fff8b9" stroke-width="3"/>
      ${wheel(-40)}${wheel(41)}
      <path class="push" d="M-27 -77H27L17 -86M27 -77L17 -68" stroke="#fff36e" fill="none" stroke-width="5"/>
    </g>`).join('')}
  </g><g id="iso"/></svg>`;
  const cars=[...svg.querySelectorAll('.vehicle')],trace=svg.querySelector('#trace');
  const drive=svg.querySelector('#drive'),iso=svg.querySelector('#iso');
  let old=null,w,h;
  function resize(){
    w=host.clientWidth;h=host.clientHeight;
    if(w&&h)sky(document.getElementById('sky'),w,h);
    svg.setAttribute('viewBox','0 0 1200 620');
    svg.setAttribute('preserveAspectRatio','none');
  }
  new ResizeObserver(resize).observe(host);resize();
  function render({tracks,t,mode,step,snap,demo}){
    drive.style.display=mode===2?'none':'';
    iso.style.display=mode===2?'':'none';
    if(mode===2){
      if(old===snap)return;
      old=snap;
      const n=snap.q.length;
      iso.innerHTML=snap.q.flatMap((cells,i)=>cells.map((row,j)=>{
        const z=1+Math.max(...row)/100, x=645+(i-j)*24,y=310+(i+j)*11;
        const height=12+z*155;
        return '<g transform="translate('+x+' '+(y-height)+')" fill="hsl('+(308-z*122)+' 80% 60%)" stroke="#181933" stroke-width=".9"><path d="M-24 0l24 11 24-11v'+height+'l-24 11-24-11Z"/><path fill="#151233" opacity=".38" d="M0 11l24-11v'+height+'l-24 11Z"/><path d="M-24 0L0-11L24 0L0 11Z"/></g>';
      })).join('');return;
    }
    cars.forEach((car,i)=>{
      const run=tracks[i];car.style.display=run?'':'none';if(!run)return;
      const k=Math.min(Math.floor(t),run.path.length-1),[a,v,action]=run.path[k];
      const x=a+((run.path[k+1]?.[0]??a)-a)*(t%1);
      const angle=Math.atan(-348*Math.cos(3*x)*1.8/1000)*180/Math.PI;
      const size=tracks.length>1?.67:demo?1.16:1;
      const sx=Math.min(1,1200*h/(620*w)),sy=Math.min(1,620*w/(1200*h));
      const degrees=Math.atan(Math.tan(angle*Math.PI/180)*sx/sy)*180/Math.PI;
      car.setAttribute('transform','translate('+X(x)+' '+(Y(x)-i*25)+') scale('+sx+' '+sy+') rotate('+degrees+') scale('+size+')');
      car.querySelectorAll('.rim').forEach(el=>el.setAttribute('transform','rotate('+X(x)*4+')'));
      const arrow=car.querySelector('.push');
      arrow.style.display=step===1&&mode===0&&(action===0||action===2)?'':'none';
      arrow.setAttribute('transform','scale('+(action===0?-1:1)+' 1)');
      if(i===0){
        trace.setAttribute('points',run.path.slice(Math.max(0,k-15),k+1).map(([s])=>X(s)+','+(Y(s)-5)).join(' '));
        trace.setAttribute('stroke','hsl('+(188-2000*Math.abs(v))+' 96% 68%)');
      }
    });
  }
  return {render,colors,svg};
}
