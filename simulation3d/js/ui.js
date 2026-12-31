const $=id=>document.getElementById(id);
const icons={
  route:'M6 18h11a4 4 0 0 0 0-8H8a3 3 0 0 1 0-6h7 M4 16a2 2 0 1 0 .01 0 M16 2l3 2-3 2',
  flag:'M5 21V4c5-5 9 4 15-1v11c-6 5-10-4-15 1',
  cube:'M12 2 3 7v10l9 5 9-5V7L12 2 M3 7l9 5 9-5 M12 12v10',
  full:'M3 9V3h6M15 3h6v6M21 15v6h-6M9 21H3v-6',
  motion:'M2 12h4l3-8 5 16 3-8h5',reset:'M3 10a9 9 0 1 1 1 7M3 4v6h6',
  left:'M20 12H4m7-7-7 7 7 7',right:'M4 12h16m-7-7 7 7-7 7',pause:'M8 5v14M16 5v14',play:'M6 3l14 9-14 9Z'
};
const icon=k=>'<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="'+(k==='pause'?4:1.9)+'" stroke-linejoin="round" stroke-linecap="round"><path d="'+icons[k]+'"/></svg>';
document.querySelectorAll('[data-icon]').forEach(el=>el.innerHTML=icon(el.dataset.icon));
const missing=()=>{$('panel').textContent=NA;$('title').textContent='MountainCar';$('caption').textContent='Vérifiez les fichiers locaux et relancez export_data.py.'};
if(!window.DATA?.snapshots?.length)missing();
else start();

function start(){
  const D=DATA, S=D.snapshots, last=S.length-1, p=D.params;
  const vector=roadView($('world'));
  let scene=vector,gl=null;
  function setView(want3D){
    if(want3D&&!gl){
      try{
        if(!window.THREE||!document.createElement('canvas').getContext('webgl2'))throw Error();
        gl=buildScene($('world'));
        $('world').querySelector('canvas:last-of-type').addEventListener('webglcontextlost',()=>setView(false));
      }catch{
        $('renderer').textContent='Vue 2D';
        $('renderer').title='WebGL indisponible : vue vectorielle active';
        $('renderer').disabled=true;
        want3D=false;
      }
    }
    scene=want3D?gl:vector;
    vector.svg.hidden=want3D;
    vector.svg.style.display=want3D?'none':'block';
    $('world').querySelectorAll('canvas:not(#sky)').forEach(c=>c.hidden=!want3D);
    if(!$('renderer').disabled)$('renderer').textContent=want3D?'Vue 2D':'Vue 3D';
    dirty=true;
  }
  let step=0,mode=0,idx=last,t=0,time=0,playing=true,rate=1,layer=2,lab=0,note=3,live=null,demo=false;
  let reduced=matchMedia('(prefers-reduced-motion: reduce)').matches,draw=null,dirty=true;
  let prev=null,previousKey='';
  const pad=i=>('0'+i).slice(-2);
  const tag=(name,v)=>'<span class="tag">'+name+' <b>'+v+'</b></span>';
  const dynamic=()=>'<div id="dynamic"></div>';
  const plot='<canvas class="chart" id="plot" role="img"></canvas>';
  const legend=items=>'<div class="legend">'+items.join('')+'</div>';
  const atEpisode=()=>mode===2||(!mode&&[4,6,7].includes(step));
  const paths=()=>mode===1?[S[0],S[2],S[4],S[last]]:mode===2?[S[idx]]:
    live?[live]:step===0&&!demo?[D.right]:step===2?D.ghosts:[S[idx]];
  const end=()=>Math.max(...paths().map(r=>r.path.length-1));
  $('speed').innerHTML=[.25,.5,1,2,4,8,16].map(v=>'<option value="'+v+'" '+(v===1?'selected':'')+'>× '+fmt(v)+'</option>').join('');
  $('chapters').innerHTML=steps.map(([s],i)=>'<button data-step="'+i+'" title="'+s+'"><span>'+pad(i+1)+'</span>'+s+'</button>').join('');
  function play(b){
    playing=b;dirty=true;$('play').innerHTML=icon(b?'pause':'play');
    $('play').setAttribute('aria-label',b?'Pause':'Lecture');
  }
  function motion(){
    document.body.classList.toggle('reduce',reduced);
    $('motion').setAttribute('aria-pressed',reduced);dirty=true;
  }
  function navigate(n,m=0){
    step=Physics.clip(n,0,9);mode=m;live=null;t=0;demo=false;
    idx=m===2?last:[4,6,7].includes(step)?0:step===5?note+1:last;
    play(!reduced);layout();
  }
  function layout(){
    dirty=true;previousKey='';draw=null;
    const split=!mode&&step>=3;
    document.querySelector('main').classList.toggle('split',split);
    document.querySelector('main').classList.toggle('brain',mode===2);
    document.body.classList.toggle('ascent',demo);
    $('ascent').setAttribute('aria-pressed',demo);
    document.querySelectorAll('[data-mode]').forEach(el=>el.setAttribute('aria-pressed',!demo&&+el.dataset.mode===mode));
    document.querySelectorAll('[data-step]').forEach((el,i)=>{
      el.className=mode||demo?'':step===i?'active':step>i?'done':'';
      el.setAttribute('aria-current',!demo&&!mode&&step===i?'step':'false');
    });
    const [,title,caption]=modes[mode]||steps[step];
    $('title').textContent=title;
    $('caption').textContent=caption;
    $('kicker').textContent=mode?'Q-Learning  /  '+modes[mode][0]:'Étape '+pad(step+1)+' / 10   ·   Q-Learning tabulaire';
    $('source').textContent='Gymnasium '+D.gym+'  /  MountainCar-v0'+(live?'  ·  Calcul JS en direct':'  ·  REF article · graine 0');
    $('info').innerHTML=mode?'':[
      '<button id="summit">'+icon('play')+' Voir la montée</button>'+tag('Objectif','x ≥ '+fmt(p.goal))+tag('Limite',p.limit+' pas'),
      tag('État','(x, v)')+tag('Récompense','−1 / pas'),
      tag('Moyenne',fmt(D.random?.mean))+tag('Réussite',pct(D.random?.success_rate)),
      tag('Position','[−1,2 ; 0,6]')+tag('Vitesse','[−0,07 ; 0,07]'),
      '<button data-mode="2">'+icon('cube')+' Voir en 3D</button>',
      tag('α',fmt(D.transitions[note].alpha,6))+tag('γ',fmt(p.gamma)),
      tag('ε initial',fmt(p.initial))+tag('Décroissance logarithmique',fmt(p.decay)),
      tag('N',p.N)+tag('α min',fmt(p.alpha_min))+tag('γ',fmt(p.gamma))+tag('Decay',fmt(p.decay)),
      '<button id="live">Lancer un épisode en direct '+icon('right')+'</button>',
      tag('Seuil moyen',fmt(D.threshold))
    ][step];
    if(demo){
      $('kicker').textContent='MountainCar-v0  /  Politique finale';
      $('title').textContent='La montée';
      $('caption').textContent='Premier départ réussi du lot · graine '+fmt(S[last].seed);
      $('info').innerHTML='';
    }
    let html='';
    if(mode===1)html='<div class="micro">Course · pas commun</div>'+dynamic();
    else if(mode===2)html='<div class="micro">Hauteur · max Q(s, a)</div>'+dynamic()+'<div class="note">Position × vitesse<br>Violet : valeurs faibles<br>Turquoise : valeurs élevées</div>';
    else if(step<3)html='<div class="micro"><span class="dot"></span>Télémétrie</div>'+dynamic();
    else if(step===3)html='<h2>Grille position-vitesse</h2>'+plot+legend([dot('#fff','Trajectoire'),dot('#5bb2cf','Cases visitées'),dot('#ffdf55','État')])+dynamic();
    else if(step===4)html='<h2>Table Q · 12 × 12 × 3</h2>'+tabs(actions,layer,'layer')+plot+legend([dot('#303354','Zéro'),dot('#58efff','Proche de zéro'),dot('#f677d9','Vers −100')])+dynamic();
    else if(step===5){
      const r=D.transitions[note];
      html='<div class="micro">Transition d’entraînement · pas '+r.step+'</div><h2>Épisode '+fmt(r.episode)+'</h2>'+
        tabs(D.transitions.map((r,i)=>fmt(r.episode)),note,'note')+
        '<div>'+row('S → S′','('+r.s.join(', ')+') → ('+r.s2.join(', ')+')')+row('Action · récompense',actions[r.a]+' · '+r.r)+'</div>'+
        '<div class="formula">Q(S,A) ← Q(S,A) + α [R + γ max Q(S′,a′) − Q(S,A)]<br><b>Cible</b> = '+r.r+' + '+fmt(p.gamma)+' × ('+fmt(r.best,5)+') = '+fmt(r.target,5)+'<br><b>δ</b> = '+fmt(r.target,5)+' − ('+fmt(r.before,5)+') = '+fmt(r.delta,5)+'<br>Q ← '+fmt(r.before,5)+' + '+fmt(D.transitions[note].alpha,6)+' × ('+fmt(r.delta,5)+')</div>'+
        dynamic()+'<div class="note">Valeurs arrondies. À gauche : relecture gloutonne après cet épisode, distincte du pas d’entraînement.</div>';
    }else if(step===6)html='<h2>Probabilité d’explorer</h2>'+plot+
      '<div class="note warning">Plancher de '+fmt(p.minimum)+' dès l’épisode '+fmt(D.epsilon.indexOf(p.minimum)+1)+'.</div>'+dynamic();
    else if(step===7)html='<h2>Récompense par épisode</h2>'+plot+
      legend([dot('#a58afa','Score'),dot('#62efff','Moyenne sur 100'),dot('#ffcd65','Seuil −110')])+dynamic();
    else if(step===8)html='<h2>Politique gloutonne</h2>'+plot+
      legend(actions.map((a,i)=>dot(palette[i],a)).concat(dot('#535b7c','Toutes Q nulles : gauche par défaut')))+dynamic()+
      '<button class="primary" data-mode="1">Comparer en course '+icon('flag')+'</button>';
    else html=laboratory(lab);
    $('panel').innerHTML=html;
    if($('plot')){$('plot').setAttribute('aria-label',title+' : '+caption);draw=chart($('plot'))}
    $('back').disabled=!mode&&!step;
    $('next').innerHTML=(demo?'Le défi':mode?'Voyage':step===9?'Recommencer':'Suivant')+icon('right');
    $('slider').max=atEpisode()?last:end();
    $('label').textContent=atEpisode()?'Épisode':'Pas';
    if(!reduced)$('intro').animate([{opacity:0,transform:'translateY(12px)'},{opacity:1,transform:'none'}],{duration:360});
    refresh();
  }
  function refresh(){
    const tracks=paths(),run=tracks[0],k=Math.min(Math.floor(t),run.path.length-1),snap=S[idx];
    const [x,v,a]=run.path[k],s=Physics.cell(run.path[k]),ep=snap.episode;
    const limit=end(),frame=Math.min(limit,Math.floor(t)),episode=atEpisode()?ep:frame;
    $('slider').value=atEpisode()?idx:frame;
    $('slider').setAttribute('aria-valuetext',fmt(episode));
    $('value').textContent=fmt(episode)+' / '+fmt(atEpisode()?p.episodes:limit);
    const key=[mode,step,idx,frame,Math.floor(t*3),live?.start].join(':');
    if(previousKey===key&&!dirty)return;
    previousKey=key;
    const hud=mode===2?'Table Q · 12 × 12 × 3':mode===1?'Départ commun · graine '+run.seed:
      step===0&&!demo?'Poussée constante à droite':step===2?'Politique aléatoire · 4 trajectoires':
      live?'Politique finale · direct JS':'Ép. '+fmt(ep)+' · départ '+fmt(run.seed);
    $('hud').innerHTML=dot(scene.colors[0],hud)+(mode===2?'':'<span>Pas '+frame+'</span>');
    $('status').textContent=mode===2?'':tracks.some(r=>r.success&&t>=r.path.length-1)?'Drapeau atteint !':t>=limit?'Limite atteinte · '+fmt(run.reward):'';
    let html='';
    if(demo){
      const slope=v*Math.cos(3*x);
      const phase=k===limit?'Drapeau atteint':k===0?'Départ':slope<0?'Prise d’élan':v<0?'Montée à gauche':'Montée à droite';
      html='<b>'+phase+'</b>'+row('Position',fmt(x,3))+row('Vitesse',fmt(v,4));
    }
    else if(mode===1)html=tracks.map((r,i)=>row(dot(scene.colors[i],'Ép. '+fmt(r.episode)),fmt(-Math.min(frame,-r.reward))+(frame>=-r.reward?(r.success?' ✓':' · fin'):''))).join('');
    else if(mode===2){
      const vals=snap.q.flat().map(r=>Math.max(...r));
      html=row('Épisode',fmt(ep))+row('Minimum',fmt(Math.min(...vals)))+row('Maximum',fmt(Math.max(...vals)));
    }else if(step<3){
      html='<div class="number">'+k+' <small>/ '+p.limit+' pas</small></div><div class="meter"><div style="width:'+100*k/p.limit+'%"></div></div>'+
        row('Position',fmt(x,4))+row('Vitesse',fmt(v,5))+row('Récompense',fmt(-k||0))+
        (step===1?row('Poussée',actions[a]||'Fin')+'<div class="note">← Gauche · ○ Neutre · Droite →</div>':'');
    }else if(step===3)html=row('Case (i, j)','('+s.join(', ')+')')+row('Position · vitesse',fmt(x,4)+' · '+fmt(v,5));
    else if(step===4)html=row('Case ('+s.join(', ')+') · '+actions[layer],fmt(snap.q[s[0]][s[1]][layer],5))+row('Épisode',fmt(ep));
    else if(step===5){
      const tr=D.transitions[note];
      html=row('Q avant',fmt(tr.before,6))+row('Q après','<b id="after">'+fmt(tr.after,6)+'</b>');
    }else if(step===6){
      const n=Math.max(1,ep),share=D.exploration[n-1]/-D.rewards[n-1];
      html=row('ε · épisode '+fmt(n),fmt(D.epsilon[n-1],6))+
        row('Tirages aléatoires',pct(share))+row('Choix gloutons',pct(1-share))+
        '<div class="meter" style="background:#e965ab"><div style="width:'+share*100+'%"></div></div>';
    }else if(step===7)html=row('Entraînement · épisode '+fmt(ep),fmt(D.rewards[ep-1]))+row('Moyenne glissante',fmt(D.rolling[ep-1]))+row('Relecture gloutonne',fmt(run.reward));
    else if(step===8)html=row('Action',actions[a]||'Fin')+row(live?'Score direct':'Score de la relecture',fmt(run.reward))+row('Moyenne · 100 départs',fmt(D.evaluation?.mean))+row('Réussite · graine 0',pct(D.evaluation?.success_rate));
    if($('dynamic')&&$('dynamic').dataset.last!==html){
      $('dynamic').innerHTML=html;$('dynamic').dataset.last=html;
    }
    draw?.(step,snap,run.path,k,ep,layer);
  }
  function restart(){t=0;if(atEpisode())idx=0;play(true);refresh()}
  function summit(){
    step=mode=0;demo=true;live=null;idx=last;t=0;play(true);layout();
  }
  function toggle(){if(!playing&&t>=end()&&(!atEpisode()||idx===last))restart();else play(!playing)}
  function move(dir){navigate(demo?0:mode?step:(step+dir+10)%10)}
  function seek(value){
    play(false);
    if(atEpisode()){idx=value;t=0}else t=value;
    refresh();
  }
  document.addEventListener('click',e=>{
    const b=e.target.closest('button');if(!b)return;
    const d=b.dataset;
    if('mode'in d)navigate(step,+d.mode);
    if('step'in d)navigate(+d.step);
    if('lab'in d){lab=+d.lab;layout();document.querySelector('[data-lab="'+lab+'"]').focus()}
    if('layer'in d){layer=+d.layer;layout();document.querySelector('[data-layer="'+layer+'"]').focus()}
    if('note'in d){note=+d.note;navigate(5);document.querySelector('[data-note="'+note+'"]').focus()}
    if(b.id==='live'){live=Physics.live();t=0;play(true);layout()}
    if(b.id==='summit'||b.id==='ascent')summit();
    if(b.id==='renderer')setView(scene===vector);
    if(b.id==='play')toggle();
    if(b.id==='reset')restart();
    if(b.id==='back')move(-1);
    if(b.id==='next')move(1);
    if(b.id==='motion'){reduced=!reduced;motion();if(reduced)play(false)}
    if(b.id==='full')(document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen()).catch(()=>{});
  });
  $('slider').oninput=e=>seek(+e.target.value);
  $('speed').onchange=e=>rate=+e.target.value;
  document.addEventListener('keydown',e=>{
    if(e.ctrlKey||e.altKey||e.metaKey||e.target.matches('input,select'))return;
    const key=e.key.toLowerCase();
    if(key===' '){e.preventDefault();toggle()}
    if(key==='arrowright')move(1);
    if(key==='arrowleft'&&(step||mode))move(-1);
    if(/^[0-9]$/.test(key))navigate((+key+9)%10);
    if(key==='r')restart();
    if(key==='s')summit();
    if(key==='g')$('renderer').click();
    if(key==='c')navigate(step,1);
    if(key==='b')navigate(step,2);
    if(key==='v')navigate(step);
    if(key==='f')$('full').click();
    if(key==='m')$('motion').click();
    if(key==='l'){navigate(8);$('live').click()}
  });
  function frame(now){
    // Le timestamp rAF initial peut précéder performance.now() du chargement.
    // Ne jamais consulter le pas -1, même après une reprise d'onglet.
    const dt=prev===null?0:Math.max(0,Math.min(.15,(now-prev)/1000));prev=now;
    if(playing){
      time+=dt;t+=dt*rate*(demo?15:atEpisode()?63:20);
      if(t>end()+25){
        if(demo&&!reduced)t=0;
        else if(!step&&!mode&&!demo&&!reduced)summit();
        else if(atEpisode()&&idx<last){idx++;t=0}
        else{t=end();play(false)}
      }
    }
    if(playing||dirty||now<until){
      refresh();
      const state={tracks:paths(),step,t,mode,time,reduced,demo,snap:S[idx],split:!mode&&step>=3};
      try{scene.render(state)}catch(err){
        if(scene===vector)throw err;
        setView(false);vector.render(state);
      }
      if(!$('rescue').hidden){$('rescue').pause();$('rescue').hidden=true}
      dirty=false;
    }
    requestAnimationFrame(frame);
  }
  let until=0;
  new ResizeObserver(()=>{dirty=true;until=performance.now()+1200}).observe($('world'));
  motion();summit();if(reduced)play(false);requestAnimationFrame(frame);
}
