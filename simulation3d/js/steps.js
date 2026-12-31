const steps = [
  ['Le défi','Le défi de la vallée','Pied au plancher, la voiture retombe. Pour atteindre le drapeau, elle devra d’abord prendre de l’élan en reculant.'],
  ['Le MDP','Décider à chaque pas','La position et la vitesse décrivent l’état. Une action modifie la vitesse, puis la position. Chaque pas coûte un point.'],
  ['Le hasard','Rouler au hasard','Même départ, tirages différents. Sans mémoire, les voitures changent de direction sans construire leur élan.'],
  ['La grille','Du mouvement aux cases','La voiture se déplace en continu. On range chaque observation dans une case pour que l’agent retrouve les états déjà visités.'],
  ['Table Q','La mémoire de l’agent','Chaque case conserve une valeur par action. Les actions qui coûtent le moins de pas ont les valeurs les plus élevées.'],
  ['Mise à jour','Apprendre en un pas','L’agent compare sa prévision à une nouvelle cible. Il corrige une seule valeur, celle de l’action qu’il vient de tenter.'],
  ['Exploration','Explorer ou exploiter ?','Au début, l’agent essaie des actions au hasard. Puis il s’appuie de plus en plus sur ce qu’il a appris.'],
  ['La courbe','Mesurer les progrès','Moins de pas, c’est un score moins négatif. La moyenne sur 100 épisodes permet de distinguer une tendance des réussites isolées.'],
  ['Politique','L’art de prendre de l’élan','À chaque pas, la voiture choisit l’action de plus grande valeur. Elle peut ainsi repartir à gauche pour mieux monter à droite.'],
  ['Le labo','Le laboratoire','Atteindre le drapeau et résoudre le problème ne sont pas synonymes. Il faut aussi l’atteindre assez vite, en moyenne.']
];
const modes=[
  null,
  ['Course','Quatre apprentissages, un départ','Quatre instantanés de la même table partent du même point. La progression n’est pas nécessairement régulière.'],
  ['Cerveau','Le relief de la table Q','Chaque colonne représente un état. Sa hauteur indique la meilleure des trois valeurs Q. Les cases jamais mises à jour restent à zéro.']
];
const labs=[
  ['Agents',[['REF','Q-Learning'],['SARSA','SARSA'],['random','Aléatoire']]],
  ['α min',[['REF','0,008'],['alpha_0.05','0,05'],['alpha_0.1','0,1'],['alpha_0.2','0,2']]],
  ['γ',[['gamma_0.55','0,55'],['gamma_0.75','0,75'],['gamma_0.9','0,9'],['REF','0,99']]],
  ['N',[['N_10','10'],['REF','12'],['N_20','20'],['N_40','40']]],
  ['Decay α, ε',[['decay_10','10'],['decay_25','25'],['decay_50','50'],['REF','100']]]
];
const NA='donnée non disponible';
const fmt=(x,d=3)=>x==null||!Number.isFinite(x)?NA:x.toLocaleString('fr-FR',{maximumFractionDigits:d});
const pct=x=>x==null?NA:fmt(100*x,2)+' %';
const actions=['← Gauche','○ Neutre','Droite →'];
const palette=['#fd76b7','#7581af','#58efff'];
const row=(name,val)=>'<div class="row"><span>'+name+'</span><strong>'+val+'</strong></div>';
const dot=(color,text)=>'<span><span style="color:'+color+'" class="dot"></span>'+text+'</span>';
const tabs=(list,k,kind)=>'<div class="tabs">'+list.map((s,i)=>'<button data-'+kind+'="'+i+'" aria-pressed="'+(i===k)+'">'+s+'</button>').join('')+'</div>';
function laboratory(index){
  const [name,entries]=labs[index], random=DATA.random;
  const source='Réglage de l’article · résultats du dépôt. Référence : N = 12, α min = 0,008, γ = 0,99. Décroissance logarithmique de α et ε (100).';
  const scores=entries.map(([key,label])=>{
    let r=DATA.summary[key];
    if(key==='random'&&random)r={eval_mean:random.mean,eval_mean_sd:random.sd_between_seeds,
      eval_best_seed:Math.max(...random.per_seed_mean),seed:'égalité',eval_success:random.success_rate};
    if(!r)return '<tr><td>'+label+'</td><td colspan="3">'+NA+'</td></tr>';
    return '<tr><td>'+label+'</td><td>'+fmt(r.eval_mean)+' ± '+fmt(r.eval_mean_sd)+'</td><td>'+fmt(r.eval_best_seed)+'<br><small class="muted">'+(key==='random'?'ex æquo':'graine '+r.seed)+'</small></td><td>'+pct(r.eval_success)+'</td></tr>';
  }).join('');
  return '<div class="micro">Évaluation finale · hors entraînement</div><h2>Comparer les réglages</h2>'+
    tabs(labs.map(x=>x[0]),index,'lab')+'<div class="note">'+source+'</div>'+
    '<table><thead><tr><th>'+name+'</th><th>Moyenne ± σ</th><th>Meilleure<br>graine</th><th>Réussite</th></tr></thead><tbody>'+scores+'</tbody></table>'+
    '<div class="note">10 graines × 100 épisodes. σ mesure la dispersion entre graines. Réussite = part des épisodes où le drapeau est atteint.</div>'+
    '<div class="note warning">Aucune configuration du dépôt n’atteint le seuil de '+fmt(DATA.threshold)+' en moyenne.</div>';
}
