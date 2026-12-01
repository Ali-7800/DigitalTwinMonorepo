const visual = document.querySelector('#visual');
const wheel = document.querySelector('#wheel');
let session, tool, gesture, sliderDrag;

function selectMotor(motor) {
  for(const node of wheel.children){
    const selected=Number(node.dataset.motor)===motor;
    node.classList.toggle('current',selected);
    if(selected)document.querySelector('#selected').textContent='Selected · '+node.firstChild.textContent;
  }
}

async function sendControl(motor, fields, id=session) {
  try {
    const response = await fetch('/control', {
      method:'POST', headers:{'Content-Type':'application/json','X-Debug-Board':'1'},
      body:JSON.stringify({session:id,motor:String(motor),...fields})
    });
    if (!response.ok) throw Error((await response.json()).error || 'Motor command failed');
    return true;
  } catch (error) {
    document.querySelector('#error').textContent = error.message;
    return false;
  }
}

function makeSlider(motor) {
  const slider = document.createElement('input');
  Object.assign(slider, {type:'range', min:0, max:5, step:0.05, value:0.1, disabled:true});
  slider.setAttribute('aria-label','Motor '+motor+' target in kgf');
  slider.onpointerdown=()=>{sliderDrag=slider;selectMotor(motor)};
  slider.oninput=()=>{
    selectMotor(motor);
    slider.nextSibling.textContent=Number(slider.value).toFixed(2)+' kgf target';
  };
  slider.onchange=()=>sendControl(motor,{target:slider.value});
  return slider;
}
window.addEventListener('pointerup',()=>{sliderDrag=null});
window.addEventListener('pointercancel',()=>{sliderDrag=null});

// Each renewal grants one bounded Xbox-sized jog, including when contact is lost.
async function startJog(motor,direction) {
  if(gesture)return;
  selectMotor(motor);
  const press={held:true,session};
  gesture=press;
  let repeated=false;
  do {
    if(!await sendControl(motor,{direction:String(direction)},press.session))break;
    await new Promise(resolve=>setTimeout(resolve,70));
    if(press.held)repeated=true;
  } while(press.held && session===press.session);
  if(repeated && session===press.session)await sendControl(motor,{direction:'0'},press.session);
  if(gesture===press)gesture=null;
}
function releaseJog(){if(gesture)gesture.held=false}
window.addEventListener('pointerup',releaseJog,true);
window.addEventListener('pointercancel',releaseJog,true);
window.addEventListener('touchend',releaseJog,true);
window.addEventListener('touchcancel',releaseJog,true);
window.addEventListener('pagehide',releaseJog);
visual.addEventListener('selectstart',event=>event.preventDefault());
window.addEventListener('blur',releaseJog);
document.addEventListener('visibilitychange',()=>{if(document.hidden)releaseJog()});

function makeJog(motor) {
  const group=document.createElement('div');
  group.className='jog-buttons';
  for(const direction of [-1,1]){
    const button=document.createElement('button');
    button.textContent=direction===1?'+':'−';
    button.setAttribute('aria-label',(direction===1?'Wind':'Unwind')+' motor '+motor);
    button.onpointerdown=event=>{
      if(event.button!==0 || gesture)return;
      event.preventDefault();
      button.setPointerCapture(event.pointerId);startJog(motor,direction);
    };
    button.onpointerup=releaseJog;
    button.onpointercancel=releaseJog;
    button.onlostpointercapture=releaseJog;
    button.onblur=releaseJog;
    button.oncontextmenu=event=>{event.preventDefault();releaseJog()};
    button.onkeydown=event=>{
      if([' ','Enter'].includes(event.key)){event.preventDefault();if(!event.repeat)startJog(motor,direction)}
    };
    button.onkeyup=releaseJog;
    button.onclick=event=>{if(event.detail===0 && !gesture){selectMotor(motor);sendControl(motor,{direction:String(direction)})}};
    group.append(button);
  }
  return group;
}

function makePidLock(motor, id) {
  const button = document.createElement('button');
  button.className = 'pid-lock';
  button.type = 'button';
  button.setAttribute('aria-label', 'Motor ' + motor + ' PID lock');
  button.onclick = async () => {
    const requested = button.getAttribute('aria-pressed') !== 'true';
    button.dataset.pending = String(requested);
    button.disabled = true;
    const ok = await sendControl(motor, {locked:String(requested)}, id);
    if (!ok) delete button.dataset.pending;
    else setTimeout(() => { delete button.dataset.pending }, 1500);
  };
  updatePidLock(button);
  return button;
}

function updatePidLock(button, locked, prefix = '') {
  if (typeof locked === 'boolean' && button.dataset.pending === String(locked)) delete button.dataset.pending;
  button.disabled = Boolean(button.dataset.pending) || typeof locked !== 'boolean';
  button.setAttribute('aria-pressed', String(locked === true));
  button.textContent = prefix + (locked === true ? 'Release PID' : locked === false ? 'Engage PID' : 'Waiting');
}

function renderControls(state) {
  const active=state.running && !state.stopping && ['pid','jog','continuous'].includes(state.tool);
  visual.hidden=!active;
  if(renderContinuous(state,active))return;
  if(!active){releaseJog();session=null;sliderDrag=null;return}
  if(state.session!==session){
    releaseJog();session=state.session;tool=state.tool;sliderDrag=null;
    document.querySelector('#mode').textContent=tool==='pid'?'PID targets':'Manual winding';
    document.querySelector('#guide').textContent=tool==='pid'?'Slide to set the target in kgf. Measured tension appears below the target.':'Tap + to wind or − to unwind. Hold for continuous motion. Counts are commanded steps since launch.';
    wheel.classList.toggle('sliders',tool==='pid');
    wheel.replaceChildren();
    for(const i of state.motors){
      const station=document.createElement('div');
      station.className='station';
      station.dataset.motor=i;
      station.innerHTML='<strong>Motor '+i+'</strong>';
      if(tool==='pid')station.append(makeSlider(i),document.createElement('small'),makePidLock(i,state.session));
      else station.append(makeJog(i));
      station.append(document.createElement('small'));
      wheel.append(station);
    }
    selectMotor(state.motors[0]);
  }
  const data=state.telemetry||{};
  [...wheel.children].forEach(station=>{
    const i=Number(station.dataset.motor);
    const slider=station.querySelector('input');
    if(slider){
      slider.disabled=!data.targets || data.locked?.[i] !== true;
      updatePidLock(station.querySelector('.pid-lock'), data.locked?.[i]);
      if(slider!==sliderDrag && data.targets)slider.value=data.targets[i];
      slider.nextSibling.textContent=data.targets?Number(slider.value).toFixed(2)+' kgf target':'Waiting for PID';
    }
    station.lastChild.textContent=tool==='pid'?(data.loads?data.loads[i].toFixed(2)+' kgf':'— kgf'):(data.steps?data.steps[i]+' steps':'— steps');
  });
}
