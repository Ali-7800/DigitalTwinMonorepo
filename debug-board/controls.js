const visual = document.querySelector('#visual');
const wheel = document.querySelector('#wheel');
let session, tool, gesture, dialDrag;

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

function showTarget(dial,value) {
  dial.style.setProperty('--angle',(value*54)+'deg');
  dial.setAttribute('aria-valuenow',value);
  dial.setAttribute('aria-valuetext',value.toFixed(2)+' kgf');
  dial.firstChild.textContent = value.toFixed(2);
}

function makeDial(motor) {
  const dial=document.createElement('div');
  dial.className='dial';
  dial.innerHTML='<span>—</span>';
  dial.tabIndex=0;
  for(const [name,value] of Object.entries({role:'slider','aria-label':'Motor '+motor+' target in kgf','aria-valuemin':0,'aria-valuemax':5}))
    dial.setAttribute(name,value);
  function preview(event) {
    const box=dial.getBoundingClientRect();
    const angle=Math.atan2(event.clientX-box.left-box.width/2,box.top+box.height/2-event.clientY)*180/Math.PI;
    showTarget(dial, Math.max(0,Math.min(5,Math.round((angle+135)/270*100)/20)));
  }
  dial.onpointerdown=event=>{
    if(dialDrag || event.button!==0)return;
    dialDrag=dial;selectMotor(motor);dial.setPointerCapture(event.pointerId);preview(event);
  };
  dial.onpointermove=event=>{if(dialDrag===dial && dial.hasPointerCapture(event.pointerId))preview(event)};
  dial.onpointerup=event=>{
    if(dialDrag!==dial || !dial.hasPointerCapture(event.pointerId))return;
    dialDrag=null;sendControl(motor,{target:dial.getAttribute('aria-valuenow')});
  };
  dial.onlostpointercapture=()=>{if(dialDrag===dial)dialDrag=null};
  dial.onkeydown=event=>{
    const value=Number(dial.getAttribute('aria-valuenow'));
    const next={Home:0,End:5,ArrowUp:value+.05,ArrowRight:value+.05,ArrowDown:value-.05,ArrowLeft:value-.05}[event.key];
    if(next===undefined)return;
    event.preventDefault();selectMotor(motor);showTarget(dial,Math.max(0,Math.min(5,Math.round(next*20)/20)));
    sendControl(motor,{target:dial.getAttribute('aria-valuenow')});
  };
  return dial;
}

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
      button.setPointerCapture(event.pointerId);startJog(motor,direction);
    };
    button.onlostpointercapture=releaseJog;
    button.oncontextmenu=event=>event.preventDefault();
    button.onkeydown=event=>{
      if([' ','Enter'].includes(event.key)){event.preventDefault();if(!event.repeat)startJog(motor,direction)}
    };
    button.onkeyup=releaseJog;
    button.onclick=event=>{if(event.detail===0 && !gesture){selectMotor(motor);sendControl(motor,{direction:String(direction)})}};
    group.append(button);
  }
  return group;
}

function renderControls(state) {
  const active=state.running && !state.stopping && ['pid','jog'].includes(state.tool);
  visual.hidden=!active;
  if(!active){releaseJog();session=null;dialDrag=null;return}
  if(state.session!==session){
    releaseJog();session=state.session;tool=state.tool;dialDrag=null;
    document.querySelector('#mode').textContent=tool==='pid'?'PID targets':'Manual winding';
    document.querySelector('#guide').textContent=tool==='pid'?'Drag a dial and release to apply the target in kgf. The reading below each dial is measured tension.':'Tap + to wind or − to unwind. Hold for continuous motion. Counts are commanded steps since launch.';
    wheel.replaceChildren();
    for(const [index,i] of state.motors.entries()){
      const station=document.createElement('div');
      station.className='station';
      station.dataset.motor=i;
      station.innerHTML='<strong>T'+index+' · M'+i+'</strong>';
      station.append(tool==='pid'?makeDial(i):makeJog(i),document.createElement('small'));
      wheel.append(station);
    }
    selectMotor(state.motors[0]);
  }
  const data=state.telemetry||{};
  [...wheel.children].forEach(station=>{
    const i=Number(station.dataset.motor);
    const dial=station.querySelector('.dial');
    if(dial && dial!==dialDrag && data.targets)showTarget(dial,data.targets[i]);
    station.lastChild.textContent=tool==='pid'?(data.loads?data.loads[i].toFixed(2)+' kgf':'— kgf'):(data.steps?data.steps[i]+' steps':'— steps');
  });
}
