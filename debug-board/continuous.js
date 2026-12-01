const forcePanel = document.querySelector('#continuous');
const graph = document.querySelector('#force-graph');
const context = graph.getContext('2d');
const maximumInput = document.querySelector('#maximum');
const decayInput = document.querySelector('#decay');
const touches = new Map();
const center = 240, radius = 180;
let forceSession, motorOrder, motorLocks, pending = false, changed = false;

function vertex(axis, level) {
  const angle = axis * Math.PI / 3;
  return [center + radius * level * Math.sin(angle), center - radius * level * Math.cos(angle)];
}

function polygon(levels, color, fill) {
  context.beginPath();
  const points = levels.map((level, axis) => vertex(axis, level));
  if (fill) {
    const inset = (point, neighbor) =>
      point.map((coordinate, i) => coordinate + 0.12 * (neighbor[i] - coordinate));
    points.forEach((point, axis) => {
      const before = inset(point, points[(axis + 5) % 6]);
      const after = inset(point, points[(axis + 1) % 6]);
      if (axis === 0) context.moveTo(...before);
      else context.lineTo(...before);
      context.quadraticCurveTo(...point, ...after);
    });
  } else {
    points.forEach(point => context.lineTo(...point));
  }
  context.closePath();
  if (fill) {
    context.fillStyle = fill;
    context.fill();
  }
  context.strokeStyle = color;
  context.stroke();
}

function drawForce(data) {
  const maximum = data.maximum ?? 1.5;
  context.clearRect(0, 0, graph.width, graph.height);
  context.lineWidth = 1;
  for (let i = 1; i <= 4; i++) polygon(Array(6).fill(i / 4), '#a7bab1');
  motorOrder.forEach((motor, axis) => {
    context.beginPath();
    context.moveTo(center, center);
    context.lineTo(...vertex(axis, 1));
    context.stroke();
    context.fillStyle = '#192c29';
    context.font = '17px system-ui';
    context.textAlign = 'center';
    context.textBaseline = 'middle';
    context.fillText('Motor ' + motor, ...vertex(axis, 1.17));
  });
  context.lineWidth = 3;
  for (const [values, line, fill] of [
    [data.targets, '#225846', '#22584622'], [data.loads, '#2269a2', '#2269a222']
  ]) {
    if (values) polygon(motorOrder.map(motor => Math.max(0, Math.min(1, values[motor] / maximum))), line, fill);
  }
}

function recordTouch(event) {
  const box = graph.getBoundingClientRect();
  const x = (event.clientX - box.left) * graph.width / box.width - center;
  const y = (event.clientY - box.top) * graph.height / box.height - center;
  const axis = (Math.round(Math.atan2(x, -y) / (Math.PI / 3)) + 6) % 6;
  if (motorLocks?.[motorOrder[axis]] !== true) {
    touches.delete(event.pointerId);
    return;
  }
  touches.set(event.pointerId, [motorOrder[axis], Math.min(1, Math.hypot(x, y) / radius)]);
}

graph.onpointerdown = event => {
  if (!forceSession || event.button !== 0) return;
  graph.setPointerCapture(event.pointerId);
  recordTouch(event);
  sendForce();
};
graph.onpointermove = event => { if (touches.has(event.pointerId)) recordTouch(event) };
graph.onpointerup = graph.onpointercancel = graph.onlostpointercapture =
  event => touches.delete(event.pointerId);
window.addEventListener('blur', () => touches.clear());
document.addEventListener('visibilitychange', () => { if (document.hidden) touches.clear() });

async function sendForce() {
  if (!forceSession || pending || (!changed && !touches.size)) return;
  const levels = Array(6).fill(-1);
  for (const [motor, level] of touches.values()) levels[motor] = Math.max(levels[motor], level);
  pending = true;
  changed = false;
  const ok = await sendControl(0, {
    maximum: maximumInput.value, decay: decayInput.value, levels: levels.join(',')
  }, forceSession);
  pending = false;
  if (!ok) touches.clear();
}
setInterval(sendForce, 80);

for (const [input, units] of [[maximumInput, 'kgf'], [decayInput, 'kgf/s']]) {
  input.oninput = () => {
    document.querySelector('#' + input.id + '-value').value = Number(input.value).toFixed(2) + ' ' + units;
  };
  input.onchange = () => { changed = true; sendForce() };
}

function renderContinuous(state, active) {
  const running = active && state.tool === 'continuous';
  forcePanel.hidden = !running;
  wheel.hidden = running;
  document.querySelector('#selected').hidden = running;
  if (!running) {
    touches.clear();
    forceSession = null;
    changed = false;
    return false;
  }
  const data = state.telemetry || {};
  motorLocks = data.locked;
  for (const [pointer, [motor]] of touches) {
    if (motorLocks?.[motor] !== true) touches.delete(pointer);
  }
  maximumInput.disabled = decayInput.disabled = !data.targets;
  const locks = document.querySelector('#force-locks');
  if (forceSession !== state.session) {
    touches.clear();
    changed = false;
    forceSession = state.session;
    motorOrder = state.motors;
    locks.replaceChildren(...motorOrder.map(motor => makePidLock(motor, state.session)));
    session = null;
    document.querySelector('#mode').textContent = 'Continuous interaction';
    document.querySelector('#guide').textContent = 'Touch near a motor spoke to set its target. Farther from center means more force. Release to let the target decay.';
  }
  for (const [input, value] of [[maximumInput, data.maximum ?? 1.5], [decayInput, data.decay ?? 0.1]]) {
    if (!changed && !pending && document.activeElement !== input) input.value = value;
    input.oninput();
  }
  motorOrder.forEach((motor, axis) => updatePidLock(locks.children[axis], motorLocks?.[motor], 'M' + motor + ' · '));
  drawForce(data);
  return true;
}
