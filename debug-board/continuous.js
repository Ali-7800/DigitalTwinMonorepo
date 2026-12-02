const forcePanel = document.querySelector('#continuous');
const graph = document.querySelector('#force-graph');
const context = graph.getContext('2d');
const minimumInput = document.querySelector('#minimum');
const maximumInput = document.querySelector('#maximum');
const decayInput = document.querySelector('#decay');
const touches = new Map();
const center = 240, radius = 180;
const sqrt3 = Math.sqrt(3);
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
  for (let i = 1; i < 4; i++) polygon(Array(6).fill(i / 4), '#a7bab1');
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
  context.lineWidth = 2;
  polygon(Array(6).fill(1), '#192c29');
}

function spokeLevels(x, y) {
  const sector = (Math.atan2(x, -y) / (Math.PI / 3) + 6) % 6;
  const first = Math.floor(sector);
  const fraction = sector - first;
  return [first, (first + 1) % 6].map((axis, index) => {
    const [tipX, tipY] = vertex(axis, 1);
    const projection = (x * (tipX - center) + y * (tipY - center)) / radius ** 2;
    // Fade the farther spoke near a sector boundary to keep dragging continuous.
    const weight = Math.min(1, 2 * (index ? fraction : 1 - fraction));
    return [axis, Math.max(0, Math.min(1, projection * weight))];
  });
}

function recordTouch(event) {
  const box = graph.getBoundingClientRect();
  const x = (event.clientX - box.left) * graph.width / box.width - center;
  const y = (event.clientY - box.top) * graph.height / box.height - center;
  // A new touch must start inside the outer hexagon.
  if (!touches.has(event.pointerId) &&
      (Math.abs(x) > radius * sqrt3 / 2 || Math.abs(y) + Math.abs(x) / sqrt3 > radius)) return false;
  touches.set(event.pointerId, spokeLevels(x, y).map(([axis, level]) => [motorOrder[axis], level]));
  return true;
}

graph.onpointerdown = event => {
  if (!forceSession || event.button !== 0 || !recordTouch(event)) return;
  graph.setPointerCapture(event.pointerId);
  sendForce();
};
graph.onpointermove = event => { if (touches.has(event.pointerId) && graph.hasPointerCapture(event.pointerId)) recordTouch(event) };
graph.onpointerup = graph.onpointercancel = graph.onlostpointercapture =
  event => touches.delete(event.pointerId);
window.addEventListener('blur', () => touches.clear());
document.addEventListener('visibilitychange', () => { if (document.hidden) touches.clear() });

async function sendForce() {
  if (!forceSession || pending || (!changed && !touches.size)) return;
  const levels = Array(6).fill(-1);
  for (const finger of touches.values()) {
    for (const [motor, level] of finger) {
      if (motorLocks?.[motor] === true && level > 0) levels[motor] = Math.max(levels[motor], level);
    }
  }
  pending = true;
  changed = false;
  const ok = await sendControl(0, {
    minimum: minimumInput.value, maximum: maximumInput.value, decay: decayInput.value, levels: levels.join(',')
  }, forceSession);
  pending = false;
  if (!ok) touches.clear();
}
setInterval(sendForce, 80);

for (const [input, units] of [[minimumInput, 'kgf'], [maximumInput, 'kgf'], [decayInput, 'kgf/s']]) {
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
  minimumInput.disabled = maximumInput.disabled = decayInput.disabled = !data.targets;
  const locks = document.querySelector('#force-locks');
  if (forceSession !== state.session) {
    touches.clear();
    changed = false;
    forceSession = state.session;
    motorOrder = state.motors;
    locks.replaceChildren(...motorOrder.map(motor => makePidLock(motor, state.session)));
    session = null;
    document.querySelector('#mode').textContent = 'Continuous interaction';
    document.querySelector('#guide').textContent = 'Touch inside the outlined hexagon to set force. Touch a spoke for one motor or between spokes to blend two. Farther from center means more force. Release to let the targets decay to the minimum.';
  }
  for (const [input, value] of [[minimumInput, data.minimum ?? 0], [maximumInput, data.maximum ?? 1.5], [decayInput, data.decay ?? 0.1]]) {
    if (!changed && !pending && document.activeElement !== input) input.value = value;
    input.oninput();
  }
  motorOrder.forEach((motor, axis) => updatePidLock(locks.children[axis], motorLocks?.[motor], 'M' + motor + ' · '));
  drawForce(data);
  return true;
}
