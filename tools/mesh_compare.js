const byId = id => document.getElementById(id);
const data = JSON.parse(byId("data").textContent);
const [rows, cols] = data.shape;
const vertexCount = rows * cols;
const components = vertexCount * 3;
const markerCount = data.points.length;
const markerComponents = markerCount * 3;
const scenarioSelect = byId("scenario");
const personSelect = byId("people");
const variantSelect = byId("variant");
const frameInput = byId("frame");
const status = byId("status");
const play = byId("play");
const charts = [byId("trace"), byId("trajectory")];
const initialView = { yaw: 0, pitch: .3 };
const view = { ...initialView };

function bytes(base64) {
  if (Uint8Array.fromBase64) return Uint8Array.fromBase64(base64);
  const string = atob(base64);
  const result = new Uint8Array(string.length);
  for (let i = 0; i < string.length; i++) result[i] = string.charCodeAt(i);
  return result;
}

async function displacement(encoded, count, vertices) {
  const compressed = new Blob([bytes(encoded)]);
  const stream = compressed.stream().pipeThrough(new DecompressionStream("gzip"));
  const raw = await new Response(stream).arrayBuffer();
  if (raw.byteLength !== data.models.length * count * vertices * 12)
    throw new Error("Incorrect mesh frame length");
  return new Int16Array(raw);
}

const rest = new Float32Array(data.models.length * 2 * components);
const markerRest = new Float32Array(data.models.length * 2 * markerComponents);
let low = [0, 0, 0], high = [.036, .028, .02];
data.models.forEach((model, i) => model.rest.forEach((side, s) => {
  const values = new Float32Array(bytes(side).buffer);
  if (values.length !== components || !values.every(Number.isFinite)) throw new Error("Invalid rest mesh");
  const sideIndex = i * 2 + s;
  rest.set(values, sideIndex * components);
  data.points.forEach((point, k) => {
    markerRest.set(values.subarray(point * 3, point * 3 + 3), sideIndex * markerComponents + k * 3);
  });
  for (let p = 0; p < values.length; p += 3) {
    for (let axis = 0; axis < 3; axis++) {
      low[axis] = Math.min(low[axis], values[p + axis]);
      high[axis] = Math.max(high[axis], values[p + axis]);
    }
  }
}));
const bounds = {
  centre: low.map((value, i) => (value + high[i]) / 2),
  radius: Math.hypot(...high.map((value, i) => value - low[i])) / 2 + .05,
  halfWidth: Math.max(high[0] - low[0], high[2] - low[2]) / 2 + .035,
  halfHeight: Math.max(high[1] - low[1], high[2] - low[2]) / 2 + .035,
};

const triangles = [], grid = [], rim = [];
for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
  const vertex = r * cols + c;
  if (r < rows - 1) grid.push(vertex, vertex + cols);
  if (c < cols - 1) {
    grid.push(vertex, vertex + 1);
    if (r === 0) rim.push(vertex, vertex + 1);
    if (r < rows - 1) triangles.push(vertex, vertex + cols, vertex + cols + 1,
                                      vertex, vertex + cols + 1, vertex + 1);
  }
}
const index = new Uint16Array([...triangles, ...grid, ...rim]);

function shader(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
  return shader;
}

class Pane {
  constructor(id) {
    this.canvas = byId("view-" + id);
    this.panel = byId("pane-" + id);
    this.metrics = byId("metrics-" + id);
    const gl = this.canvas.getContext("webgl", { antialias: true });
    if (!gl) throw new Error("WebGL is unavailable");
    this.gl = gl;
    const program = gl.createProgram();
    gl.attachShader(program, shader(gl, gl.VERTEX_SHADER, vertexSource));
    gl.attachShader(program, shader(gl, gl.FRAGMENT_SHADER, fragmentSource));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    this.mode = gl.getUniformLocation(program, "mode");
    this.matrix = gl.getUniformLocation(program, "transform");
    this.pointSize = gl.getUniformLocation(program, "pointSize");
    this.position = gl.getAttribLocation(program, "rest");
    this.motion = gl.getAttribLocation(program, "motion");
    gl.enableVertexAttribArray(this.position);
    gl.uniform1f(gl.getUniformLocation(program, "scale"), data.scale_m);
    gl.uniform1f(gl.getUniformLocation(program, "legend"), data.legend_mm / 1000);

    this.rest = this.buffer(gl.ARRAY_BUFFER, rest);
    this.frames = gl.createBuffer();
    this.markerRest = this.buffer(gl.ARRAY_BUFFER, markerRest);
    this.markerFrames = gl.createBuffer();
    this.reference = this.buffer(gl.ARRAY_BUFFER, new Float32Array(markerCount * 3), gl.DYNAMIC_DRAW);
    this.axes = this.buffer(gl.ARRAY_BUFFER, new Float32Array([0,0,0, .036,0,0, 0,0,0, 0,.028,0, 0,0,0, 0,0,.02]));
    this.buffer(gl.ELEMENT_ARRAY_BUFFER, index);
    gl.enable(gl.SCISSOR_TEST);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.polygonOffset(1, 1);
    gl.clearColor(.043, .063, .10, 1);
  }

  buffer(target, values, usage = this.gl.STATIC_DRAW) {
    const buffer = this.gl.createBuffer();
    this.gl.bindBuffer(target, buffer);
    this.gl.bufferData(target, values, usage);
    return buffer;
  }

  load([vertices, markers]) {
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.frames);
    this.gl.bufferData(this.gl.ARRAY_BUFFER, vertices, this.gl.STATIC_DRAW);
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.markerFrames);
    this.gl.bufferData(this.gl.ARRAY_BUFFER, markers, this.gl.STATIC_DRAW);
  }

  positions(buffer, bytes = 0) {
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, buffer);
    this.gl.vertexAttribPointer(this.position, 3, this.gl.FLOAT, false, 0, bytes);
  }

  bindFrame(rest, frames, size, model, side, count, frame) {
    const gl = this.gl;
    this.positions(rest, (model * 2 + side) * size * 4);
    gl.bindBuffer(gl.ARRAY_BUFFER, frames);
    gl.vertexAttribPointer(this.motion, 3, gl.SHORT, false, 0, ((model * count + frame) * 2 + side) * size * 2);
    gl.enableVertexAttribArray(this.motion);
  }

  mesh(model, side, count, frame, wire) {
    const gl = this.gl;
    this.bindFrame(this.rest, this.frames, components, model, side, count, frame);
    gl.enable(gl.POLYGON_OFFSET_FILL);
    this.elements(gl.TRIANGLES, 0, triangles.length, 0);
    gl.disable(gl.POLYGON_OFFSET_FILL);
    if (wire) this.elements(gl.LINES, 1, grid.length, triangles.length);
  }

  landmarks(model, side, count, frame) {
    const gl = this.gl;
    this.bindFrame(this.rest, this.frames, components, model, side, count, frame);
    this.elements(gl.LINES, 3, rim.length, triangles.length + grid.length);
    this.bindFrame(this.markerRest, this.markerFrames, markerComponents, model, side, count, frame);
    gl.uniform1i(this.mode, 2);
    gl.drawArrays(gl.POINTS, 0, markerCount);
  }

  elements(primitive, mode, count, offset) {
    this.gl.uniform1i(this.mode, mode);
    this.gl.drawElements(primitive, count, this.gl.UNSIGNED_SHORT, offset * 2);
  }

  guides(fem) {
    const gl = this.gl;
    gl.disableVertexAttribArray(this.motion);
    gl.vertexAttrib3f(this.motion, 0, 0, 0);
    this.positions(this.axes);
    gl.uniform1i(this.mode, 4);
    gl.drawArrays(gl.LINES, 0, 6);
    if (!fem) return;
    const points = Float32Array.from(fem.flatMap((xyz, p) => xyz.map((v, a) => v + rest[data.points[p] * 3 + a])));
    this.positions(this.reference);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, points);
    gl.uniform1i(this.mode, 5);
    gl.drawArrays(gl.POINTS, 0, markerCount);
  }

  draw(state, variant, people, fem) {
    const gl = this.gl;
    const { width, height } = fit(this.canvas);
    gl.scissor(0, 0, width, height);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const columns = Math.min(people, Math.max(1, Math.round(Math.sqrt(people * width / height))));
    const rows = Math.ceil(people / columns);
    const w = width / columns, h = height / rows;
    gl.uniformMatrix4fv(this.matrix, false, cameraTransform(bounds, view.yaw, view.pitch, w / h));
    gl.uniform1f(this.pointSize, Math.max(2, Math.min(7, h / 37)));
    const count = state.case.time_s.length;
    const wire = byId("wire").checked;
    for (let i = 0; i < people; i++) {
      const x = Math.round((i % columns) * w), y = Math.round(height - (Math.floor(i / columns) + 1) * h);
      gl.viewport(x, y, Math.round(w), Math.round(h));
      gl.scissor(x, y, Math.round(w), Math.round(h));
      const model = data.people[i];
      for (let side = 0; side < 2; side++) this.mesh(model, side, count, state.frame, wire);
      gl.disable(gl.DEPTH_TEST);
      for (let side = 0; side < 2; side++) this.landmarks(model, side, count, state.frame);
      this.guides(i === 0 && fem);
      gl.enable(gl.DEPTH_TEST);
    }
    this.canvas.dataset.timeS = state.case.time_s[state.frame];
    this.panel.dataset.frame = state.frame;
    this.panel.dataset.variant = variant;
    this.metrics.textContent = readout(state.case.variants[variant], state.frame, people, state.baseline !== "v1");
  }
}

function fit(canvas) {
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.max(1, Math.round(canvas.clientWidth * ratio));
  const height = Math.max(1, Math.round(canvas.clientHeight * ratio));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  return { width, height };
}

function readout(variant, frame, people, traceSurface) {
  const diagnostic = variant.diagnostics[frame];
  const result = [];
  const held = ["L", "R"].filter((_, side) => variant.first_rejections[frame][side]);
  if (held.length) result.push(held.join("/") + " mesh held · live landmarks shown");
  const partial = ["L", "R"].filter((_, side) => variant.first_partials?.[frame][side]);
  if (partial.length) result.push(partial.join("/") + " partial mesh update · live landmarks shown");
  if (variant.partials && people > 1) {
    const updated = variant.partials[frame], heldCount = variant.rejections[frame];
    result.push(`${2 * people - updated - heldCount} exact · ${updated} partial · ${heldCount} held sides`);
  }
  for (const [i, side] of ["L", "R"].entries()) {
    const count = variant.first_landmark_proxy_conflicts[frame][i];
    if (count) result.push(`${side} ${count} ${count === 1 ? "landmark" : "landmarks"} beyond chest proxy`);
    const pinConflicts = variant.first_pin_strain_conflicts[frame][i];
    if (pinConflicts) result.push(`${side} pinned targets exceed the edge-strain bound`);
  }
  const geometry = [];
  const percent = (key, label) => {
    if (Number.isFinite(diagnostic[key])) geometry.push(label + " " + (100 * diagnostic[key]).toFixed(1) + "%");
  };
  percent("max_edge_strain", "L max edge strain");
  percent("volume_error", "Volume error");
  for (const [key, name] of [["inverted_triangles", "inversions"], ["penetrating_vertices", "penetrations"],
                              ["self_intersections", "intersections"]])
    if (Number.isFinite(diagnostic[key])) geometry.push(diagnostic[key] + " " + name);
  if (geometry.length && traceSurface && !diagnostic.status && variant.first_rejections[frame][0])
    result.push("Rejected candidate (L) · " + geometry.join(" · "));
  else
    result.push(...geometry);
  const metricLabel = traceSurface ? "Live landmarks · " : "";
  if (variant.stop) {
    const { settling_s, residual_ratio } = variant.stop;
    const settling = Number.isFinite(settling_s) ? settling_s.toFixed(3) + " s" : "unavailable";
    result.push(metricLabel + "N3 settling " + settling);
    if (Number.isFinite(residual_ratio)) result.push(metricLabel + "N3 residual " + (residual_ratio * 100).toFixed(1) + "%");
  }
  if (variant.metrics) result.push(metricLabel + "FEM RMSE " + (1000 * variant.metrics.rmse_m).toFixed(3) + " mm");
  if (people > 1) {
    const crowd = [[variant.landmark_proxy_conflicts, "with landmarks beyond proxy"],
                   [variant.incompatible ?? variant.pin_strain_conflicts, "with incompatible pins"]];
    if (!variant.partials) crowd.unshift([variant.rejections, "rejected"]);
    for (const [counts, detail] of crowd) {
      const count = counts[frame];
      if (count) result.push(`${count} ${count === 1 ? "side" : "sides"} ${detail} in exported crowd`);
    }
  }
  return result.join(" · ") || "Diagnostics unavailable";
}

function scenarioDescription(scenario) {
  if (scenario.reference) return "FEM RMSE uses all scored frames and the archived chest drive.";
  if (scenario.reference_quality) return "FEM overlay unavailable for this quality flag: " + scenario.reference_quality + ".";
  if (scenario.custom_motion) return "The motion input is external. Surfaces and white landmarks are model predictions.";
  return "The timestamped path uses the same synthetic pose motion. No measured human tracks are included.";
}

function stroke(context, series, toX, toY) {
  context.strokeStyle = series.color;
  context.lineWidth = 1.5;
  context.setLineDash(series.dash);
  context.beginPath();
  series.xy.forEach(([x, y], i) => context[i === 0 ? "moveTo" : "lineTo"](toX(x), toY(y)));
  context.stroke();
  context.setLineDash([]);
}

function chart(canvas, curves, { cursor, stop, xlabel, ylabel, active }) {
  const { width, height } = fit(canvas);
  const ctx = canvas.getContext("2d");
  const ratio = width / Math.max(1, canvas.clientWidth);
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  const w = width / ratio, h = height / ratio;
  ctx.clearRect(0, 0, w, h);
  const xy = curves.flatMap(curve => curve.xy);
  const xs = xy.map(([x]) => x), ys = xy.map(([, y]) => y);
  const loX = Math.min(...xs), hiX = Math.max(...xs);
  const loY = Math.min(0, ...ys), hiY = Math.max(0, ...ys);
  const l = 44, r = w - 14, b = h - 27, t = 14;
  const horizontal = value => l + (r - l) * (value - loX) / Math.max(hiX - loX, .01);
  const vertical = value => b - (b - t) * (value - loY) / Math.max(hiY - loY, .01);
  ctx.font = "11px system-ui";
  ctx.strokeStyle = "#2b3a50";
  ctx.strokeRect(l, t, r - l, b - t);
  ctx.fillStyle = "#aab9cd";
  ctx.fillText(hiY.toFixed(1), 6, t + 3);
  ctx.fillText(loY.toFixed(1), 6, b);
  ctx.fillText(ylabel, 6, (t + b) / 2);
  ctx.fillText(loX.toFixed(2), l, b + 14);
  ctx.fillText(hiX.toFixed(2), r - 26, b + 14);
  ctx.fillText(xlabel, (l + r) / 2 - 19, b + 16);
  curves.forEach(series => stroke(ctx, series, horizontal, vertical));
  if (Number.isFinite(stop))
    stroke(ctx, { color: "#ffbf6f", dash: [2, 5], xy: [[stop, loY], [stop, hiY]] }, horizontal, vertical);
  if (Number.isFinite(cursor)) {
    stroke(ctx, { color: "#e2e8f1", dash: [3, 4], xy: [[cursor, loY], [cursor, hiY]] }, horizontal, vertical);
  }
  if (active) active.forEach(({ xy, color }) => {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(horizontal(xy[0]), vertical(xy[1]), 3, 0, 2 * Math.PI);
    ctx.fill();
  });
}

function curves(state) {
  const point = data.landmarks.indexOf("N3");
  const { reference, time_s: times, variants } = state.case;
  const source = [variants[state.baseline], variants[state.variant]].map(v => {
    const frames = variants[state.variant].baseline ? v.surface_landmarks_m : v.landmarks_m;
    return frames.map(frame => frame[point]);
  });
  if (reference) source.push(reference.display_m.map(frame => frame[point]));
  const style = [[], [5, 3], [2, 3]];
  const axes = ["#ff9988", "#70d6bf", "#9cb8ff"];
  const colors = ["#9cb8ff", "#70d6bf", "#ffbf6f"];
  const traces = source.flatMap((frames, i) => axes.map((color, a) => ({
    color, dash: style[i], xy: frames.map((p, j) => [times[j], p[a] * 1000]),
  })));
  const path = ([, y, z]) => [z * 1000, y * 1000];
  const trajectory = source.map((frames, i) => ({ color: colors[i], dash: style[i], xy: frames.map(path) }));
  return { traces, trajectory };
}

function drawCharts(state) {
  const { traces, trajectory } = state.curves;
  chart(charts[0], traces, { cursor: state.case.time_s[state.frame], stop: state.case.stop_s, xlabel: "Time (s)", ylabel: "mm" });
  chart(charts[1], trajectory, { xlabel: "Z (mm)", ylabel: "Y (mm)",
    active: trajectory.map(({ xy, color }) => ({ xy: xy[state.frame], color })) });
}

const state = {
  case: null, frame: 0, variant: "", baseline: "v1", playing: false, request: null, clock: null,
  generation: 0, loading: false, failed: false,
};
const panes = [];
const fps = { start: 0, n: 0, value: 0 };
byId("top").textContent = data.legend_mm + " mm";
byId("bar").style.background = "linear-gradient(90deg," + Array.from({ length: 11 }, (_, i) =>
  "rgb(" + turboJs(i / 10).map(c => Math.round(.82 * c)).join(",") + ")").join(",") + ")";
Object.entries(data.scenarios).forEach(([key, scenario]) => scenarioSelect.add(new Option(scenario.label, key)));
[...new Set([1, data.people.length])].forEach(n => personSelect.add(new Option(String(n), String(n))));
personSelect.value = data.people.length;

function position(frame) {
  state.frame = Math.max(0, Math.min(frame, state.case.time_s.length - 1));
  frameInput.value = state.frame;
}

function playing(value) {
  state.playing = value;
  state.clock = null;
  fps.n = 0;
  fps.value = 0;
  play.textContent = value ? "Pause" : "Play";
}

function schedule() {
  if (state.case && !state.loading && !state.failed && state.request === null)
    state.request = requestAnimationFrame(tick);
}

function tick(now) {
  state.request = null;
  if (!state.case || state.loading || state.failed) return;
  const times = state.case.time_s;
  if (state.playing) {
    const speed = Number(byId("speed").value);
    if (state.clock === null) {
      state.clock = now - (times[state.frame] - times[0]) * 1000 / speed;
      fps.start = now;
    }
    const target = times[0] + (now - state.clock) * speed / 1000;
    let next = state.frame;
    while (next + 1 < times.length && times[next + 1] <= target) next++;
    position(next);
    fps.n++;
    if (now - fps.start >= 500) {
      fps.value = 1000 * fps.n / (now - fps.start);
      fps.n = 0;
      fps.start = now;
    }
    if (next === times.length - 1) playing(false);
  }
  const count = Number(personSelect.value);
  const visible = byId("fem").checked && state.case.reference;
  const fem = visible ? state.case.reference.display_m[state.frame] : null;
  const start = performance.now();
  panes[0].draw(state, state.baseline, count, fem);
  panes[1].draw(state, state.variant, count, fem);
  const drawMs = performance.now() - start;
  drawCharts(state);
  status.textContent = `${count} ${count === 1 ? "person" : "people"} · ${times[state.frame].toFixed(3)} s` +
    (state.playing && fps.value ? ` · ${fps.value.toFixed(0)} fps` : "");
  status.dataset.drawMs = drawMs.toFixed(3);
  if (state.playing) schedule();
}

function stopPending() {
  playing(false);
  if (state.request !== null) cancelAnimationFrame(state.request);
  state.request = null;
  play.disabled = true;
  frameInput.disabled = true;
  byId("prev").disabled = true;
  byId("next").disabled = true;
}

async function select(reset) {
  if (state.failed) return;
  const generation = ++state.generation;
  state.loading = true;
  stopPending();
  status.textContent = "Loading…";
  const scenario = data.scenarios[scenarioSelect.value];
  if (reset) {
    variantSelect.replaceChildren();
    for (const key of Object.keys(scenario.variants))
      if (key !== "v1") variantSelect.add(new Option(data.variants[key], key));
    variantSelect.value = ["repair-combined", "repair", "mesh"].find(key => key in scenario.variants);
  }
  const choice = variantSelect.value;
  try {
    const baseline = scenario.variants[choice].baseline ?? "v1";
    const variants = [scenario.variants[baseline], scenario.variants[choice]];
    const count = scenario.time_s.length;
    const tracks = new Map();
    for (const { source } of variants) {
      if (!tracks.has(source))
        tracks.set(source, displacement(scenario.landmark_displacement[source], count, markerCount));
    }
    const buffers = await Promise.all(variants.map(variant => Promise.all([
      displacement(variant.displacement, count, vertexCount), tracks.get(variant.source),
    ])));
    if (generation !== state.generation) return;
    panes.forEach((pane, i) => pane.load(buffers[i]));
    const firstFrame = reset || state.case !== scenario ? 0 : state.frame;
    state.case = scenario;
    state.variant = choice;
    state.baseline = baseline;
    state.curves = curves(state);
    state.loading = false;
    frameInput.max = scenario.time_s.length - 1;
    position(firstFrame);
    byId("title-a").textContent = "A · " + (baseline === "v1" ? "V1 Gaussian" : data.variants[baseline]);
    byId("provenance").textContent = scenario.provenance;
    byId("overlay").hidden = byId("fem-key").hidden = !scenario.reference;
    const n3 = baseline === "v1" ? "N3" : "Displayed surface N3";
    byId("trace-title").textContent = scenario.stop_s === null ? n3 + " displacement by axis" : "Stop response · " + n3;
    byId("detail").textContent = `${data.models[0].label}, left side · Trace colors X coral, Y green, Z blue. ` +
      "A solid, B dashed, FEM dotted. The rendered grid is an open technical surface. " +
      (choice === "physics" ? "V2 uses the same chest drive and Gaussian mesh as A. Its independent validation is pending. " : "") +
      (baseline === "v1" ? "" : "A and B use the same landmarks. The traces follow the displayed mesh. ") +
      scenarioDescription(scenario);
    play.disabled = frameInput.disabled = byId("prev").disabled = byId("next").disabled = false;
    schedule();
  } catch (error) {
    if (generation !== state.generation) return;
    state.case = null;
    state.loading = false;
    status.textContent = "Unable to load comparison: " + error.message;
  }
}

function dragOn(canvas) {
  let drag = null;
  canvas.addEventListener("pointerdown", event => {
    if (drag) return;
    canvas.setPointerCapture(event.pointerId);
    drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
  });
  canvas.addEventListener("pointermove", event => {
    if (!drag || event.pointerId !== drag.id) return;
    view.yaw += (event.clientX - drag.x) * .008;
    view.pitch = Math.max(-1.4, Math.min(1.4, view.pitch + (event.clientY - drag.y) * .008));
    drag = { ...drag, x: event.clientX, y: event.clientY };
    schedule();
  });
  canvas.addEventListener("lostpointercapture", event => {
    if (drag && event.pointerId === drag.id) drag = null;
  });
}

function contextLost() {
  state.generation++;
  state.failed = true;
  stopPending();
  status.textContent = "WebGL context lost. Reload the page to resume comparison.";
}

function pauseAt(frame) {
  if (!state.case || frameInput.disabled) return;
  playing(false);
  position(frame);
  schedule();
}

try {
  panes.push(new Pane("a"), new Pane("b"));
  for (const pane of panes) {
    dragOn(pane.canvas);
    pane.canvas.addEventListener("webglcontextlost", contextLost);
  }
  const resize = new ResizeObserver(schedule);
  [...panes.map(pane => pane.canvas), ...charts].forEach(canvas => resize.observe(canvas));
  scenarioSelect.onchange = () => select(true);
  variantSelect.onchange = () => select(false);
  personSelect.onchange = byId("fem").onchange = byId("wire").onchange = schedule;
  byId("speed").onchange = () => playing(state.playing);
  byId("reset").onclick = () => { Object.assign(view, initialView); schedule(); };
  byId("prev").onclick = () => pauseAt(state.frame - 1);
  byId("next").onclick = () => pauseAt(state.frame + 1);
  frameInput.oninput = () => pauseAt(Number(frameInput.value));
  play.onclick = () => {
    if (state.playing) pauseAt(state.frame);
    else {
      if (state.frame === state.case.time_s.length - 1) position(0);
      playing(true);
      schedule();
    }
  };
  select(true);
} catch (error) {
  status.textContent = error.message;
}
