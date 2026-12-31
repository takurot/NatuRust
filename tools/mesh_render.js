function turboJs(x) {
  x = Math.min(1, Math.max(0, x));
  const v = [1, x, x * x, x * x * x], w = [v[2] * v[2], v[3] * v[2]];
  const dot = (a, b) => a.reduce((s, q, i) => s + q * b[i], 0);
  return [
    dot(v, [0.13572138, 4.61539260, -42.66032258, 132.13108234]) + dot(w, [-152.94239396, 59.28637943]),
    dot(v, [0.09140261, 2.19418839, 4.84296658, -14.18503333]) + dot(w, [4.27729857, 2.82956604]),
    dot(v, [0.10667330, 12.64194608, -60.58204836, 110.36276771]) + dot(w, [-89.90310912, 27.34824973]),
  ].map(c => Math.round(255 * Math.min(1, Math.max(0, c))));
}
const vertexSource = `
attribute vec3 rest; attribute vec3 motion;
uniform mat4 transform; uniform float scale; uniform float pointSize;
varying float magnitude;
void main() {
  vec3 d = motion * scale;
  magnitude = length(d);
  gl_Position = transform * vec4(rest + d, 1.0);
  gl_PointSize = pointSize;
}`;
const fragmentSource = `
precision mediump float;
varying float magnitude;
uniform float legend; uniform int mode;
vec3 turbo(float x) {
  x = clamp(x, 0.0, 1.0);
  vec4 v4 = vec4(1.0, x, x * x, x * x * x); vec2 v2 = v4.zw * v4.z;
  return vec3(
    dot(v4, vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234)) + dot(v2, vec2(-152.94239396, 59.28637943)),
    dot(v4, vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333)) + dot(v2, vec2(4.27729857, 2.82956604)),
    dot(v4, vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771)) + dot(v2, vec2(-89.90310912, 27.34824973)));
}
void main() {
  if (mode == 0) { gl_FragColor = vec4(0.82 * turbo(magnitude / legend), 1.0); return; }
  if (mode == 1) { gl_FragColor = vec4(0.88, 0.91, 0.97, 0.55); return; }
  if (mode == 3) { gl_FragColor = vec4(0.24, 0.88, 0.74, 1.0); return; }
  if (mode == 4) { gl_FragColor = vec4(0.95, 0.68, 0.32, 1.0); return; }
  vec2 p = gl_PointCoord - 0.5; float r = length(p);
  if (r > 0.5) discard;
  if (mode == 5) { gl_FragColor = vec4(1.0, 0.72, 0.26, 1.0); return; }
  gl_FragColor = r > 0.34 ? vec4(0.04, 0.06, 0.12, 1.0) : vec4(1.0);
}`;

function multiply(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
    for (let k = 0; k < 4; k++) out[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
  return out;
}
function cameraTransform({ centre, radius, halfWidth, halfHeight }, yaw, pitch, aspect) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const move = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -centre[0], -centre[1], -centre[2], 1]);
  const turn = new Float32Array([cy, 0, -sy, 0, 0, 1, 0, 0, sy, 0, cy, 0, 0, 0, 0, 1]);
  const tilt = new Float32Array([1, 0, 0, 0, 0, cp, sp, 0, 0, -sp, cp, 0, 0, 0, 0, 1]);
  const distance = 6 * radius, near = distance - radius, far = distance + radius;
  const f = 0.92 * Math.min(distance / halfHeight, distance * aspect / halfWidth);
  const view = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -distance, 1]);
  const project = new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) / (near - far), -1,
                                    0, 0, 2 * far * near / (near - far), 0]);
  return multiply(project, multiply(view, multiply(tilt, multiply(turn, move))));
}

