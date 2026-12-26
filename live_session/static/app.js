import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";

// ------------------------------------------------------------------ helpers
const $ = (id) => document.getElementById(id);

async function post(path, body = {}) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || response.statusText);
  return data;
}

const format = (values, digits = 1) => values.map((value) => Number(value).toFixed(digits)).join(", ");

// ------------------------------------------------------------------ controls + status
const ui = { logFrom: 0, pending: false, status: null };

async function act(path, body) {
  ui.pending = true;
  $("message").textContent = "";
  render(ui.status);
  try {
    return await post(path, body);
  } catch (error) {
    $("message").textContent = error.message;
  } finally {
    ui.pending = false;
    await pollStatus();
  }
}

$("connect").onclick = () => act("/api/connect");
$("phase1Start").onclick = () => act("/api/phase1/start", { session: $("session").value });
$("phase1Stop").onclick = () => act("/api/phase1/stop");
$("phase2Start").onclick = () => act("/api/phase2/start", { session: $("session").value, detector: $("useDetector").checked });
$("phase2Stop").onclick = () => act("/api/phase2/stop");
$("abort").onclick = () => {
  if (confirm("Stop all streams and kill the running stages?")) act("/api/abort");
};
// Measure: the detector counts without a break, one measurement per window, until Stop measure.
$("measure").onclick = () => {
  const detector = ui.status && ui.status.streams.detector;
  if (detector && detector.measuring) act("/api/detector/measure/stop");
  else act("/api/detector/measure/start", { window_s: parseFloat($("windowS").value) });
};

function measureText(detector) {
  if (!detector) return "";
  const last = detector.last;
  let text = detector.replay
    ? (detector.recording ? `replaying the recorded measurements: ${detector.measurements} of ${detector.replay_total}`
       + (detector.measuring ? "" : " (finished)") : "")
    : detector.measuring ? `measuring, one result every ${detector.window_s} s` : "";
  if (last) {
    const time = new Date(last.timestamp * 1000).toLocaleTimeString();
    text += `${text ? "<br>" : ""}last (${time}): [${last.counts.join(", ")}] in ${last.window_s} s`;
    if (last.pose_check && !last.pose_check.ok) text += `<br><span class="warn">${last.pose_check.message}</span>`;
  } else if (detector.measuring) {
    text += "…";
  }
  return text;
}

function streamText(name, stream) {
  if (!stream) return "–";
  if (stream.error) return `<span class="error">${stream.error}</span>`;
  if (!stream.connected) return "not connected";
  if (name === "detector") {
    let text = stream.measuring ? "measuring" : stream.recording ? "ready" : "connected";
    if (stream.recording) text += `, ${stream.measurements} saved`;
    return text;
  }
  let text = stream.recording ? `recording, ${stream.frames} frames`
    : stream.writing ? `stopped, writing: ${stream.frames} frames` : "connected";
  if (stream.writing) text += `, ${stream.queued} left`;
  else if (stream.queued > 15) text += `, ${stream.queued} queued`;
  if (stream.replay_finished) text += " (replay finished)";
  return text;
}

function setBadge(element, state) {
  element.textContent = state;
  element.className = `badge ${state}`;
}

const TRACKING_HINTS = {
  starting: "tracking is loading: keep the probe still",
  searching: "looking for the probe: hold it over the mapped area",
  tracking: "OK, measurements are placed in the map",
  lost: "probe lost: move back over the mapped area",
  stalled: "no new pose",
};

function renderTracking(tracking) {
  if (!tracking) {
    setBadge($("trackingState"), "–");
    $("trackingHint").textContent = "";
    return;
  }
  setBadge($("trackingState"), tracking.state);
  $("trackingHint").textContent = TRACKING_HINTS[tracking.state] +
    (tracking.state === "stalled" ? ` for ${tracking.age_s} s` : "");
}

function render(status) {
  if (!status) return;
  const busy = status.busy || ui.pending;
  const phases = status.phases;
  const detector = status.streams.detector;
  $("connect").disabled = busy;
  $("phase1Start").disabled = busy;
  $("phase1Stop").disabled = ui.pending || phases["1"] !== "recording";
  $("phase2Start").disabled = busy;
  $("phase2Stop").disabled = ui.pending || phases["2"] !== "recording";
  const measuring = Boolean(detector && detector.measuring);
  const measure = $("measure");
  measure.textContent = measuring ? "Stop measure" : "Measure";
  measure.className = measuring ? "stop" : "primary";
  const replay = Boolean(detector && detector.replay);  // the recorded measurements play by themselves
  measure.disabled = replay || ui.pending ||
    (!measuring && (phases["2"] !== "recording" || !(detector && detector.recording)));
  measure.title = replay ? "Replay: the recorded measurements play at their times" : "";
  $("windowS").disabled = replay || measuring;
  $("measureResult").innerHTML = measureText(detector);
  renderTracking(status.tracking);
  $("abort").disabled = !status.busy || ui.pending;
  for (const id of ["session", "useDetector"]) $(id).disabled = busy;
  setBadge($("phase1State"), phases["1"]);
  setBadge($("phase2State"), phases["2"]);

  $("streamCamera").innerHTML = streamText("camera", status.streams.camera);
  $("streamUs").innerHTML = streamText("us", status.streams.us);
  $("streamNeedle").innerHTML = streamText("needle", status.streams.needle);
  $("streamDetector").innerHTML = streamText("detector", detector);
  $("currentSession").textContent = status.session || "";
  for (const [name, id] of [["camera", "Camera"], ["us", "Us"]]) {
    const active = Boolean(status.streams[name] && status.streams[name].connected);
    $(`preview${id}`).hidden = !active;
    $(`unused${id}`).hidden = active;
  }
  $("jobs").innerHTML = status.jobs.length
    ? status.jobs.map((job) => `<li><span>${job.name}</span><span class="${job.state}">${job.state}</span></li>`).join("")
    : "<li><span>none yet</span></li>";
}

async function pollStatus() {
  try {
    const status = await (await fetch(`/api/status?log_from=${ui.logFrom}`)).json();
    if (!ui.status) {
      $("session").value = status.session_name || status.default_session;
      $("dataDir").textContent = status.data_dir + "\\";
      $("windowS").value = status.detector_window_s;
      if (status.replay) {
        $("replayBadge").hidden = false;
        $("replayBadge").textContent = `replay: ${status.replay}`;
      }
    }
    ui.status = status;
    appendLog(status.log);
    ui.logFrom = status.log_total;
    render(status);
  } catch (error) {
    $("message").textContent = "Server not reachable";
  }
}

const MAX_LOG_CHARS = 200000;
function appendLog(lines) {
  if (!lines.length) return;
  const log = $("log");
  log.textContent += lines.join("\n") + "\n";
  if (log.textContent.length > MAX_LOG_CHARS) log.textContent = log.textContent.slice(-MAX_LOG_CHARS / 2);
  if ($("followLog").checked) log.scrollTop = log.scrollHeight;
}

// ------------------------------------------------------------------ 3D view (three.js, units: mm)
const SURFACE_COLORS = { 1: 0xd9a441, 2: 0x8b4fc7 };
const container = $("scene");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
renderer.setClearColor(0x12161c);
container.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 1, 1, 20000);
camera.add(new THREE.DirectionalLight(0xffffff, 1.6));  // light from the viewer
scene.add(camera, new THREE.HemisphereLight(0xffffff, 0x334155, 1.0));

// Small linear probe in the probe frame [mm]: origin in the middle of the probe bottom, x along
// the array (red marker on the +x side = right edge of the US image), y into the tissue (the
// body is at negative y), z = x cross y.
function createProbeModel() {
  const model = new THREE.Group();
  const body = new THREE.MeshStandardMaterial({ color: 0xcbd5e1, roughness: 0.55, metalness: 0.05 });
  const head = new THREE.Mesh(new RoundedBoxGeometry(40, 14, 12, 3, 2), body);
  head.position.y = -7;
  const handle = new THREE.Mesh(new RoundedBoxGeometry(24, 60, 16, 3, 5), body);
  handle.position.y = -14 - 30;
  const face = new THREE.Mesh(  // transducer face, on the skin
    new THREE.BoxGeometry(38, 0.8, 9),
    new THREE.MeshStandardMaterial({ color: 0x38bdf8, roughness: 0.4 }),
  );
  face.position.y = -0.4;
  const marker = new THREE.Mesh(
    new THREE.SphereGeometry(2.2, 16, 12),
    new THREE.MeshBasicMaterial({ color: 0xef4444 }),
  );
  marker.position.set(20, -7, 0);
  model.add(head, handle, face, marker);
  return model;
}

// Needle in the probe frame: created pointing along +y with the tip in the origin, then placed
// by updateNeedle(). The marker plate sits on its top; the guide is where the tip starts.
const NEEDLE_LENGTH_MM = 120;  // for drawing only
const needleMaterial = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.4 });
const needle = new THREE.Group();
{
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.8, 0.8, NEEDLE_LENGTH_MM - 6, 12), needleMaterial);
  shaft.position.y = -6 - (NEEDLE_LENGTH_MM - 6) / 2;
  const tip = new THREE.Mesh(new THREE.ConeGeometry(0.8, 6, 12), needleMaterial);
  tip.position.y = -3;  // the cone points to +y
  const plate = new THREE.Mesh(new THREE.BoxGeometry(20, 20, 1), new THREE.MeshStandardMaterial({ color: 0xf1f5f9 }));
  plate.position.y = -NEEDLE_LENGTH_MM;
  needle.add(shaft, tip, plate);
}
const needleGuide = new THREE.Mesh(
  new THREE.TorusGeometry(2.5, 0.8, 10, 24),
  new THREE.MeshStandardMaterial({ color: 0x64748b }),
);
needle.visible = needleGuide.visible = false;

function updateNeedle(data) {
  needle.visible = needleGuide.visible = Boolean(data);
  view.needle = data;
  if (!data) return;
  const direction = new THREE.Vector3(...data.direction_probe);
  needle.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction);
  needle.position.fromArray(data.tip_probe);
  needleGuide.position.fromArray(data.guide_probe);
  needleGuide.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), direction);  // ring around the needle
}

function needleText(data) {
  return `needle ${data.displacement_mm >= 0 ? "+" : ""}${data.displacement_mm.toFixed(1)} mm, ${data.angle_deg.toFixed(1)}°`;
}

// Scene coordinates = map frame.
const surfaces = new THREE.Group();
const probe = new THREE.Group();
probe.matrixAutoUpdate = false;
probe.visible = false;
probe.add(createProbeModel(), needle, needleGuide);
const trail = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.7 }));
const earlierSources = new THREE.Group();
const latestSource = new THREE.Group();
latestSource.add(
  new THREE.Mesh(new THREE.SphereGeometry(2.5, 24, 16), new THREE.MeshBasicMaterial({ color: 0xef4444 })),
  new THREE.Mesh(  // 1-sigma ellipsoid, scaled per result
    new THREE.SphereGeometry(1, 32, 16),
    new THREE.MeshBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0.18, depthWrite: false }),
  ),
);
latestSource.visible = false;
scene.add(surfaces, probe, trail, earlierSources, latestSource);

const view = {
  controls: null,
  poseInfo: null,      // last tracked probe pose
  needle: null,        // needle data of the last scene poll
  surfaceVersion: -1,
  sourceCount: -1,
  fitted: false,
};

function createControls(up) {
  if (view.controls) view.controls.dispose();
  camera.up.copy(up);
  view.controls = new OrbitControls(camera, renderer.domElement);
  view.controls.enableDamping = true;
}

function contentBounds() {
  const box = new THREE.Box3();
  for (const object of [surfaces, trail, earlierSources, latestSource]) {
    if (object.visible) box.expandByObject(object);
  }
  return box.isEmpty() ? null : box.getBoundingSphere(new THREE.Sphere());
}

function resetView() {
  createControls(new THREE.Vector3(0, 1, 0));
  scene.updateMatrixWorld(true);
  const sphere = contentBounds() || new THREE.Sphere(new THREE.Vector3(), 100);
  const radius = Math.max(sphere.radius, 30);
  camera.position.copy(sphere.center).add(new THREE.Vector3(1.2, 0.9, 1.6).multiplyScalar(radius * 1.6));
  view.controls.target.copy(sphere.center);
  view.controls.update();
}

$("resetView").onclick = resetView;
$("showTrail").onchange = () => (trail.visible = $("showTrail").checked);
$("showEarlier").onchange = () => (earlierSources.visible = $("showEarlier").checked);

const plyLoader = new PLYLoader();
async function loadSurfaces(classIds, version) {
  const meshes = await Promise.all(classIds.map(async (classId) => {
    const geometry = await plyLoader.loadAsync(`/api/surface/${classId}.ply?v=${version}`);
    geometry.computeVertexNormals();
    return new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
      color: SURFACE_COLORS[classId] || 0xb4b4b4,
      transparent: true, opacity: 0.55, side: THREE.DoubleSide, depthWrite: false,
      roughness: 0.7, metalness: 0.0,
    }));
  }));
  for (const old of [...surfaces.children]) {
    old.geometry.dispose();
    surfaces.remove(old);
  }
  surfaces.add(...meshes);
  view.fitted = false;
}

function updateSources(sources) {
  if (sources.length === view.sourceCount) return;
  view.sourceCount = sources.length;
  for (const old of [...earlierSources.children]) earlierSources.remove(old);
  const dot = new THREE.SphereGeometry(1.5, 12, 8);
  sources.slice(0, -1).forEach((source, i) => {
    const age = (sources.length - 1 - i) / sources.length;
    const mesh = new THREE.Mesh(dot, new THREE.MeshBasicMaterial({ color: 0xfb923c, transparent: true, opacity: 0.9 - 0.6 * age }));
    mesh.position.fromArray(source.source_map);
    earlierSources.add(mesh);
  });
  const latest = sources[sources.length - 1];
  latestSource.visible = Boolean(latest);
  if (latest) {
    latestSource.position.fromArray(latest.source_map);
    latestSource.children[1].scale.fromArray(latest.sigma_map.map((sigma) => Math.max(sigma, 0.5)));
  }
  renderSourceInfo(latest, sources.length);
}

function renderSourceInfo(latest, count) {
  if (!latest) {
    $("sourceInfo").textContent = "No gamma result yet.";
    return;
  }
  const time = new Date(latest.measurement_timestamp * 1000).toLocaleTimeString();
  $("sourceInfo").textContent =
    `Latest source (${time}, ${count} total): (${format(latest.source_map)}) mm map frame, ` +
    `σ (${format(latest.sigma_map, 0)}) mm, A ${(latest.activity_bq / 1000).toFixed(1)} kBq, ` +
    `counts [${latest.counts.join(", ")}] in ${latest.window_s} s`;
}

// Volumes of the US reconstruction (scanned and segmented part only).
function renderVolumes(volumes) {
  const lines = [];
  if (volumes?.thyroid_with_nodules_ml != null) lines.push(`thyroid + nodules  ${volumes.thyroid_with_nodules_ml.toFixed(2)} ml`);
  if (volumes?.nodules_ml != null) lines.push(`nodules            ${volumes.nodules_ml.toFixed(2)} ml`);
  $("volumes").textContent = lines.join("\n");
  $("volumes").hidden = !lines.length;
}

let scenePolling = false;
async function pollScene() {
  if (scenePolling) return;
  scenePolling = true;
  try {
    const data = await (await fetch("/api/scene")).json();
    if (!data.session) return;
    if (data.surface_version !== view.surfaceVersion) {
      view.surfaceVersion = data.surface_version;
      await loadSurfaces(data.surfaces, data.surface_version);
    }
    trail.geometry.dispose();
    trail.geometry = new THREE.BufferGeometry().setAttribute(
      "position", new THREE.Float32BufferAttribute(data.trail.flat(), 3));
    if (data.pose) {
      probe.matrix.set(...data.pose.T_map_probe.flat());
      probe.matrixWorldNeedsUpdate = true;
      probe.visible = true;
    } else {
      probe.visible = false;  // with the needle, which is only known relative to the probe
    }
    updateNeedle(data.needle);
    view.poseInfo = data.pose;
    updateSources(data.sources);
    renderVolumes(data.volumes);
    if (!view.fitted && contentBounds()) {
      view.fitted = true;
      resetView();
    }
  } catch (error) {
    /* the status poll reports the server */
  } finally {
    scenePolling = false;
  }
}

function updateHud() {
  const lines = ["drag: rotate, right-drag: pan, wheel: zoom"];
  if (!surfaces.children.length) lines.push("no US reconstruction yet");
  if (view.poseInfo) {
    lines.push(`pose ${new Date(view.poseInfo.timestamp * 1000).toLocaleTimeString()}${view.poseInfo.valid ? "" : "  LOST"}`);
  }
  if (view.needle) lines.push(needleText(view.needle));
  $("hud").textContent = lines.join("\n");
}

new ResizeObserver(() => {
  const { clientWidth: width, clientHeight: height } = container;
  renderer.setSize(width, height);
  camera.aspect = width / Math.max(height, 1);
  camera.updateProjectionMatrix();
}).observe(container);

renderer.setAnimationLoop(() => {
  view.controls.update();
  updateHud();
  renderer.render(scene, camera);
});

// ------------------------------------------------------------------ start
resetView();
pollStatus();
setInterval(pollStatus, 700);
pollScene();
setInterval(pollScene, 300);
