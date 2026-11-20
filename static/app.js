/**
 * HTI Lab Interactive Avatar Interface (Veda)
 * - Three.js 3D Avatar Rendering with Cinematic Lighting
 * - Web Audio API AnalyserNode Real-Time Lip-Sync
 * - Morph Targets (avatar.glb): jawOpen, mouthWide, mouthRound, upperLipUp, eyeBlink
 * - Natural Breathing, Micro-Saccades, Eye Blinking & Head Gestures
 * - WebSocket Telemetry & State Synchronization
 */

// ================= Global State & Elements =================
let scene, camera, renderer, controls;
let avatarMesh = null;
let morphMeshes = [];      // every mesh part that carries the mouth blendshapes (skin, lips, mouth interior)
let avatarModel = null;
let morphDict = {};
let bones = {};
let initialBoneRotations = {};

// Audio & Lip-Sync
let audioCtx = null;
let analyser = null;
let gainNode = null;
let isAudioUnlocked = false;
let isSpeaking = false;
let audioQueue = [];
let isPlayingQueue = false;

// Lip-sync values: [jawOpen, mouthWide, mouthRound, upperLipUp], each 0..1
const MOUTH_SHAPES = ['jawOpen', 'mouthWide', 'mouthRound', 'upperLipUp'];
const BLINK_SHAPE = 'eyeBlink';
let blinkVal = 0;          // 0 = eyes open, 1 = closed
let mouthVals = [0, 0, 0, 0];
let specData = null;
let delayNode = null;
let mouthAnalyzer = null;
let proceduralJaw = null;   // only used if the browser cannot decode the audio
// Seconds the voice is held back before the speakers while the mouth already "hears" it.
// If the mouth looks EARLY make this smaller (0), if LATE make it bigger (0.06).
const LIP_DELAY = 0.03;

// Natural Eye Blinking
let isBlinking = false;
let blinkStartTime = 0;
let nextBlinkTime = 2.5;

// Interaction & Posture State
let currentState = 'idle'; // 'idle', 'active' (thinking), 'listening', 'speaking'
let mouseX = 0, mouseY = 0;
let targetHeadRotY = 0, targetHeadRotX = 0;
let isPortraitView = true;

// UI DOM Elements
const canvas = document.getElementById('avatarCanvas');
const ambientGlow = document.getElementById('ambientGlow');
const stateDot = document.getElementById('stateDot');
const statusPill = document.getElementById('statusPill');
const statusLabel = document.getElementById('statusLabel');
const indicatorRing = document.getElementById('indicatorRing');
const waveBars = document.getElementById('waveBars');
const pipCamera = document.getElementById('pipCamera');
const unlockOverlay = document.getElementById('unlockOverlay');
const viewToggleBtn = document.getElementById('viewToggleBtn');
const cameraToggleBtn = document.getElementById('cameraToggleBtn');
const audioToggleBtn = document.getElementById('audioToggleBtn');
const chatDrawer = document.getElementById('chatDrawer');
const chatToggleBtn = document.getElementById('chatToggleBtn');
const chatCloseBtn = document.getElementById('chatCloseBtn');
const chatMessages = document.getElementById('chatMessages');
const chatForm = document.getElementById('chatForm');
const chatInput = document.getElementById('chatInput');
const btnMic = document.getElementById('btnMic');
const btnToggleVeda = document.getElementById('btnToggleVeda');
const btnToggleIcon = document.getElementById('btnToggleIcon');
const btnToggleText = document.getElementById('btnToggleText');

let isVedaActive = false;
let speechRecognition = null;
let isRecording = false;
let lastAppendedMessage = { text: '', time: 0 };

// ================= 1. Three.js Scene Setup =================
function initThree() {
    scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0a0a0a);
    scene.fog = new THREE.FogExp2(0x0a0a0a, 0.28);

    const aspect = window.innerWidth / window.innerHeight;
    camera = new THREE.PerspectiveCamera(38, aspect, 0.1, 50);
    // Initial portrait framing focusing on upper torso & face
    setCameraFraming(true, false);

    renderer = new THREE.WebGLRenderer({
        canvas: canvas,
        antialias: true,
        alpha: true,
        powerPreference: 'high-performance'
    });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.outputEncoding = THREE.sRGBEncoding;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    // Controls - strictly clamped to torso and above
    controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
    controls.minDistance = 0.40;
    controls.maxDistance = 1.15; // Prevent zooming out to legs/lower model
    controls.maxPolarAngle = Math.PI / 2; // Prevent viewing from underground
    controls.minPolarAngle = Math.PI / 3;
    controls.target.set(0, 1.48, 0.05);

    // Studio Lighting
    setupLighting();

    // Ambient floating particles
    setupParticles();

    // Load Avatar GLB Model (relative path works for both root and /static/ paths)
    loadAvatarModel('avatar.glb');

    // Event Listeners
    window.addEventListener('resize', onWindowResize);
    window.addEventListener('mousemove', onMouseMove);
    canvas.addEventListener('dblclick', () => setCameraFraming(isPortraitView, true));
}

function setupLighting() {
    // 1. Soft Hemisphere Ambient (warm white above, dark grey below)
    const hemiLight = new THREE.HemisphereLight(0xf0f0f0, 0x0a0a0a, 0.8);
    hemiLight.position.set(0, 5, 0);
    scene.add(hemiLight);

    // 2. Key Light (Clean white, slightly warm)
    const keyLight = new THREE.DirectionalLight(0xfff8f0, 1.5);
    keyLight.position.set(1.4, 2.6, 2.2);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.width = 1024;
    keyLight.shadow.mapSize.height = 1024;
    keyLight.shadow.bias = -0.0005;
    scene.add(keyLight);

    // 3. Fill Light (Cool grey-white tone)
    const fillLight = new THREE.DirectionalLight(0xd0d0d8, 0.65);
    fillLight.position.set(-1.8, 2.0, 1.6);
    scene.add(fillLight);

    // 4. Rim / Silhouette Backlight (Bright white glow along shoulders & hair)
    const rimLight = new THREE.DirectionalLight(0xffffff, 1.8);
    rimLight.position.set(0, 2.8, -2.2);
    scene.add(rimLight);

    // 5. Soft Face Fill Accent (Neutral warm white)
    const accentLight = new THREE.PointLight(0xfff5ee, 0.4, 3.5);
    accentLight.position.set(0, 1.5, 0.7);
    scene.add(accentLight);

    // 6. Ground Shadow Disc
    const shadowGeo = new THREE.PlaneGeometry(1.4, 1.4);
    const shadowMat = new THREE.MeshBasicMaterial({
        color: 0x000000,
        transparent: true,
        opacity: 0.35,
        depthWrite: false
    });
    const shadowDisc = new THREE.Mesh(shadowGeo, shadowMat);
    shadowDisc.rotation.x = -Math.PI / 2;
    shadowDisc.position.set(0, 0.005, 0);
    scene.add(shadowDisc);
}

function setupParticles() {
    const particleCount = 75;
    const geometry = new THREE.BufferGeometry();
    const positions = new Float32Array(particleCount * 3);
    const speeds = [];

    for (let i = 0; i < particleCount; i++) {
        positions[i * 3] = (Math.random() - 0.5) * 4.5;
        positions[i * 3 + 1] = Math.random() * 3.0;
        positions[i * 3 + 2] = (Math.random() - 0.5) * 3.5;
        speeds.push(0.001 + Math.random() * 0.002);
    }
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));

    const material = new THREE.PointsMaterial({
        color: 0xffffff,
        size: 0.022,
        transparent: true,
        opacity: 0.25,
        blending: THREE.AdditiveBlending
    });

    const particles = new THREE.Points(geometry, material);
    particles.userData = { speeds: speeds };
    scene.add(particles);
}

// ================= 2. Avatar Loading & Rigging =================
function loadAvatarModel(modelUrl) {
    if (typeof THREE === 'undefined' || !THREE.GLTFLoader) {
        console.warn('[AVATAR] THREE or GLTFLoader still loading, retrying in 300ms...');
        statusLabel.textContent = '3D Engine Loading...';
        setTimeout(() => loadAvatarModel(modelUrl), 300);
        return;
    }
    const loader = new THREE.GLTFLoader();
    loader.load(
        modelUrl,
        (gltf) => {
            avatarModel = gltf.scene;
            avatarModel.position.set(0, 0, 0);
            scene.add(avatarModel);

            // Traverse and locate mesh, morph targets, and bones
            avatarModel.traverse((child) => {
                if (child.isMesh) {
                    avatarMesh = child;
                    child.frustumCulled = false;
                    child.castShadow = true;
                    child.receiveShadow = true;

                    if (child.material) {
                        child.material.roughness = Math.max(0.35, child.material.roughness || 0.4);
                        child.material.envMapIntensity = 1.0;
                    }

                    // Collect EVERY part that has mouth blendshapes (the model is split in 3 parts)
                    if (child.morphTargetDictionary && (MOUTH_SHAPES.some(n => n in child.morphTargetDictionary) || BLINK_SHAPE in child.morphTargetDictionary)) {
                        morphMeshes.push(child);
                    }
                }

                if (child.isBone) {
                    const name = child.name;
                    bones[name] = child;
                    initialBoneRotations[name] = {
                        x: child.rotation.x,
                        y: child.rotation.y,
                        z: child.rotation.z
                    };
                }
            });

            console.log('[AVATAR] Model rigged successfully. Bones count:', Object.keys(bones).length,
                        '| mouth-shape meshes:', morphMeshes.length);
            if (!morphMeshes.length) {
                console.error('[AVATAR] No mouth blendshapes found - /static/avatar.glb must be the lip-sync model (avatar_talking.glb), not the original.');
            }
            updateStatusUI('idle', 'Veda Ready');
        },
        (progress) => {
            if (progress.total > 0) {
                const pct = Math.round((progress.loaded / progress.total) * 100);
                statusLabel.textContent = `Loading Avatar... ${pct}%`;
            }
        },
        (error) => {
            console.error('[AVATAR] Error loading ' + modelUrl + ':', error);
            if (modelUrl !== 'avatar_original.glb' && modelUrl !== '/static/avatar_original.glb') {
                console.log('[AVATAR] Retrying with original model avatar_original.glb...');
                loadAvatarModel('avatar_original.glb');
            } else {
                statusLabel.textContent = 'Model Loading Error';
            }
        }
    );
}

function setCameraFraming(portrait = true, animate = true) {
    isPortraitView = portrait;
    let targetPos, targetLookAt;

    if (portrait) {
        // Natural portrait framing (head, neck, shoulders & upper chest)
        targetPos = new THREE.Vector3(0, 1.48, 1.20);
        targetLookAt = new THREE.Vector3(0, 1.40, 0.05);
    } else {
        // Medium framing (waist and above)
        targetPos = new THREE.Vector3(0, 1.35, 1.80);
        targetLookAt = new THREE.Vector3(0, 1.20, 0.05);
    }

    if (animate && controls) {
        const startPos = camera.position.clone();
        const startLook = controls.target.clone();
        let progress = 0;
        function step() {
            progress += 0.05;
            camera.position.lerpVectors(startPos, targetPos, progress);
            controls.target.lerpVectors(startLook, targetLookAt, progress);
            if (progress < 1.0) requestAnimationFrame(step);
        }
        step();
    } else {
        camera.position.copy(targetPos);
        if (controls) controls.target.copy(targetLookAt);
    }
}

// ================= 3. Web Audio & Real-Time Lip-Sync Engine =================

const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);

/** Spectrum (dB per FFT bin) -> mouth shapes [jaw, wide, round, up]. */
class MouthAnalyzer {
    constructor() {
        this.peak = -40;          // running loudest level (dB); floor of -40 keeps hiss/noise silent
        this.hist = [];           // recent frame levels for syllable contrast
        this.cenMed = 1300;       // adaptive brightness centre (Hz)
        this.cenSpread = 350;
        this.vals = [0, 0, 0, 0];
    }

    process(db, binHz, dt) {
        const n = db.length;
        const bin = (hz) => Math.max(1, Math.round(hz / binHz));
        const band = (a, b) => {
            let s = 0;
            const i1 = Math.min(n, bin(b));
            for (let i = bin(a); i < i1; i++) s += Math.pow(10, db[i] / 10);
            return s;
        };
        const eLo = band(120, 900), eMid = band(900, 2300), eHi = band(2300, 4200), eFr = band(4200, 8000);
        const tot = eLo + eMid + eHi + eFr + 1e-20;
        const lev = 10 * Math.log10(tot);

        this.peak = Math.max(lev, this.peak - 4 * dt, -40);
        const gate = this.peak - 24;
        const level = clamp01((lev - gate) / (this.peak - gate + 1e-6));

        const voiced = eLo / tot;
        const fric = (eFr + 0.5 * eHi) / tot;

        // brightness (spectral centroid): bright = "ee", dark = "oo"; F1 region = how open the vowel is
        let cs = 0, cw = 0, fs = 0, fw = 0;
        const c1 = Math.min(n, bin(3600));
        for (let i = bin(200); i < c1; i++) { const p = Math.pow(10, db[i] / 10); cs += p * i * binHz; cw += p; }
        const m1 = Math.min(n, bin(1100));
        for (let i = bin(250); i < m1; i++) { const p = Math.pow(10, db[i] / 10); fs += p * i * binHz; fw += p; }
        const cen = cs / (cw + 1e-20), f1 = fs / (fw + 1e-20);
        if (level > 0.3) {
            const a = Math.min(1, dt / 1.5);
            this.cenMed += (cen - this.cenMed) * a;
            this.cenSpread += (Math.max(150, Math.abs(cen - this.cenMed) * 1.6) - this.cenSpread) * a;
        }
        const z = (cen - this.cenMed) / this.cenSpread;
        const f1n = clamp01((f1 - 380) / 320);

        // syllable contrast: between the recent valley (consonant) and peak (vowel)
        this.hist.push(lev);
        if (this.hist.length > 14) this.hist.shift();
        let mn = 1e9, mx = -1e9;
        for (const v of this.hist) { if (v < mn) mn = v; if (v > mx) mx = v; }
        const rel = clamp01((lev - mn) / (mx - mn + 4));

        const vo = clamp01(voiced * 1.5);
        const jaw = level * (0.22 + 0.48 * rel + 0.30 * f1n) * (0.45 + 0.55 * vo);
        const wide = clamp01(0.75 * z) * level * (0.4 + 0.6 * vo);
        const rnd = clamp01(-0.85 * z) * level * clamp01(voiced * 1.4);
        const up = clamp01(2.2 * fric - 0.15) * clamp01(level * 1.4);
        const target = [0.95 * jaw, 0.55 * wide, 0.75 * rnd, 0.65 * up];

        // light smoothing: fast attack, slightly slower release
        const tau = [[0.012, 0.035], [0.03, 0.05], [0.03, 0.05], [0.02, 0.04]];
        for (let k = 0; k < 4; k++) {
            const t = target[k] > this.vals[k] ? tau[k][0] : tau[k][1];
            this.vals[k] = clamp01(this.vals[k] + (target[k] - this.vals[k]) * (1 - Math.exp(-dt / t)));
        }
        return this.vals;
    }
}
function initAudio() {
    if (audioCtx) return;
    try {
        const AudioContextClass = window.AudioContext || window.webkitAudioContext;
        audioCtx = new AudioContextClass();
        analyser = audioCtx.createAnalyser();
        analyser.fftSize = 1024;
        analyser.smoothingTimeConstant = 0;     // raw, un-blurred spectrum = no lag
        analyser.minDecibels = -120;
        specData = new Float32Array(analyser.frequencyBinCount);
        mouthAnalyzer = new MouthAnalyzer();

        delayNode = audioCtx.createDelay(0.5);
        delayNode.delayTime.value = LIP_DELAY;

        gainNode = audioCtx.createGain();
        gainNode.gain.value = 1.0;

        // Voice goes to the speakers through a tiny delay, while the analyser listens BEFORE it:
        //   Source -> Analyser            (mouth sees the sound slightly early)
        //   Source -> Delay -> Gain -> Speakers
        delayNode.connect(gainNode);
        gainNode.connect(audioCtx.destination);

        isAudioUnlocked = true;
        console.log('[AUDIO] Web Audio Context initialized.');
    } catch (e) {
        console.error('[AUDIO] Failed to init Web Audio:', e);
    }
}

async function unlockAudio() {
    if (!audioCtx) initAudio();
    if (audioCtx && audioCtx.state === 'suspended') {
        await audioCtx.resume();
    }
    isAudioUnlocked = true;
    if (unlockOverlay) {
        unlockOverlay.classList.add('dismissed');
    }

    // Notify backend that browser web audio is ready
    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ event: 'audio_mode', data: { web_audio: true } }));
    }

    // Activate Veda if not yet active
    if (!isVedaActive) {
        updateVedaToggleButton(true);
        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({
                event: 'toggle_active',
                data: { active: true }
            }));
        }
    }
}

// Handle speech audio sent via WebSocket from Python backend
async function handleSpeakAudio(payload) {
    const { audio_base64, text, duration } = payload;
    if (!audio_base64) return;

    // Queue audio
    audioQueue.push({ base64: audio_base64, text: text, duration: duration || 2.0 });
    if (!isPlayingQueue) {
        playNextInQueue();
    }
}

async function playNextInQueue() {
    if (audioQueue.length === 0) {
        isPlayingQueue = false;
        isSpeaking = false;
        waveBars.classList.remove('active');
        return;
    }

    isPlayingQueue = true;
    isSpeaking = true;
    waveBars.classList.add('active');

    const item = audioQueue.shift();

    if (!audioCtx) initAudio();
    if (audioCtx.state === 'suspended') {
        await audioCtx.resume();
    }

    try {
        // Decode base64 to ArrayBuffer
        const binaryStr = window.atob(item.base64);
        const len = binaryStr.length;
        const bytes = new Uint8Array(len);
        for (let i = 0; i < len; i++) {
            bytes[i] = binaryStr.charCodeAt(i);
        }

        const audioBuffer = await audioCtx.decodeAudioData(bytes.buffer);
        const source = audioCtx.createBufferSource();
        source.buffer = audioBuffer;
        source.connect(analyser);
        source.connect(delayNode);

        source.onended = () => {
            playNextInQueue();
        };

        source.start(0);
    } catch (err) {
        console.warn('[AUDIO] Browser decode failed, using procedural speech cadence fallback:', err);
        // Procedural fallback: animate mouth for the duration
        const fallbackMs = (item.duration || 2.0) * 1000;
        const start = performance.now();
        const interval = setInterval(() => {
            const elapsed = performance.now() - start;
            if (elapsed >= fallbackMs) {
                clearInterval(interval);
                proceduralJaw = null;
                playNextInQueue();
            } else {
                // Natural syllable cadence oscillation (~5.5 syllables per second)
                const cycle = (elapsed / 1000) * 5.5;
                proceduralJaw = Math.max(0, Math.sin(cycle * Math.PI)) * 0.6;
            }
        }, 16);
    }
}

// ================= 4. Frame Animation & Dynamic Life =================
const clock = new THREE.Clock();
const freqData = new Uint8Array(512);   // only for the little wave bars in the UI

function animate() {
    requestAnimationFrame(animate);

    const delta = clock.getDelta();
    const elapsedTime = clock.getElapsedTime();

    if (controls) controls.update();

    // 1. Real-Time Lip Sync (analyses the audio BEFORE it reaches the speakers)
    const dt = Math.min(Math.max(delta, 0.001), 0.1);
    if (proceduralJaw !== null) {
        const j = proceduralJaw;
        const t = [j, 0.2 * j, 0, 0];
        for (let k = 0; k < 4; k++) mouthVals[k] += (t[k] - mouthVals[k]) * 0.35;
    } else if (analyser && mouthAnalyzer) {
        analyser.getFloatFrequencyData(specData);
        mouthVals = mouthAnalyzer.process(specData, audioCtx.sampleRate / analyser.fftSize, dt);
    } else {
        for (let k = 0; k < 4; k++) mouthVals[k] *= 0.8;
    }

    // Wave bars in the status pill
    if (analyser && isSpeaking && waveBars.children.length > 0) {
        analyser.getByteFrequencyData(freqData);
        for (let b = 0; b < waveBars.children.length; b++) {
            const barVal = (freqData[b * 6 + 3] / 255.0) * 16 + 3;
            waveBars.children[b].style.height = `${barVal}px`;
        }
    }

    // Apply the mouth shapes to every part of the model that has them
    for (const m of morphMeshes) {
        for (let k = 0; k < 4; k++) {
            const idx = m.morphTargetDictionary[MOUTH_SHAPES[k]];
            if (idx !== undefined) m.morphTargetInfluences[idx] = mouthVals[k];
        }
    }

    // 2. Natural eye blinking (eyelids are part of avatar.glb, driven by the 'eyeBlink' shape)
    //    close ~70 ms, hold ~30 ms, open ~120 ms; every 2.5-5 s; about 1 in 5 is a quick double blink
    if (!isBlinking && elapsedTime >= nextBlinkTime) {
        isBlinking = true;
        blinkStartTime = elapsedTime;
        const double = Math.random() < 0.2;
        nextBlinkTime = double ? elapsedTime + 0.40 : elapsedTime + 2.5 + Math.random() * 2.5;
    }
    if (isBlinking) {
        const t = elapsedTime - blinkStartTime;
        const ease = (x) => x * x * (3 - 2 * x);
        if (t < 0.07) blinkVal = ease(t / 0.07);
        else if (t < 0.10) blinkVal = 1;
        else if (t < 0.22) blinkVal = 1 - ease((t - 0.10) / 0.12);
        else { blinkVal = 0; isBlinking = false; }
    }
    for (const m of morphMeshes) {
        const bi = m.morphTargetDictionary[BLINK_SHAPE];
        if (bi !== undefined) m.morphTargetInfluences[bi] = blinkVal;
    }

    // 3. Natural Breathing & Organic Life Dynamics
    const breathRate = 1.4;
    const breathCycle = Math.sin(elapsedTime * breathRate);

    // Spine breathing expansion
    const spine = bones['mixamorig:Spine2'] || bones['mixamorig:Spine1'];
    if (spine && initialBoneRotations[spine.name]) {
        spine.rotation.x = initialBoneRotations[spine.name].x + breathCycle * 0.014;
    }

    // Head subtle micro-movements & mouse parallax
    const head = bones['mixamorig:Head'];
    if (head && initialBoneRotations['mixamorig:Head']) {
        const init = initialBoneRotations['mixamorig:Head'];
        
        // Target head orientation based on interaction state
        let stateOffsetX = 0;
        let stateOffsetY = 0;
        let stateOffsetZ = 0;

        if (currentState === 'listening') {
            // Curious attentive head tilt forward
            stateOffsetX = 0.035;
            stateOffsetZ = 0.03;
        } else if (currentState === 'active') {
            // Thoughtful upward tilt
            stateOffsetX = -0.025;
            stateOffsetY = 0.02;
        } else if (isSpeaking) {
            // Conversational subtle head nod matching speech energy
            stateOffsetX = Math.sin(elapsedTime * 6.0) * (0.015 + mouthVals[0] * 0.025);
            stateOffsetZ = Math.cos(elapsedTime * 3.0) * 0.01;
        }

        // Mouse Parallax Gaze
        targetHeadRotY = init.y + (mouseX * 0.15) + stateOffsetY;
        targetHeadRotX = init.x + (mouseY * 0.08) + stateOffsetX + breathCycle * 0.006;
        const targetHeadRotZ = init.z + stateOffsetZ;

        head.rotation.y += (targetHeadRotY - head.rotation.y) * 0.06;
        head.rotation.x += (targetHeadRotX - head.rotation.x) * 0.06;
        head.rotation.z += (targetHeadRotZ - head.rotation.z) * 0.06;
    }

    // Ambient floating particles motion
    const particles = scene.children.find(c => c.isPoints);
    if (particles && particles.geometry) {
        const posAttr = particles.geometry.attributes.position;
        const speeds = particles.userData.speeds;
        for (let i = 0; i < posAttr.count; i++) {
            let y = posAttr.getY(i) + speeds[i];
            if (y > 3.0) y = 0.0;
            posAttr.setY(i, y);
        }
        posAttr.needsUpdate = true;
    }

    renderer.render(scene, camera);
}

// ================= 5. Event Handling & State Machine =================
function updateStatusUI(state, text) {
    currentState = state;
    
    // Ambient Glow color
    ambientGlow.className = `ambient-glow state-${state}`;

    // Status pill text & ring color
    if (text) statusLabel.textContent = text;

    if (state === 'speaking') {
        stateDot.style.background = '#ffffff';
        stateDot.style.boxShadow = '0 0 12px rgba(255,255,255,0.6)';
        indicatorRing.style.background = '#ffffff';
        indicatorRing.style.boxShadow = '0 0 12px rgba(255,255,255,0.6)';
        waveBars.classList.add('active');
    } else if (state === 'listening') {
        stateDot.style.background = '#c8c8c8';
        stateDot.style.boxShadow = '0 0 12px rgba(200,200,200,0.5)';
        indicatorRing.style.background = '#c8c8c8';
        indicatorRing.style.boxShadow = '0 0 12px rgba(200,200,200,0.5)';
        waveBars.classList.remove('active');
    } else if (state === 'active') {
        // Thinking
        stateDot.style.background = '#d4d4d4';
        stateDot.style.boxShadow = '0 0 12px rgba(212,212,212,0.5)';
        indicatorRing.style.background = '#d4d4d4';
        indicatorRing.style.boxShadow = '0 0 12px rgba(212,212,212,0.5)';
        waveBars.classList.remove('active');
    } else {
        // Idle
        stateDot.style.background = '#e0e0e0';
        stateDot.style.boxShadow = '0 0 8px rgba(224,224,224,0.4)';
        indicatorRing.style.background = '#b0b0b0';
        indicatorRing.style.boxShadow = '0 0 8px rgba(176,176,176,0.4)';
        waveBars.classList.remove('active');
    }
}

function onMouseMove(e) {
    mouseX = (e.clientX / window.innerWidth) * 2 - 1;
    mouseY = -(e.clientY / window.innerHeight) * 2 + 1;
}

function onWindowResize() {
    if (!camera || !renderer) return;
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
}

// ================= 6. WebSocket Communication =================
let ws = null;
function initWebSocket() {
    const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    ws = new WebSocket(`${protocol}//${location.host}/ws`);

    ws.onopen = () => {
        console.log('[WS] Connected to Veda Agent backend.');
        // Notify backend that browser audio is active
        ws.send(JSON.stringify({ event: 'audio_mode', data: { web_audio: true } }));
        updateStatusUI('idle', 'Veda Ready');
    };

    ws.onclose = () => {
        console.log('[WS] Disconnected. Reconnecting in 2s...');
        setTimeout(initWebSocket, 2000);
    };

    ws.onmessage = (event) => {
        try {
            const msg = JSON.parse(event.data);
            handleIncomingEvent(msg);
        } catch (e) {
            console.error('[WS] Failed to parse message:', e);
        }
    };
}

function appendMessage(sender, text) {
    if (!text || !text.trim() || !chatMessages) return;
    const bubble = document.createElement('div');
    bubble.className = `chat-bubble ${sender}`;

    const meta = document.createElement('span');
    meta.className = 'bubble-meta';
    meta.textContent = sender === 'agent' ? 'Veda (AI Guide)' : 'You';

    const p = document.createElement('p');
    p.textContent = text;

    bubble.appendChild(meta);
    bubble.appendChild(p);

    chatMessages.appendChild(bubble);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function updateVedaToggleButton(active) {
    isVedaActive = Boolean(active);
    if (!btnToggleVeda) return;
    if (isVedaActive) {
        btnToggleVeda.classList.remove('paused');
        btnToggleVeda.classList.add('running');
        if (btnToggleIcon) btnToggleIcon.textContent = '⏹';
        if (btnToggleText) btnToggleText.textContent = 'Stop Veda';
        btnToggleVeda.title = "Veda is Active (Watching Camera & Greeting Visitors). Click to Pause.";
    } else {
        btnToggleVeda.classList.remove('running');
        btnToggleVeda.classList.add('paused');
        if (btnToggleIcon) btnToggleIcon.textContent = '▶';
        if (btnToggleText) btnToggleText.textContent = 'Start Veda';
        btnToggleVeda.title = "Veda is Paused. Click to Start watching camera and interacting.";
    }
}

function sendUserPrompt(text) {
    if (!text || !text.trim()) return;
    text = text.trim();

    if (!audioCtx) initAudio();
    if (audioCtx && audioCtx.state === 'suspended') {
        audioCtx.resume();
    }

    lastAppendedMessage = { text: text, time: Date.now() };
    appendMessage('user', text);
    updateStatusUI('active', 'Veda Thinking...');

    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({
            event: "user_text",
            text: text
        }));
    }
}

function handleIncomingEvent(msg) {
    switch (msg.event) {
        case 'state_change':
            updateStatusUI(msg.data.state, msg.data.text);
            break;
        case 'speak_audio':
            handleSpeakAudio(msg.data);
            break;
        case 'user_message':
            if (msg.data && msg.data.text && (msg.data.text !== lastAppendedMessage.text || Date.now() - lastAppendedMessage.time > 1500)) {
                lastAppendedMessage = { text: msg.data.text, time: Date.now() };
                appendMessage('user', msg.data.text);
            }
            updateStatusUI('listening', 'Listening...');
            break;
        case 'ai_response':
            if (msg.data && msg.data.text) {
                appendMessage('agent', msg.data.text);
            }
            break;
        case 'face_detected':
            if (msg.data.known) {
                updateStatusUI('active', `Welcome, ${msg.data.name}`);
            } else {
                updateStatusUI('active', 'Welcome Visitor');
            }
            break;
        case 'veda_status':
            updateVedaToggleButton(Boolean(msg.data.active));
            break;
    }
}

// ================= 7. Speech Recognition (Mic Input) =================
function initSpeechRecognition() {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
        if (btnMic) btnMic.style.display = 'none';
        return;
    }

    speechRecognition = new SpeechRec();
    speechRecognition.continuous = false;
    speechRecognition.interimResults = false;
    speechRecognition.lang = 'en-US';

    speechRecognition.onstart = () => {
        isRecording = true;
        if (btnMic) {
            btnMic.classList.add('recording');
            btnMic.title = "Listening... Click to stop";
        }
        updateStatusUI('listening', 'Listening to microphone...');
    };

    speechRecognition.onresult = (event) => {
        const transcript = event.results[0][0].transcript;
        if (transcript && transcript.trim()) {
            sendUserPrompt(transcript);
        }
    };

    speechRecognition.onerror = (e) => {
        console.warn("[SpeechRec] Error:", e);
        isRecording = false;
        if (btnMic) btnMic.classList.remove('recording');
    };

    speechRecognition.onend = () => {
        isRecording = false;
        if (btnMic) {
            btnMic.classList.remove('recording');
            btnMic.title = "Voice Input (Microphone)";
        }
    };
}

// ================= 8. UI Button Controls & Event Setup =================
unlockOverlay.addEventListener('click', unlockAudio);

viewToggleBtn.addEventListener('click', () => {
    setCameraFraming(!isPortraitView, true);
});

if (chatToggleBtn && chatDrawer) {
    chatToggleBtn.addEventListener('click', () => {
        const isClosed = chatDrawer.classList.toggle('hidden');
        chatToggleBtn.classList.toggle('active', !isClosed);
    });
}

if (chatCloseBtn && chatDrawer) {
    chatCloseBtn.addEventListener('click', () => {
        chatDrawer.classList.add('hidden');
        if (chatToggleBtn) chatToggleBtn.classList.remove('active');
    });
}

cameraToggleBtn.addEventListener('click', () => {
    const isHidden = pipCamera.classList.toggle('hidden');
    cameraToggleBtn.classList.toggle('active', !isHidden);
    const pipFeed = document.getElementById('pipCameraFeed');
    if (pipFeed) {
        if (!isHidden) {
            pipFeed.src = '/video_feed?t=' + Date.now();
        } else {
            pipFeed.src = '';
        }
    }
});

const pipCloseBtn = document.getElementById('pipCloseBtn');
if (pipCloseBtn) {
    pipCloseBtn.addEventListener('click', () => {
        pipCamera.classList.add('hidden');
        cameraToggleBtn.classList.remove('active');
        const pipFeed = document.getElementById('pipCameraFeed');
        if (pipFeed) pipFeed.src = '';
    });
}

audioToggleBtn.addEventListener('click', () => {
    if (!audioCtx) initAudio();
    if (gainNode) {
        if (gainNode.gain.value > 0) {
            gainNode.gain.value = 0;
            audioToggleBtn.classList.remove('active');
            audioToggleBtn.title = 'Audio Muted';
            if (ws) ws.send(JSON.stringify({ event: 'audio_mode', data: { web_audio: false } }));
        } else {
            gainNode.gain.value = 1.0;
            audioToggleBtn.classList.add('active');
            audioToggleBtn.title = 'Audio Enabled';
            if (ws) ws.send(JSON.stringify({ event: 'audio_mode', data: { web_audio: true } }));
        }
    }
});

if (btnToggleVeda) {
    btnToggleVeda.addEventListener('click', () => {
        if (!audioCtx) initAudio();
        const nextState = !isVedaActive;
        updateVedaToggleButton(nextState);
        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({
                event: "toggle_active",
                data: { active: nextState }
            }));
        } else {
            fetch('/api/toggle-active', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ active: nextState })
            }).catch(err => console.warn('[Toggle Veda API error]', err));
        }
    });
}

// Global user interaction unlock for browser audio
function unlockAudioPlayback() {
    if (audioCtx && audioCtx.state === 'suspended') {
        audioCtx.resume();
    }
}
window.addEventListener('click', unlockAudioPlayback);
window.addEventListener('keydown', unlockAudioPlayback);
window.addEventListener('touchstart', unlockAudioPlayback);

// Auto-start
window.addEventListener('DOMContentLoaded', () => {
    initThree();
    animate();
    initWebSocket();
    initSpeechRecognition();

    // Chat Form Submission
    if (chatForm && chatInput) {
        chatForm.addEventListener('submit', (e) => {
            e.preventDefault();
            const text = chatInput.value.trim();
            if (!text) return;
            chatInput.value = '';
            sendUserPrompt(text);
        });
    }

    // Mic Button Toggle
    if (btnMic) {
        btnMic.addEventListener('click', () => {
            if (!speechRecognition) {
                alert("Speech recognition is not supported in this browser. Please use Chrome, Edge, or Safari.");
                return;
            }
            if (isRecording) {
                speechRecognition.stop();
            } else {
                speechRecognition.start();
            }
        });
    }

    // Quick Suggestion Chips
    document.querySelectorAll('.chat-chip').forEach(chip => {
        chip.addEventListener('click', () => {
            const text = chip.getAttribute('data-text') || chip.textContent;
            sendUserPrompt(text);
        });
    });

    // Status Pill quick trigger
    if (statusPill) {
        statusPill.addEventListener('click', () => {
            sendUserPrompt("Namaste! Welcome to our Human-Technology Interaction Lab at Plaksha University.");
        });
    }
});
