// --- Three.js Preview Integration ---
let THREE_CTX = null; // { scene, camera, renderer, controls, currentObject }
let AUTO_ROTATE = false;
let LAST_BLOB_URL = null;
let LAST_FILENAME = null;
let LAST_RAW_BLOB = null;

async function ensureThree() {
    const statusEl = document.getElementById('status');
    function setStatus(msg) { if (statusEl) statusEl.textContent = msg; }
    if (window.THREE && window.THREE.OrbitControls && window.THREE.GLTFLoader) return;
    const ver = '0.152.2';
    const cdnBases = [
        'https://unpkg.com',
        'https://cdn.jsdelivr.net/npm',
        'https://cdnjs.cloudflare.com/ajax/libs'
    ];
    async function tryLoad(pathVariants) {
        for (const variant of pathVariants) {
            try {
                setStatus('Loading viewer: ' + variant.split('/').slice(0, 3).join('/'));
                await new Promise((res, rej) => {
                    const s = document.createElement('script'); s.src = variant; s.onload = res; s.onerror = () => rej(new Error('Failed ' + variant)); document.head.appendChild(s);
                });
                return true;
            } catch (_) { /* continue */ }
        }
        return false;
    }
    function buildCandidates(rel) {
        return cdnBases.map(base => {
            if (base.includes('cdnjs')) {
                // cdnjs path pattern: /ajax/libs/three.js/<ver>/<file>
                return `${base}/three.js/${ver}/${rel.replace('examples/js/', 'examples/js/')}`;
            }
            return `${base}/three@${ver}/${rel}`;
        });
    }
    // Core
    if (!window.THREE) {
        const ok = await tryLoad(buildCandidates('build/three.min.js'));
        if (!ok) throw new Error('Failed to load three core');
    }
    // GLTFLoader (legacy examples)
    if (!window.THREE.GLTFLoader) {
        const ok = await tryLoad(buildCandidates('examples/js/loaders/GLTFLoader.js'));
        if (!ok) {
            // Try module-based import fallback
            try {
                setStatus('Loading viewer modules (fallback)');
                let THREE_MOD, GLTFLoader;
                try {
                    THREE_MOD = await import(`https://unpkg.com/three@${ver}/build/three.module.js`);
                    ({ GLTFLoader } = await import(`https://unpkg.com/three@${ver}/examples/jsm/loaders/GLTFLoader.js`));
                } catch (primaryErr) {
                    // esm.sh fallback to avoid bare specifier issues in some environments
                    try {
                        THREE_MOD = await import(`https://esm.sh/three@${ver}`);
                        ({ GLTFLoader } = await import(`https://esm.sh/three@${ver}/examples/jsm/loaders/GLTFLoader.js`));
                    } catch (esmErr) {
                        console.error('Both unpkg and esm.sh module imports failed for GLTFLoader');
                        throw primaryErr;
                    }
                }
                // Avoid overwriting module namespace (read-only props). Instead extend or create lightweight facade.
                if (!window.THREE) {
                    window.THREE = {};
                }
                // Copy only safe enumerable properties (skip getters that might be read-only)
                for (const k of Object.keys(THREE_MOD)) {
                    try {
                        if (window.THREE[k] === undefined) {
                            window.THREE[k] = THREE_MOD[k];
                        }
                    } catch (_) { /* skip read-only */ }
                }
                window.THREE.GLTFLoader = GLTFLoader;
            } catch (e) {
                setStatus('Failed loading GLTFLoader');
                throw e;
            }
        }
    }
    // OrbitControls
    if (!window.THREE.OrbitControls) {
        const ok = await tryLoad(buildCandidates('examples/js/controls/OrbitControls.js'));
        if (!ok) {
            try {
                setStatus('Loading orbit modules (fallback)');
                let OrbitControls;
                try {
                    ({ OrbitControls } = await import(`https://unpkg.com/three@${ver}/examples/jsm/controls/OrbitControls.js`));
                } catch (primaryErr) {
                    try {
                        ({ OrbitControls } = await import(`https://esm.sh/three@${ver}/examples/jsm/controls/OrbitControls.js`));
                    } catch (esmErr) {
                        console.error('Both unpkg and esm.sh module imports failed for OrbitControls');
                        throw primaryErr;
                    }
                }
                window.THREE.OrbitControls = OrbitControls;
            } catch (e) {
                setStatus('Failed loading OrbitControls');
                throw e;
            }
        }
    }
    setStatus('Viewer ready');
}

function initViewer() {
    if (THREE_CTX) return THREE_CTX;
    const canvas = document.getElementById('viewerCanvas');
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    renderer.setPixelRatio(window.devicePixelRatio || 1);
    const width = canvas.clientWidth || 600;
    const height = canvas.clientHeight || 400;
    renderer.setSize(width, height, false);
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x1e1e1e);
    const camera = new THREE.PerspectiveCamera(60, width / height, 0.01, 1000);
    camera.position.set(1.5, 1.2, 1.5);
    const hemi = new THREE.HemisphereLight(0xffffff, 0x444444, 1.0);
    hemi.position.set(0, 1, 0);
    scene.add(hemi);
    const dir = new THREE.DirectionalLight(0xffffff, 0.8);
    dir.position.set(3, 5, 2);
    scene.add(dir);
    const grid = new THREE.GridHelper(10, 20, 0x444444, 0x222222);
    scene.add(grid);
    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.enablePan = true;
    controls.enableZoom = true;
    controls.autoRotate = AUTO_ROTATE;
    controls.autoRotateSpeed = 1.5;
    function animate() {
        requestAnimationFrame(animate);
        controls.update();
        renderer.render(scene, camera);
    }
    animate();
    // Double click to frame current object
    renderer.domElement.addEventListener('dblclick', () => {
        if (!THREE_CTX || !THREE_CTX.currentObject) return;
        const box = new THREE.Box3().setFromObject(THREE_CTX.currentObject);
        const size = new THREE.Vector3(); box.getSize(size);
        const center = new THREE.Vector3(); box.getCenter(center);
        const maxDim = Math.max(size.x, size.y, size.z) || 1;
        const camDist = maxDim * 2.2;
        THREE_CTX.camera.position.set(center.x + camDist, center.y + camDist * 0.8, center.z + camDist);
        THREE_CTX.camera.lookAt(center);
        THREE_CTX.controls.target.copy(center);
    });
    THREE_CTX = { scene, camera, renderer, controls, currentObject: null };
    window.addEventListener('resize', () => {
        const w = canvas.clientWidth;
        const h = canvas.clientHeight;
        if (w && h) {
            renderer.setSize(w, h, false);
            camera.aspect = w / h;
            camera.updateProjectionMatrix();
        }
    });
    return THREE_CTX;
}

function clearPreview() {
    if (!THREE_CTX) return;
    if (THREE_CTX.currentObject) {
        THREE_CTX.scene.remove(THREE_CTX.currentObject);
        THREE_CTX.currentObject.traverse?.(o => { if (o.isMesh) { o.geometry.dispose(); if (o.material?.dispose) o.material.dispose(); } });
        THREE_CTX.currentObject = null;
    }
}

async function loadGLTFBlob(blob) {
    await ensureThree();
    initViewer();
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => {
            const arrayBuffer = reader.result;
            const loader = new THREE.GLTFLoader();
            loader.parse(arrayBuffer, '', gltf => {
                clearPreview();
                const root = gltf.scene || gltf.scenes[0];
                // Centering: compute bounding box
                const box = new THREE.Box3().setFromObject(root);
                const size = new THREE.Vector3(); box.getSize(size);
                const center = new THREE.Vector3(); box.getCenter(center);
                root.position.sub(center);
                THREE_CTX.scene.add(root);
                THREE_CTX.currentObject = root;
                // Adjust camera distance
                const maxDim = Math.max(size.x, size.y, size.z) || 1;
                const camDist = maxDim * 2.2;
                THREE_CTX.camera.position.set(camDist, camDist * 0.8, camDist);
                THREE_CTX.camera.lookAt(0, 0, 0);
                THREE_CTX.controls.target.set(0, 0, 0);
                resolve();
            }, error => reject(error));
        };
        reader.onerror = reject;
        reader.readAsArrayBuffer(blob);
    });
}

function enableDownload() {
    const dlBtn = document.getElementById('downloadBtn');
    dlBtn.disabled = false;
    const hint = document.getElementById('controlsHint');
    if (hint) hint.hidden = false;
}

function resetUI() {
    clearPreview();
    const section = document.getElementById('viewerSection');
    section.hidden = true;
    const dlBtn = document.getElementById('downloadBtn');
    dlBtn.disabled = true;
    const note = document.getElementById('assetNote');
    note.textContent = '';
    const statusEl = document.getElementById('status');
    statusEl.textContent = '';
    if (LAST_BLOB_URL) { URL.revokeObjectURL(LAST_BLOB_URL); LAST_BLOB_URL = null; }
    LAST_FILENAME = null; LAST_RAW_BLOB = null;
    const hint = document.getElementById('controlsHint');
    if (hint) hint.hidden = true;
}

async function submitForm(ev) {
    ev.preventDefault();
    resetUI();
    const form = ev.target;
    const fd = new FormData(form);
    const btn = document.getElementById('submitBtn');
    btn.disabled = true; btn.textContent = 'Generating...';
    const statusEl = document.getElementById('status');
    statusEl.textContent = '';
    try {
        const resp = await fetch('/generate', { method: 'POST', body: fd });
        if (!resp.ok) {
            const ct = resp.headers.get('content-type') || '';
            if (ct.includes('application/json')) {
                const j = await resp.json();
                throw new Error(j.error || ('HTTP ' + resp.status));
            }
            throw new Error('HTTP ' + resp.status);
        }
        const dispo = resp.headers.get('content-disposition') || '';
        let filename = 'model.gltf';
        const m = dispo.match(/filename=([^;]+)/i);
        if (m) { filename = m[1].replace(/\"/g, '').trim(); }
        const blob = await resp.blob();
        LAST_RAW_BLOB = blob;
        LAST_FILENAME = filename;
        const section = document.getElementById('viewerSection');
        section.hidden = false;
        const assetNote = document.getElementById('assetNote');
        if (filename.endsWith('.zip')) {
            assetNote.textContent = 'Archive contains multiple files (cannot preview). You can download directly.';
            enableDownload();
            statusEl.textContent = 'Ready to download ' + filename;
            return;
        }
        if (!(filename.endsWith('.gltf') || filename.endsWith('.glb'))) {
            assetNote.textContent = 'Preview only supports GLTF/GLB currently.';
            enableDownload();
            statusEl.textContent = 'Ready to download ' + filename;
            return;
        }
        // Preview GLTF/GLB
        await loadGLTFBlob(blob);
        enableDownload();
        statusEl.textContent = 'Preview ready. You can download the model.';
    } catch (err) {
        statusEl.innerHTML = '<span class="error">' + err.message + '</span>';
    } finally {
        btn.disabled = false; btn.textContent = 'Generate';
    }
}

function performDownload() {
    if (!LAST_RAW_BLOB || !LAST_FILENAME) return;
    const url = URL.createObjectURL(LAST_RAW_BLOB);
    LAST_BLOB_URL = url;
    const a = document.createElement('a');
    a.href = url; a.download = LAST_FILENAME; document.body.appendChild(a); a.click(); a.remove();
    // We keep object URL until reset so user can re-download if needed; revoke on reset.
    const statusEl = document.getElementById('status');
    statusEl.textContent = 'Downloaded ' + LAST_FILENAME;
}

document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('generateForm');
    form.addEventListener('submit', submitForm);
    document.getElementById('downloadBtn').addEventListener('click', performDownload);
    document.getElementById('resetBtn').addEventListener('click', resetUI);
    const autoBtn = document.getElementById('autoRotateBtn');
    autoBtn.addEventListener('click', () => {
        AUTO_ROTATE = !AUTO_ROTATE;
        autoBtn.textContent = 'Auto-Rotate: ' + (AUTO_ROTATE ? 'On' : 'Off');
        if (THREE_CTX && THREE_CTX.controls) {
            THREE_CTX.controls.autoRotate = AUTO_ROTATE;
        }
    });
});
