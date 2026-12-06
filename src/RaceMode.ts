
import { ReadonlyVec3, mat4, vec3, vec4 } from 'gl-matrix';
import { Camera, CameraController, CameraUpdateResult } from './Camera.js';
import { getDebugOverlayCanvas2D } from './DebugJunk.js';
import InputManager from './InputManager.js';
import { MathConstants, Vec3UnitY, clamp } from './MathHelpers.js';

// Race Mode: an arcade driving camera controller that works on any level.
//
// noclip has no generic collision data shared between games, so the car drives on a
// flat "ground plane" that starts just below the camera. Q/E nudge the plane up and
// down so the car can be lined up with the road surface of whatever level is loaded.
// The car, gates and HUD are drawn on the 2D overlay canvas so no per-game render
// changes are needed.

const enum RacePhase { Countdown, Racing, Finished }
const enum ChaseView { Near, Far, Bumper }

interface Gate {
    pos: vec3;
    tangent: vec3;
    right: vec3;
}

interface Face {
    pts: [number, number][];
    depth: number;
    fill: string;
}

const LAP_COUNT = 3;
const GATE_COUNT = 10;
const COUNTDOWN_SECONDS = 3;
const CAR_LENGTH_METERS = 4.5;
const NEAR_W = 0.01;

const COLOR_BODY = [232, 59, 46];
const COLOR_BODY_DARK = [150, 32, 26];
const COLOR_GLASS = [34, 42, 54];
const COLOR_TIRE = [24, 24, 26];
const COLOR_HEADLIGHT = [255, 244, 214];
const COLOR_TAILLIGHT = [255, 40, 40];
const COLOR_ACCENT = [255, 210, 63];
const COLOR_WHITE = [245, 245, 245];
const COLOR_BLACK = [20, 20, 22];

const HUD_PANEL = 'rgba(16, 18, 22, 0.72)';
const HUD_TEXT = 'rgb(245, 245, 245)';
const HUD_MUTED = 'rgba(245, 245, 245, 0.62)';
const HUD_ACCENT = 'rgb(255, 210, 63)';
const HUD_FONT_SANS = 'system-ui, "Segoe UI", Roboto, sans-serif';
const HUD_FONT_MONO = 'ui-monospace, "SF Mono", Menlo, Consolas, monospace';

const LIGHT_DIR = vec3.normalize(vec3.create(), [0.4, 0.85, 0.3]);

const scratchVec4 = vec4.create();
const scratchVec3a = vec3.create();
const scratchVec3b = vec3.create();
const scratchVec3c = vec3.create();
const scratchVec3d = vec3.create();

function formatTime(seconds: number): string {
    if (!Number.isFinite(seconds) || seconds < 0)
        seconds = 0;
    const m = Math.floor(seconds / 60);
    const s = seconds - m * 60;
    const sStr = s.toFixed(2).padStart(5, '0');
    return `${m}:${sStr}`;
}

function rgb(c: number[], shade: number = 1, alpha: number = 1): string {
    const r = Math.round(clamp(c[0] * shade, 0, 255));
    const g = Math.round(clamp(c[1] * shade, 0, 255));
    const b = Math.round(clamp(c[2] * shade, 0, 255));
    return alpha >= 1 ? `rgb(${r}, ${g}, ${b})` : `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function headingFromDir(dir: ReadonlyVec3): number {
    return Math.atan2(-dir[0], -dir[2]);
}

function forwardFromHeading(out: vec3, heading: number): vec3 {
    return vec3.set(out, -Math.sin(heading), 0, -Math.cos(heading));
}

function rightFromHeading(out: vec3, heading: number): vec3 {
    return vec3.set(out, Math.cos(heading), 0, -Math.sin(heading));
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number): void {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
}

export class RaceCameraController implements CameraController {
    public camera: Camera;
    public forceUpdate: boolean = false;

    private keyMoveSpeed = 60;
    private sceneMoveSpeedMult = 1;

    private initialized = false;
    private carPos = vec3.create();
    private prevCarPos = vec3.create();
    private carVel = vec3.create();
    private heading = 0;
    private steer = 0;
    private groundY = 0;
    private isBraking = false;
    private isBoosting = false;

    private camEye = vec3.create();
    private camTarget = vec3.create();
    private snapCamera = true;
    private orbitYaw = 0;
    private view = ChaseView.Near;

    private gates: Gate[] = [];
    private courseLength = 1;
    private nextGate = 0;
    private lap = 1;
    private phase = RacePhase.Countdown;
    private phaseStart = 0;
    private lapStart = 0;
    private raceStart = 0;
    private finishTime = 0;
    private lastLap: number | null = null;
    private bestLap: number | null = null;
    private elapsed = 0;

    private flashText: string | null = null;
    private flashUntil = 0;
    private showHints = true;
    private wasMoving = false;

    private get carLength(): number {
        return Math.max(this.keyMoveSpeed * this.sceneMoveSpeedMult * 4, 1e-3);
    }

    private get topSpeed(): number {
        return this.carLength * 15;
    }

    public cameraUpdateForced(): void {
        this.initialized = false;
    }

    public setSceneMoveSpeedMult(v: number): void {
        this.sceneMoveSpeedMult = v;
    }

    public getKeyMoveSpeed(): number {
        return this.keyMoveSpeed;
    }

    public setKeyMoveSpeed(speed: number): void {
        this.keyMoveSpeed = Math.max(speed, 1);
    }

    private initFromCamera(): void {
        const wm = this.camera.worldMatrix;
        const L = this.carLength;

        const camPos = vec3.set(scratchVec3a, wm[12], wm[13], wm[14]);
        const camFwd = vec3.set(scratchVec3b, -wm[8], 0, -wm[10]);
        if (vec3.squaredLength(camFwd) < 1e-8)
            vec3.set(camFwd, 0, 0, -1);
        vec3.normalize(camFwd, camFwd);

        this.heading = headingFromDir(camFwd);
        this.groundY = camPos[1] - L * 0.5;
        vec3.scaleAndAdd(this.carPos, camPos, camFwd, L * 2.0);
        this.carPos[1] = this.groundY;
        vec3.copy(this.prevCarPos, this.carPos);
        vec3.zero(this.carVel);
        this.steer = 0;
        this.orbitYaw = 0;
        this.snapCamera = true;
        this.initialized = true;

        this.startRace();
    }

    private startRace(): void {
        const L = this.carLength;
        const f = forwardFromHeading(scratchVec3a, this.heading);
        const r = rightFromHeading(scratchVec3b, this.heading);

        // The start/finish line sits a little ahead of the car.
        const start = vec3.scaleAndAdd(vec3.create(), this.carPos, f, L * 1.5);
        start[1] = this.groundY;

        const radius = L * 22;
        const center = vec3.scaleAndAdd(vec3.create(), start, r, radius);
        const u = vec3.negate(vec3.create(), r);
        const v = vec3.clone(f);

        // A closed loop with a randomized wobble. Both wobble terms are zero at t=0 and t=2pi,
        // so the loop always closes back on the start line.
        const a2 = (Math.random() * 0.5 - 0.25);
        const a3 = (Math.random() * 0.3 - 0.15);
        const pointAt = (out: vec3, t: number): vec3 => {
            const rad = radius * (1 + a2 * Math.sin(2 * t) + a3 * Math.sin(3 * t));
            vec3.copy(out, center);
            vec3.scaleAndAdd(out, out, u, rad * Math.cos(t));
            vec3.scaleAndAdd(out, out, v, rad * Math.sin(t));
            out[1] = this.groundY;
            return out;
        };

        this.gates = [];
        for (let i = 1; i <= GATE_COUNT; i++) {
            const t = (i / GATE_COUNT) * MathConstants.TAU;
            const pos = pointAt(vec3.create(), t);
            const ahead = pointAt(scratchVec3c, t + 0.01);
            const behind = pointAt(scratchVec3d, t - 0.01);
            const tangent = vec3.sub(vec3.create(), ahead, behind);
            tangent[1] = 0;
            vec3.normalize(tangent, tangent);
            const right = vec3.cross(vec3.create(), tangent, Vec3UnitY);
            vec3.normalize(right, right);
            this.gates.push({ pos, tangent, right });
        }

        this.courseLength = L;
        this.nextGate = 0;
        this.lap = 1;
        this.lastLap = null;
        this.phase = RacePhase.Countdown;
        this.phaseStart = this.elapsed;
        vec3.zero(this.carVel);
        this.flashText = null;
    }

    private respawn(): void {
        const gate = this.nextGate === 0 ? this.gates[GATE_COUNT - 1] : this.gates[this.nextGate - 1];
        if (gate === undefined)
            return;
        const L = this.carLength;
        vec3.scaleAndAdd(this.carPos, gate.pos, gate.tangent, L * 0.6);
        this.carPos[1] = this.groundY;
        vec3.copy(this.prevCarPos, this.carPos);
        vec3.zero(this.carVel);
        this.heading = headingFromDir(gate.tangent);
        this.steer = 0;
        this.snapCamera = true;
    }

    private flash(text: string, seconds: number = 1.4): void {
        this.flashText = text;
        this.flashUntil = this.elapsed + seconds;
    }

    private updateRaceState(): void {
        if (this.phase === RacePhase.Countdown) {
            if (this.elapsed - this.phaseStart >= COUNTDOWN_SECONDS) {
                this.phase = RacePhase.Racing;
                this.raceStart = this.elapsed;
                this.lapStart = this.elapsed;
                this.flash('GO!', 0.9);
            }
            return;
        }

        if (this.phase !== RacePhase.Racing)
            return;

        const gate = this.gates[this.nextGate];
        const halfWidth = this.courseLength * 2.6;
        const prev = vec3.sub(scratchVec3a, this.prevCarPos, gate.pos);
        const cur = vec3.sub(scratchVec3b, this.carPos, gate.pos);
        const prevD = vec3.dot(prev, gate.tangent);
        const curD = vec3.dot(cur, gate.tangent);
        const lateral = Math.abs(vec3.dot(cur, gate.right));

        if (!(prevD < 0 && curD >= 0 && lateral <= halfWidth))
            return;

        if (this.nextGate < GATE_COUNT - 1) {
            this.nextGate++;
            return;
        }

        const lapTime = this.elapsed - this.lapStart;
        const isBest = this.bestLap === null || lapTime < this.bestLap;
        this.lastLap = lapTime;
        if (isBest)
            this.bestLap = lapTime;

        if (this.lap >= LAP_COUNT) {
            this.phase = RacePhase.Finished;
            this.finishTime = this.elapsed - this.raceStart;
            this.flashText = null;
            return;
        }

        this.lap++;
        this.lapStart = this.elapsed;
        this.nextGate = 0;
        if (isBest)
            this.flash('NEW BEST LAP');
        else
            this.flash(this.lap === LAP_COUNT ? 'FINAL LAP' : `LAP ${this.lap}`);
    }

    private updatePhysics(inputManager: InputManager, t: number): void {
        const L = this.carLength;
        const canDrive = this.phase !== RacePhase.Countdown;

        const throttle = canDrive && (inputManager.isKeyDown('KeyW') || inputManager.isKeyDown('ArrowUp'));
        const brake = canDrive && (inputManager.isKeyDown('KeyS') || inputManager.isKeyDown('ArrowDown'));
        const handbrake = canDrive && inputManager.isKeyDown('Space');
        const boost = canDrive && (inputManager.isKeyDown('ShiftLeft') || inputManager.isKeyDown('ShiftRight'));
        let steerInput = 0;
        if (inputManager.isKeyDown('KeyA') || inputManager.isKeyDown('ArrowLeft'))
            steerInput += 1;
        if (inputManager.isKeyDown('KeyD') || inputManager.isKeyDown('ArrowRight'))
            steerInput -= 1;

        this.isBraking = brake || handbrake;
        this.isBoosting = boost && throttle;
        this.steer += (steerInput - this.steer) * Math.min(1, 10 * t);

        const top = this.topSpeed;
        const maxForward = top * (this.isBoosting ? 1.5 : 1);
        const accel = (top / 2.5) * (this.isBoosting ? 1.4 : 1);
        const brakeDecel = top * 1.6;
        const coastDecel = top * 0.35;
        const reverseMax = top * 0.3;

        // Rotate the car first; the existing world-space velocity then becomes partly
        // sideways in the new frame, which is what produces slides and drifts.
        let fwd = vec3.dot(this.carVel, forwardFromHeading(scratchVec3a, this.heading));
        const speedFactor = clamp(Math.abs(fwd) / (top * 0.2), 0, 1);
        const highSpeedDamp = 1 - 0.35 * clamp(Math.abs(fwd) / top, 0, 1);
        const yawRate = this.steer * 2.3 * speedFactor * highSpeedDamp * Math.sign(fwd || 1) * (handbrake ? 1.6 : 1);
        this.heading += yawRate * t;

        const f = forwardFromHeading(scratchVec3a, this.heading);
        const r = rightFromHeading(scratchVec3b, this.heading);
        fwd = vec3.dot(this.carVel, f);
        let lat = vec3.dot(this.carVel, r);

        if (throttle) {
            if (fwd < maxForward)
                fwd = Math.min(fwd + accel * t, maxForward);
            else
                fwd = Math.max(fwd - coastDecel * t, maxForward);
        } else if (brake) {
            if (fwd > top * 0.02)
                fwd = Math.max(fwd - brakeDecel * t, 0);
            else
                fwd = Math.max(fwd - accel * 0.6 * t, -reverseMax);
        } else {
            fwd -= Math.sign(fwd) * Math.min(Math.abs(fwd), coastDecel * t);
        }

        if (handbrake)
            fwd -= Math.sign(fwd) * Math.min(Math.abs(fwd), coastDecel * 1.5 * t);

        const grip = handbrake ? 1.1 : 7.0;
        lat *= Math.exp(-grip * t);

        if (!canDrive) {
            fwd = 0;
            lat = 0;
        }

        vec3.scale(this.carVel, f, fwd);
        vec3.scaleAndAdd(this.carVel, this.carVel, r, lat);

        vec3.copy(this.prevCarPos, this.carPos);
        vec3.scaleAndAdd(this.carPos, this.carPos, this.carVel, t);

        // Ground height adjustment, so the car can be lined up with the level's floor.
        const groundRate = L * 1.2 * (boost ? 3 : 1);
        if (inputManager.isKeyDown('KeyE') || inputManager.isKeyDown('PageUp'))
            this.groundY += groundRate * t;
        if (inputManager.isKeyDown('KeyQ') || inputManager.isKeyDown('PageDown'))
            this.groundY -= groundRate * t;
        this.carPos[1] = this.groundY;
        this.prevCarPos[1] = this.groundY;
    }

    private updateCamera(inputManager: InputManager, t: number): void {
        const L = this.carLength;

        if (inputManager.isDragging()) {
            const invertXMult = inputManager.invertX ? -1 : 1;
            this.orbitYaw -= inputManager.getMouseDeltaX() / 300 * invertXMult;
        } else {
            this.orbitYaw *= Math.exp(-3 * t);
        }

        const f = forwardFromHeading(scratchVec3a, this.heading);
        const eye = scratchVec3c;
        const target = scratchVec3d;

        if (this.view === ChaseView.Bumper) {
            vec3.scaleAndAdd(eye, this.carPos, f, L * 0.05);
            eye[1] += L * 0.42;
            const look = forwardFromHeading(scratchVec3b, this.heading + this.orbitYaw);
            vec3.scaleAndAdd(target, eye, look, L * 10);
            target[1] -= L * 0.25;
            vec3.copy(this.camEye, eye);
            vec3.copy(this.camTarget, target);
        } else {
            const far = this.view === ChaseView.Far;
            const dist = L * (far ? 4.6 : 2.6);
            const height = L * (far ? 1.8 : 0.85);
            const orbitDir = forwardFromHeading(scratchVec3b, this.heading + this.orbitYaw);
            vec3.scaleAndAdd(eye, this.carPos, orbitDir, -dist);
            eye[1] += height;
            vec3.scaleAndAdd(target, this.carPos, f, L * 0.8);
            target[1] += L * 0.35;

            if (this.snapCamera) {
                vec3.copy(this.camEye, eye);
                vec3.copy(this.camTarget, target);
            } else {
                const k = 1 - Math.exp(-8 * t);
                vec3.lerp(this.camEye, this.camEye, eye, k);
                vec3.lerp(this.camTarget, this.camTarget, target, 1 - Math.exp(-14 * t));
            }
        }

        this.snapCamera = false;

        mat4.targetTo(this.camera.worldMatrix, this.camEye, this.camTarget, Vec3UnitY);
        this.camera.isOrthographic = false;
        this.camera.worldMatrixUpdated();
    }

    public update(inputManager: InputManager, dt: number): CameraUpdateResult {
        const t = clamp(dt / 1000, 0, 1 / 20);
        this.elapsed += t;

        if (!this.initialized)
            this.initFromCamera();

        if (inputManager.isKeyDownEventTriggered('Enter'))
            this.startRace();
        if (inputManager.isKeyDownEventTriggered('KeyR'))
            this.respawn();
        if (inputManager.isKeyDownEventTriggered('KeyC')) {
            this.view = (this.view + 1) % 3;
            this.snapCamera = true;
        }
        if (inputManager.isKeyDownEventTriggered('KeyH'))
            this.showHints = !this.showHints;

        this.updatePhysics(inputManager, t);
        this.updateRaceState();
        this.updateCamera(inputManager, t);
        this.draw();

        this.forceUpdate = false;

        const isMoving = vec3.squaredLength(this.carVel) > (this.topSpeed * 0.001) ** 2;
        const becameStill = this.wasMoving && !isMoving;
        this.wasMoving = isMoving;
        return becameStill ? CameraUpdateResult.ImportantChange : CameraUpdateResult.Changed;
    }

    // ---- Drawing ----

    private canvasW = 1;
    private canvasH = 1;

    private project(out: [number, number], p: ReadonlyVec3): number {
        vec4.set(scratchVec4, p[0], p[1], p[2], 1.0);
        vec4.transformMat4(scratchVec4, scratchVec4, this.camera.clipFromWorldMatrix);
        const w = scratchVec4[3];
        if (w < NEAR_W)
            return -1;
        out[0] = (scratchVec4[0] / w * 0.5 + 0.5) * this.canvasW;
        out[1] = (0.5 - scratchVec4[1] / w * 0.5) * this.canvasH;
        return w;
    }

    private pushBox(faces: Face[], origin: ReadonlyVec3, ax: ReadonlyVec3, ay: ReadonlyVec3, az: ReadonlyVec3, cx: number, cy: number, cz: number, hx: number, hy: number, hz: number, color: number[], alpha: number = 1, emissive: boolean = false): void {
        const corners: vec3[] = [];
        for (let i = 0; i < 8; i++) {
            const sx = (i & 1) ? 1 : -1, sy = (i & 2) ? 1 : -1, sz = (i & 4) ? 1 : -1;
            const c = vec3.clone(origin);
            vec3.scaleAndAdd(c, c, ax, cx + sx * hx);
            vec3.scaleAndAdd(c, c, ay, cy + sy * hy);
            vec3.scaleAndAdd(c, c, az, cz + sz * hz);
            corners.push(c);
        }

        // Each face: corner indices (counter-clockwise seen from outside) + outward normal axis.
        const quads: [number[], ReadonlyVec3, number][] = [
            [[1, 3, 7, 5], ax, 1], [[0, 4, 6, 2], ax, -1],
            [[2, 6, 7, 3], ay, 1], [[0, 1, 5, 4], ay, -1],
            [[4, 5, 7, 6], az, 1], [[0, 2, 3, 1], az, -1],
        ];

        const eye = this.camEye;
        const normal = scratchVec3a;
        const toEye = scratchVec3b;
        for (const [idx, axis, sign] of quads) {
            vec3.scale(normal, axis, sign);
            const center = vec3.create();
            for (const i of idx)
                vec3.add(center, center, corners[i]);
            vec3.scale(center, center, 0.25);
            vec3.sub(toEye, eye, center);
            if (vec3.dot(normal, toEye) <= 0)
                continue;

            const pts: [number, number][] = [];
            let depth = 0, ok = true;
            for (const i of idx) {
                const s: [number, number] = [0, 0];
                const w = this.project(s, corners[i]);
                if (w < 0) { ok = false; break; }
                depth += w;
                pts.push(s);
            }
            if (!ok)
                continue;

            const shade = emissive ? 1 : 0.5 + 0.5 * Math.max(0, vec3.dot(normal, LIGHT_DIR));
            faces.push({ pts, depth: depth / 4, fill: rgb(color, shade, alpha) });
        }
    }

    private pushCar(faces: Face[]): void {
        const L = this.carLength;
        const f = forwardFromHeading(vec3.create(), this.heading);
        const r = rightFromHeading(vec3.create(), this.heading);
        const up = Vec3UnitY;
        const o = this.carPos;

        // Body
        this.pushBox(faces, o, r, up, f, 0, L * 0.17, 0, L * 0.22, L * 0.07, L * 0.5, COLOR_BODY);
        this.pushBox(faces, o, r, up, f, 0, L * 0.25, L * 0.3, L * 0.2, L * 0.015, L * 0.16, COLOR_BODY_DARK);
        // Cabin
        this.pushBox(faces, o, r, up, f, 0, L * 0.31, -L * 0.06, L * 0.18, L * 0.07, L * 0.21, COLOR_GLASS);
        this.pushBox(faces, o, r, up, f, 0, L * 0.385, -L * 0.08, L * 0.16, L * 0.008, L * 0.16, COLOR_BODY);
        // Spoiler
        this.pushBox(faces, o, r, up, f, 0, L * 0.35, -L * 0.46, L * 0.23, L * 0.012, L * 0.05, COLOR_BODY_DARK);
        this.pushBox(faces, o, r, up, f, L * 0.13, L * 0.29, -L * 0.46, L * 0.012, L * 0.05, L * 0.02, COLOR_BODY_DARK);
        this.pushBox(faces, o, r, up, f, -L * 0.13, L * 0.29, -L * 0.46, L * 0.012, L * 0.05, L * 0.02, COLOR_BODY_DARK);
        // Lights
        this.pushBox(faces, o, r, up, f, L * 0.14, L * 0.18, L * 0.5, L * 0.05, L * 0.025, L * 0.006, COLOR_HEADLIGHT, 1, true);
        this.pushBox(faces, o, r, up, f, -L * 0.14, L * 0.18, L * 0.5, L * 0.05, L * 0.025, L * 0.006, COLOR_HEADLIGHT, 1, true);
        const tail = this.isBraking ? COLOR_TAILLIGHT : COLOR_BODY_DARK;
        this.pushBox(faces, o, r, up, f, L * 0.15, L * 0.19, -L * 0.5, L * 0.05, L * 0.02, L * 0.006, tail, 1, this.isBraking);
        this.pushBox(faces, o, r, up, f, -L * 0.15, L * 0.19, -L * 0.5, L * 0.05, L * 0.02, L * 0.006, tail, 1, this.isBraking);

        // Wheels; the front pair turns with the steering input.
        const steerAngle = this.steer * 0.45;
        const fr = rightFromHeading(vec3.create(), this.heading + steerAngle);
        const ff = forwardFromHeading(vec3.create(), this.heading + steerAngle);
        for (const side of [-1, 1]) {
            for (const end of [-1, 1]) {
                const center = vec3.clone(o);
                vec3.scaleAndAdd(center, center, r, side * L * 0.23);
                vec3.scaleAndAdd(center, center, f, end * L * 0.32);
                const wr = end > 0 ? fr : r;
                const wf = end > 0 ? ff : f;
                this.pushBox(faces, center, wr, up, wf, 0, L * 0.09, 0, L * 0.045, L * 0.09, L * 0.09, COLOR_TIRE);
            }
        }
    }

    private pushGate(faces: Face[], gate: Gate, index: number): void {
        const L = this.courseLength;
        const isNext = this.phase !== RacePhase.Finished && index === this.nextGate;
        const isFinish = index === GATE_COUNT - 1;
        const halfWidth = L * 2.6;
        const pylonH = L * 1.1;
        const alpha = isNext ? 1 : 0.45;
        const pylonColor = isNext ? COLOR_ACCENT : COLOR_WHITE;
        const origin = vec3.set(scratchVec3c, gate.pos[0], this.groundY, gate.pos[2]);
        const o = vec3.clone(origin);

        this.pushBox(faces, o, gate.right, Vec3UnitY, gate.tangent, halfWidth, pylonH, 0, L * 0.1, pylonH, L * 0.1, pylonColor, alpha);
        this.pushBox(faces, o, gate.right, Vec3UnitY, gate.tangent, -halfWidth, pylonH, 0, L * 0.1, pylonH, L * 0.1, pylonColor, alpha);

        const segments = isFinish ? 10 : 1;
        const segHalf = halfWidth / segments;
        for (let i = 0; i < segments; i++) {
            const cx = -halfWidth + segHalf * (2 * i + 1);
            const color = isFinish ? ((i & 1) ? COLOR_BLACK : COLOR_WHITE) : pylonColor;
            this.pushBox(faces, o, gate.right, Vec3UnitY, gate.tangent, cx, pylonH * 2 - L * 0.12, 0, segHalf, L * 0.12, L * 0.03, color, alpha);
        }
    }

    private drawGroundQuad(ctx: CanvasRenderingContext2D, center: ReadonlyVec3, ax: ReadonlyVec3, az: ReadonlyVec3, hx: number, hz: number, fill: string): void {
        const pts: [number, number][] = [];
        const corner = vec3.create();
        for (const [sx, sz] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
            vec3.copy(corner, center);
            vec3.scaleAndAdd(corner, corner, ax, sx * hx);
            vec3.scaleAndAdd(corner, corner, az, sz * hz);
            const s: [number, number] = [0, 0];
            if (this.project(s, corner) < 0)
                return;
            pts.push(s);
        }
        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        for (let i = 1; i < pts.length; i++)
            ctx.lineTo(pts[i][0], pts[i][1]);
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();
    }

    private drawRacingLine(ctx: CanvasRenderingContext2D): void {
        if (this.gates.length === 0)
            return;

        const dpr = window.devicePixelRatio;
        const a = vec3.create(), b = vec3.create(), p = vec3.create();
        const s: [number, number] = [0, 0];
        const stepsPerSegment = 16;

        ctx.save();
        ctx.lineWidth = 3 * dpr;
        ctx.lineCap = 'round';
        ctx.setLineDash([10 * dpr, 14 * dpr]);
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.35)';
        ctx.beginPath();
        for (let g = 0; g < GATE_COUNT; g++) {
            const from = this.gates[(g + GATE_COUNT - 1) % GATE_COUNT].pos;
            const to = this.gates[g].pos;
            vec3.set(a, from[0], this.groundY, from[2]);
            vec3.set(b, to[0], this.groundY, to[2]);
            let penDown = false;
            for (let i = 0; i <= stepsPerSegment; i++) {
                vec3.lerp(p, a, b, i / stepsPerSegment);
                if (this.project(s, p) < 0) {
                    penDown = false;
                    continue;
                }
                if (penDown)
                    ctx.lineTo(s[0], s[1]);
                else
                    ctx.moveTo(s[0], s[1]);
                penDown = true;
            }
        }
        ctx.stroke();
        ctx.restore();
    }

    private draw(): void {
        const ctx = getDebugOverlayCanvas2D();
        this.canvasW = ctx.canvas.width;
        this.canvasH = ctx.canvas.height;

        this.drawRacingLine(ctx);

        const L = this.carLength;
        const f = forwardFromHeading(vec3.create(), this.heading);
        const r = rightFromHeading(vec3.create(), this.heading);
        if (this.view !== ChaseView.Bumper)
            this.drawGroundQuad(ctx, this.carPos, r, f, L * 0.29, L * 0.56, 'rgba(0, 0, 0, 0.38)');

        const faces: Face[] = [];
        for (let i = 0; i < this.gates.length; i++)
            this.pushGate(faces, this.gates[i], i);
        if (this.view !== ChaseView.Bumper)
            this.pushCar(faces);

        faces.sort((x, y) => y.depth - x.depth);
        for (const face of faces) {
            ctx.beginPath();
            ctx.moveTo(face.pts[0][0], face.pts[0][1]);
            for (let i = 1; i < face.pts.length; i++)
                ctx.lineTo(face.pts[i][0], face.pts[i][1]);
            ctx.closePath();
            ctx.fillStyle = face.fill;
            ctx.fill();
        }

        this.drawHUD(ctx);
    }

    private drawHUD(ctx: CanvasRenderingContext2D): void {
        const dpr = window.devicePixelRatio;
        const W = this.canvasW, H = this.canvasH;
        const pad = 16 * dpr;
        const L = this.carLength;

        ctx.save();
        ctx.textBaseline = 'alphabetic';

        // Lap and timing panel (top-left).
        {
            const x = pad, y = pad + 48 * dpr, w = 230 * dpr, h = 104 * dpr;
            roundRect(ctx, x, y, w, h, 10 * dpr);
            ctx.fillStyle = HUD_PANEL;
            ctx.fill();

            const lapShown = Math.min(this.lap, LAP_COUNT);
            ctx.textAlign = 'left';
            ctx.fillStyle = HUD_MUTED;
            ctx.font = `600 ${11 * dpr}px ${HUD_FONT_SANS}`;
            ctx.fillText('LAP', x + 16 * dpr, y + 24 * dpr);
            ctx.fillStyle = HUD_TEXT;
            ctx.font = `700 ${18 * dpr}px ${HUD_FONT_SANS}`;
            ctx.fillText(`${lapShown}/${LAP_COUNT}`, x + 46 * dpr, y + 25 * dpr);

            let raceTime = 0;
            if (this.phase === RacePhase.Racing)
                raceTime = this.elapsed - this.lapStart;
            else if (this.phase === RacePhase.Finished)
                raceTime = this.finishTime;
            ctx.font = `700 ${30 * dpr}px ${HUD_FONT_MONO}`;
            ctx.fillText(formatTime(raceTime), x + 16 * dpr, y + 62 * dpr);

            ctx.font = `500 ${12 * dpr}px ${HUD_FONT_MONO}`;
            ctx.fillStyle = HUD_MUTED;
            const last = this.lastLap !== null ? formatTime(this.lastLap) : '-:--.--';
            const best = this.bestLap !== null ? formatTime(this.bestLap) : '-:--.--';
            ctx.fillText(`LAST ${last}`, x + 16 * dpr, y + 88 * dpr);
            ctx.fillStyle = HUD_ACCENT;
            ctx.fillText(`BEST ${best}`, x + 122 * dpr, y + 88 * dpr);
        }

        // Next gate compass (top-center).
        if (this.phase !== RacePhase.Finished && this.gates.length > 0) {
            const gate = this.gates[this.nextGate];
            const toGate = vec3.sub(scratchVec3a, gate.pos, this.carPos);
            toGate[1] = 0;
            const dist = vec3.length(toGate);
            const angle = headingFromDir(toGate) - this.heading;
            const meters = dist / L * CAR_LENGTH_METERS;

            const cx = W / 2, cy = pad + 76 * dpr, w = 180 * dpr, h = 64 * dpr;
            roundRect(ctx, cx - w / 2, cy - h / 2, w, h, 10 * dpr);
            ctx.fillStyle = HUD_PANEL;
            ctx.fill();

            ctx.save();
            ctx.translate(cx - 52 * dpr, cy);
            ctx.rotate(-angle);
            ctx.beginPath();
            ctx.moveTo(0, -18 * dpr);
            ctx.lineTo(12 * dpr, 12 * dpr);
            ctx.lineTo(0, 5 * dpr);
            ctx.lineTo(-12 * dpr, 12 * dpr);
            ctx.closePath();
            ctx.fillStyle = HUD_ACCENT;
            ctx.fill();
            ctx.restore();

            ctx.textAlign = 'left';
            ctx.fillStyle = HUD_MUTED;
            ctx.font = `600 ${11 * dpr}px ${HUD_FONT_SANS}`;
            const label = this.nextGate === GATE_COUNT - 1 ? 'FINISH LINE' : `GATE ${this.nextGate + 1}/${GATE_COUNT - 1}`;
            ctx.fillText(label, cx - 26 * dpr, cy - 6 * dpr);
            ctx.fillStyle = HUD_TEXT;
            ctx.font = `700 ${18 * dpr}px ${HUD_FONT_MONO}`;
            ctx.fillText(`${Math.round(meters)} m`, cx - 26 * dpr, cy + 16 * dpr);
        }

        // Speedometer (bottom-right).
        {
            const speed = vec3.length(this.carVel);
            const kmh = speed / L * CAR_LENGTH_METERS * 3.6;
            const w = 170 * dpr, h = 84 * dpr;
            const x = W - pad - w, y = H - pad - h;
            roundRect(ctx, x, y, w, h, 10 * dpr);
            ctx.fillStyle = HUD_PANEL;
            ctx.fill();

            ctx.textAlign = 'right';
            ctx.fillStyle = HUD_TEXT;
            ctx.font = `700 ${40 * dpr}px ${HUD_FONT_MONO}`;
            ctx.fillText(`${Math.round(kmh)}`, x + w - 64 * dpr, y + 54 * dpr);
            ctx.textAlign = 'left';
            ctx.fillStyle = HUD_MUTED;
            ctx.font = `600 ${12 * dpr}px ${HUD_FONT_SANS}`;
            ctx.fillText('KM/H', x + w - 56 * dpr, y + 54 * dpr);

            const barX = x + 16 * dpr, barY = y + h - 18 * dpr, barW = w - 32 * dpr, barH = 4 * dpr;
            ctx.fillStyle = 'rgba(255, 255, 255, 0.15)';
            ctx.fillRect(barX, barY, barW, barH);
            ctx.fillStyle = this.isBoosting ? HUD_ACCENT : HUD_TEXT;
            ctx.fillRect(barX, barY, barW * clamp(speed / (this.topSpeed * 1.5), 0, 1), barH);
        }

        // Controls hint (bottom-left).
        if (this.showHints) {
            const lines = [
                'W / S  throttle, brake',
                'A / D  steer      SPACE  drift',
                'SHIFT  boost      Q / E  ground height',
                'R  respawn   C  camera   ENTER  restart',
                'H  hide help   Exit: Viewer Settings > WASD',
            ];
            const lineH = 18 * dpr;
            const w = 330 * dpr, h = lines.length * lineH + 20 * dpr;
            const x = pad, y = H - pad - h;
            roundRect(ctx, x, y, w, h, 10 * dpr);
            ctx.fillStyle = HUD_PANEL;
            ctx.fill();
            ctx.textAlign = 'left';
            ctx.fillStyle = HUD_MUTED;
            ctx.font = `500 ${12 * dpr}px ${HUD_FONT_MONO}`;
            for (let i = 0; i < lines.length; i++)
                ctx.fillText(lines[i], x + 14 * dpr, y + 24 * dpr + i * lineH);
        }

        // Countdown, flash messages, and results (center).
        const drawBigText = (text: string, color: string, size: number) => {
            ctx.textAlign = 'center';
            ctx.font = `800 ${size * dpr}px ${HUD_FONT_SANS}`;
            ctx.lineWidth = 6 * dpr;
            ctx.strokeStyle = 'rgba(0, 0, 0, 0.6)';
            ctx.strokeText(text, W / 2, H * 0.4);
            ctx.fillStyle = color;
            ctx.fillText(text, W / 2, H * 0.4);
        };

        if (this.phase === RacePhase.Countdown) {
            const remaining = COUNTDOWN_SECONDS - (this.elapsed - this.phaseStart);
            drawBigText(`${Math.max(1, Math.ceil(remaining))}`, HUD_TEXT, 96);
        } else if (this.phase === RacePhase.Finished) {
            const w = 320 * dpr, h = 170 * dpr;
            const x = W / 2 - w / 2, y = H * 0.4 - h / 2;
            roundRect(ctx, x, y, w, h, 14 * dpr);
            ctx.fillStyle = HUD_PANEL;
            ctx.fill();
            ctx.textAlign = 'center';
            ctx.fillStyle = HUD_ACCENT;
            ctx.font = `800 ${30 * dpr}px ${HUD_FONT_SANS}`;
            ctx.fillText('FINISH', W / 2, y + 46 * dpr);
            ctx.fillStyle = HUD_TEXT;
            ctx.font = `700 ${26 * dpr}px ${HUD_FONT_MONO}`;
            ctx.fillText(formatTime(this.finishTime), W / 2, y + 86 * dpr);
            ctx.fillStyle = HUD_MUTED;
            ctx.font = `500 ${13 * dpr}px ${HUD_FONT_MONO}`;
            ctx.fillText(`BEST LAP ${this.bestLap !== null ? formatTime(this.bestLap) : '-:--.--'}`, W / 2, y + 116 * dpr);
            ctx.font = `600 ${13 * dpr}px ${HUD_FONT_SANS}`;
            ctx.fillText('Press ENTER to race again', W / 2, y + 146 * dpr);
        } else if (this.flashText !== null && this.elapsed < this.flashUntil) {
            drawBigText(this.flashText, this.flashText === 'GO!' ? HUD_ACCENT : HUD_TEXT, this.flashText === 'GO!' ? 96 : 56);
        }

        ctx.restore();
    }
}
