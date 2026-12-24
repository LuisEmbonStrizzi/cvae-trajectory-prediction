"use client";

/**
 * Playground · CVAE-TCN in the roundabout
 *
 * A SYNTHETIC vehicle (procedural path — the rounD license forbids redistributing real
 * trajectories) drives through the roundabout. At every window the trained CVAE-TCN
 * checkpoint proposes 20 futures of 4 s; the whole story is animated here: the fan opens,
 * evidence prunes the hypotheses that don't match what is observed, the fan refreshes more
 * committed, and once the spread collapses the trajectory is LOCKED and the car follows it
 * out. No backend: predictions are precomputed by demo/generate_data.py (public/data).
 *
 * Data-contract timing: `camino` points (consecutive windows, STRIDE=5 at 5 Hz) are 1.0 s
 * apart; the 20 inner points of each prediction, 0.2 s apart. Here ft is measured in
 * window units (= seconds).
 */

import { useCallback, useEffect, useRef, useState } from "react";

// ---------- tipos de los JSON exportados ----------
type XY = [number, number];
interface Rotonda {
  centro: XY;
  radio: number;
  bounds: [number, number, number, number];
  bg: XY[];
  tracks: { id: string; clase: string; T: number }[];
}
interface Track {
  id: string;
  clase: string;
  dt_camino: number; // 1.0 s entre ventanas
  dt_pred: number; //   0.2 s entre puntos de una predicción
  camino: [number, number, number][];
  extra: XY[]; //       extensión del camino, YA espaciada como las ventanas (1.0 s)
  preds: number[][][][]; // [T][K=20][20][2] en mundo; preds[w][k][j] es t_w + 0.2·(j+1)
}

// ---------- parámetros de la animación ----------
const PRED_DT = 0.2; //     s entre puntos de predicción
const REFRESH_S = 4.0; //   s entre abanicos nuevos (= el horizonte de la predicción)
const TAU0 = 0.35; //       tolerancia inicial del descarte (m)
const TAU_S = 0.55; //      crecimiento de la tolerancia por segundo observado
const LOCK_RESTANTE = 3.5; // s restantes de predicción: dispara el ABANICO FINAL (el que decide)
const DIMS: Record<string, [number, number]> = { auto: [4.6, 2.0], camion: [10.2, 2.6], van: [5.8, 2.2] };
const NOMBRES: Record<string, string> = { auto: "Car", camion: "Truck", van: "Van" };

interface Muestra {
  pts: XY[];
  viva: boolean;
  err: number;
  alpha: number;
  delay: number; // stagger del draw-in, relativo al nacimiento del abanico (s)
  reveal: number; // 0..1
}
interface Fantasma {
  pts: XY[];
  desde: number;
  alpha: number;
}
interface Corrida {
  track: Track;
  P: XY[]; //     camino + extra (1 punto por segundo)
  TH: number[];
  T: number; //   nº de ventanas CON predicción (= track.camino.length)
  ft: number; //  tiempo en unidades de ventana (= s), clampado al final
  fanIdx: number; // ventana en la que nació el abanico vigente
  muestras: Muestra[];
  fantasmas: Fantasma[];
  lock: { pts: XY[]; t0: number } | null;
  finFan: boolean; // el abanico vigente es el ÚLTIMO (llega hasta la salida)
  lockEdad: number;
  fin: boolean;
  resumen: { fde: number } | null;
}

interface Hud {
  fase: "vacio" | "cargando" | "corriendo" | "fin" | "error";
  clase: string;
  estado: string;
  vivas: number;
  spread: number;
  t: number;
  vel: number;
  fde: number | null;
}

const angLerp = (a: number, b: number, u: number) => {
  let d = b - a;
  while (d > Math.PI) d -= 2 * Math.PI;
  while (d < -Math.PI) d += 2 * Math.PI;
  return a + d * u;
};

export default function Playground() {
  const lienzoRef = useRef<HTMLCanvasElement>(null);
  const fondoRef = useRef<HTMLCanvasElement | null>(null);
  const rotondaRef = useRef<Rotonda | null>(null);
  const corridaRef = useRef<Corrida | null>(null);
  const velRef = useRef(1);
  const vistosRef = useRef<Set<string>>(new Set());
  const tokenRef = useRef(0);
  const mapaRef = useRef({ esc: 1, ox: 0, oy: 0, ymax: 0, dpr: 1 });

  const [hud, setHud] = useState<Hud>({ fase: "vacio", clase: "", estado: "", vivas: 0, spread: 0, t: 0, vel: 0, fde: null });
  const [vel, setVel] = useState(1);
  const [verFantasmas, setVerFantasmas] = useState(true);
  const fantasmasRef = useRef(true);
  const [listo, setListo] = useState(false);

  // ---------- proyección mundo → canvas ----------
  const proyectar = useCallback((p: XY): XY => {
    const m = mapaRef.current;
    return [m.ox + p[0] * m.esc, m.oy + (m.ymax - p[1]) * m.esc];
  }, []);

  const ajustarMapa = useCallback(() => {
    const cv = lienzoRef.current, rot = rotondaRef.current;
    if (!cv || !rot) return;
    const dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth, H = cv.clientHeight;
    cv.width = W * dpr;
    cv.height = H * dpr;
    const [x0, y0, x1, y1] = rot.bounds;
    const esc = Math.min(W / (x1 - x0), H / (y1 - y0)) * 0.93;
    mapaRef.current = {
      esc,
      ox: (W - (x1 - x0) * esc) / 2 - x0 * esc,
      oy: (H - (y1 - y0) * esc) / 2,
      ymax: y1,
      dpr,
    };
    // fondo pre-renderizado: la nube de tráfico dibuja la rotonda
    const off = document.createElement("canvas");
    off.width = W * dpr;
    off.height = H * dpr;
    const c = off.getContext("2d")!;
    c.scale(dpr, dpr);
    c.fillStyle = "#070b11";
    c.fillRect(0, 0, W, H);
    c.fillStyle = "rgba(78, 105, 141, 0.30)";
    for (const p of rot.bg) {
      const [x, y] = proyectar(p);
      c.fillRect(x - 0.7, y - 0.7, 1.4, 1.4);
    }
    const [cx, cy] = proyectar(rot.centro);
    c.strokeStyle = "rgba(125, 155, 190, 0.18)";
    c.setLineDash([6, 8]);
    c.lineWidth = 1.2;
    c.beginPath();
    c.arc(cx, cy, rot.radio * esc, 0, Math.PI * 2);
    c.stroke();
    fondoRef.current = off;
  }, [proyectar]);

  // ---------- carga inicial ----------
  useEffect(() => {
    fetch("data/rotonda.json")
      .then((r) => {
        if (!r.ok) throw new Error(`rotonda.json → HTTP ${r.status}`);
        return r.json();
      })
      .then((rot: Rotonda) => {
        rotondaRef.current = rot;
        ajustarMapa();
        setListo(true);
      })
      .catch((e) => {
        console.error("Failed to load demo data:", e);
        setHud((h) => ({ ...h, fase: "error", estado: "MISSING DATA (run demo/generate_data.py)" }));
      });
    const obs = new ResizeObserver(() => ajustarMapa());
    if (lienzoRef.current) obs.observe(lienzoRef.current);
    return () => obs.disconnect();
  }, [ajustarMapa]);

  // ---------- generar vehículo ----------
  const generar = useCallback(async () => {
    const rot = rotondaRef.current;
    if (!rot || !rot.tracks.length) return;
    const token = ++tokenRef.current;
    corridaRef.current = null;
    setHud({ fase: "cargando", clase: "", estado: "", vivas: 0, spread: 0, t: 0, vel: 0, fde: null });
    let pool = rot.tracks.filter((t) => !vistosRef.current.has(t.id));
    if (!pool.length) {
      vistosRef.current.clear();
      pool = rot.tracks;
    }
    const elegido = pool[Math.floor(Math.random() * pool.length)];
    vistosRef.current.add(elegido.id);
    let track: Track;
    try {
      const r = await fetch(`data/tracks/${elegido.id}.json`);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      track = await r.json();
    } catch (e) {
      console.error("Failed to load track:", e);
      if (token === tokenRef.current)
        setHud({ fase: "error", clase: "", estado: "FAILED TO LOAD VEHICLE", vivas: 0, spread: 0, t: 0, vel: 0, fde: null });
      return;
    }
    if (token !== tokenRef.current) return; // llegó tarde: hay otra corrida

    const P: XY[] = track.camino.map((p) => [p[0], p[1]]);
    const TH: number[] = track.camino.map((p) => p[2]);
    for (const q of track.extra) {
      const prev = P[P.length - 1];
      P.push(q);
      TH.push(Math.atan2(q[1] - prev[1], q[0] - prev[0]));
    }
    corridaRef.current = {
      track,
      P,
      TH,
      T: track.camino.length,
      ft: 0,
      fanIdx: 0,
      muestras: nuevoAbanico(track, 0),
      fantasmas: [],
      lock: null,
      finFan: false,
      lockEdad: 0,
      fin: false,
      resumen: null,
    };
    setHud({ fase: "corriendo", clase: track.clase, estado: "GENERATING HYPOTHESES", vivas: 20, spread: 0, t: 0, vel: 0, fde: null });
  }, []);

  // ---------- lógica ----------
  function nuevoAbanico(track: Track, idx: number): Muestra[] {
    return track.preds[idx].map((pts, k) => ({
      pts: pts as XY[],
      viva: true,
      err: 0,
      alpha: 0,
      delay: k * 0.03,
      reveal: 0,
    }));
  }

  // Catmull-Rom uniforme: sigue la CURVA real entre waypoints de 1 s (la lineal cortaba
  // las curvas del anillo en cuerdas: los camiones se veian derrapar y la poda comparaba
  // contra la cuerda, matando hipotesis de mas en las curvas)
  function pInterp(P: XY[], u: number): XY {
    const n = P.length;
    const i = Math.max(0, Math.min(Math.floor(u), n - 2));
    const t = Math.max(0, Math.min(1, u - i));
    const p0 = P[Math.max(0, i - 1)], p1 = P[i], p2 = P[i + 1], p3 = P[Math.min(n - 1, i + 2)];
    const t2 = t * t, t3 = t2 * t;
    const f = (a: number, b: number, c: number, d: number) =>
      0.5 * (2 * b + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t2 + (-a + 3 * b - 3 * c + d) * t3);
    return [f(p0[0], p1[0], p2[0], p3[0]), f(p0[1], p1[1], p2[1], p3[1])];
  }

  /** rumbo por la tangente de la curva; si esta casi detenido, cae al theta grabado */
  function rumbo(P: XY[], TH: number[], u: number): number {
    const a = pInterp(P, Math.max(0, u - 0.15)), b = pInterp(P, Math.min(P.length - 1, u + 0.15));
    const dx = b[0] - a[0], dy = b[1] - a[1];
    if (Math.hypot(dx, dy) > 0.12) return Math.atan2(dy, dx);
    const i = Math.max(0, Math.min(Math.floor(u), TH.length - 2));
    return angLerp(TH[i], TH[Math.min(i + 1, TH.length - 1)], Math.max(0, Math.min(1, u - i)));
  }

  function paso(cor: Corrida, dt: number) {
    if (!cor.fin) cor.ft += velRef.current * dt; //   1 unidad de ventana = 1 s real
    const tope = cor.P.length - 1.001;
    if (cor.ft >= tope) cor.ft = tope;

    for (const f of cor.fantasmas) f.alpha -= dt * 0.55;
    cor.fantasmas = cor.fantasmas.filter((f) => f.alpha > 0.02);

    const elapsed = cor.ft - cor.fanIdx; // s desde que nació el abanico vigente
    for (const mu of cor.muestras) {
      if (elapsed > mu.delay) mu.reveal = Math.min(1, mu.reveal + dt * 2.4);
      const objetivo = mu.viva ? 0.85 : 0.0;
      mu.alpha += (objetivo - mu.alpha) * Math.min(1, dt * (mu.viva ? 6 : cor.lock ? 4.5 : 1.4));
    }

    let vivasN = cor.lock ? 1 : 20;
    let spread = 0;
    if (!cor.lock && !cor.fin) {
      // poda punto a punto: cada 0.2 s se vuelve comprobable un punto más de la predicción
      const jmax = Math.min(19, Math.floor(elapsed / PRED_DT) - 1);
      if (jmax >= 0) {
        const tau = TAU0 + TAU_S * elapsed;
        for (const mu of cor.muestras) {
          if (!mu.viva) continue;
          let s = 0;
          for (let j = 0; j <= jmax; j++) {
            const q = mu.pts[j], r = pInterp(cor.P, cor.fanIdx + (j + 1) * PRED_DT);
            s += Math.hypot(q[0] - r[0], q[1] - r[1]);
          }
          mu.err = s / (jmax + 1);
          if (mu.err > tau) mu.viva = false;
        }
      }
      const vivas = cor.muestras.filter((mu) => mu.viva);
      vivasN = vivas.length;
      if (vivas.length > 1) {
        const ex = vivas.reduce((s, mu) => s + mu.pts[19][0], 0) / vivas.length;
        const ey = vivas.reduce((s, mu) => s + mu.pts[19][1], 0) / vivas.length;
        spread = Math.sqrt(
          vivas.reduce((s, mu) => s + (mu.pts[19][0] - ex) ** 2 + (mu.pts[19][1] - ey) ** 2, 0) / vivas.length,
        );
      }
      const restante = cor.T - 1 - cor.ft;
      if (!cor.finFan && restante <= LOCK_RESTANTE) {
        // ABANICO FINAL: una última predicción fresca que llega hasta la salida
        const desde = Math.min(18, Math.floor(elapsed / PRED_DT));
        for (const mu of cor.muestras)
          if (mu.alpha > 0.05) cor.fantasmas.push({ pts: mu.pts, desde, alpha: mu.viva ? 0.4 : mu.alpha * 0.5 });
        cor.fanIdx = Math.min(Math.floor(cor.ft), cor.T - 1);
        cor.muestras = nuevoAbanico(cor.track, cor.fanIdx);
        cor.finFan = true;
      } else if (cor.finFan && elapsed >= 1.1) {
        // se lo vio converger ~1 s: se decide y queda bloqueada hasta la salida
        const pool = vivas.length ? vivas : cor.muestras;
        const mejor = pool.reduce((a, b) => (a.err <= b.err ? a : b));
        cor.lock = { pts: mejor.pts, t0: cor.fanIdx };
        for (const mu of cor.muestras) if (mu !== mejor) mu.viva = false;
        vivasN = 1;
      } else if (!cor.finFan && (elapsed >= REFRESH_S || (vivas.length === 0 && elapsed >= 1)) && Math.floor(cor.ft) < cor.T - 1) {
        const desde = Math.min(18, Math.floor(elapsed / PRED_DT));
        for (const mu of cor.muestras)
          if (mu.alpha > 0.05) cor.fantasmas.push({ pts: mu.pts, desde, alpha: mu.viva ? 0.4 : mu.alpha * 0.5 });
        cor.fanIdx = Math.floor(cor.ft);
        cor.muestras = nuevoAbanico(cor.track, cor.fanIdx);
      }
    }

    if (cor.lock) cor.lockEdad += dt;

    if (!cor.fin && cor.ft >= tope) {
      cor.fin = true;
      if (cor.lock) {
        const fin = cor.lock.pts[19];
        const real = pInterp(cor.P, cor.lock.t0 + 4); // el horizonte de la predicción son 4 s
        cor.resumen = { fde: Math.hypot(fin[0] - real[0], fin[1] - real[1]) };
      }
    }
    const iV = Math.max(0, Math.min(Math.floor(cor.ft), cor.P.length - 2));
    const vel_ms = Math.hypot(cor.P[iV + 1][0] - cor.P[iV][0], cor.P[iV + 1][1] - cor.P[iV][1]); // 1 s entre puntos
    return { vivas: vivasN, spread, vel: vel_ms * 3.6 };
  }

  // ---------- dibujo ----------
  function trazar(ctx: CanvasRenderingContext2D, pts: XY[], desde: number, frac = 1) {
    if (pts.length - desde < 2) return;
    const n = Math.max(desde + 2, Math.min(pts.length, desde + Math.ceil((pts.length - desde) * frac)));
    ctx.beginPath();
    const p0 = proyectar(pts[desde]);
    ctx.moveTo(p0[0], p0[1]);
    for (let i = desde + 1; i < n; i++) {
      const p = proyectar(pts[i]);
      ctx.lineTo(p[0], p[1]);
    }
    ctx.stroke();
  }

  function dibujar(ctx: CanvasRenderingContext2D, cor: Corrida | null, W: number, H: number) {
    if (fondoRef.current) ctx.drawImage(fondoRef.current, 0, 0, W, H);
    else {
      ctx.fillStyle = "#070b11";
      ctx.fillRect(0, 0, W, H);
    }
    if (!cor) return;

    const elapsed = cor.ft - cor.fanIdx;

    // estela recorrida
    const hastaEstela = Math.min(Math.floor(cor.ft) + 1, cor.P.length);
    const iniEstela = Math.max(0, hastaEstela - 46);
    if (hastaEstela - iniEstela >= 2) {
      ctx.lineWidth = 2;
      ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
      trazar(ctx, cor.P.slice(iniEstela, hastaEstela), 0);
    }

    // fantasmas (hipótesis descartadas o renovadas)
    if (fantasmasRef.current) {
      ctx.lineWidth = 1;
      for (const f of cor.fantasmas) {
        ctx.strokeStyle = `rgba(148, 163, 184, ${f.alpha * 0.45})`;
        trazar(ctx, f.pts, Math.min(f.desde, f.pts.length - 2));
      }
    }

    if (!cor.lock) {
      // abanico vigente, con blending ADITIVO: la superposición se ve como brillo
      // (20 muestras de acuerdo = una línea intensa; ramas distintas = trazos tenues separados)
      const desde = Math.max(0, Math.min(18, Math.floor(elapsed / PRED_DT)));
      ctx.globalCompositeOperation = "lighter";
      for (const mu of cor.muestras) {
        if (mu.alpha < 0.02) continue;
        ctx.lineWidth = 1.7;
        ctx.strokeStyle = `rgba(125, 211, 252, ${mu.alpha * 0.4})`;
        ctx.shadowColor = "rgba(56, 189, 248, 0.35)";
        ctx.shadowBlur = mu.viva ? 6 : 0;
        trazar(ctx, mu.pts, desde, mu.reveal);
        ctx.shadowBlur = 0;
      }
      ctx.globalCompositeOperation = "source-over";
    } else {
      // trayectoria decidida: pulso al nacer, línea mientras el auto la recorre,
      // y el PUNTO OBJETIVO queda marcado hasta el final
      const pulso = Math.exp(-2.5 * cor.lockEdad);
      const desde = Math.max(0, Math.min(18, Math.floor((cor.ft - cor.lock.t0) / PRED_DT)));
      if (desde < 18) {
        ctx.lineWidth = 3.2 + 3.5 * pulso;
        ctx.strokeStyle = "rgba(34, 211, 238, 0.95)";
        ctx.shadowColor = "rgba(34, 211, 238, 0.85)";
        ctx.shadowBlur = 14 + 26 * pulso;
        trazar(ctx, cor.lock.pts, desde);
        ctx.shadowBlur = 0;
      }
      const fin = proyectar(cor.lock.pts[19]);
      const anillo = 1 - Math.exp(-1.8 * cor.lockEdad);
      if (anillo < 0.97) {
        ctx.strokeStyle = `rgba(34, 211, 238, ${0.6 * (1 - anillo)})`;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(fin[0], fin[1], 6 + 30 * anillo, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.fillStyle = "rgba(34, 211, 238, 0.9)";
      ctx.beginPath();
      ctx.arc(fin[0], fin[1], 4 + 1.5 * pulso, 0, Math.PI * 2);
      ctx.fill();
    }

    // vehículo
    const pos = pInterp(cor.P, cor.ft);
    const th = rumbo(cor.P, cor.TH, cor.ft);
    const [px, py] = proyectar(pos);
    const esc = mapaRef.current.esc;
    const [lg, an] = DIMS[cor.track.clase] ?? DIMS.auto;
    ctx.save();
    ctx.translate(px, py);
    ctx.rotate(-th);
    ctx.shadowColor = "rgba(226, 232, 240, 0.7)";
    ctx.shadowBlur = 10;
    ctx.fillStyle = "#e8eef6";
    const L = lg * esc, A = an * esc, r = Math.min(3, A / 3);
    ctx.beginPath();
    ctx.roundRect(-L / 2, -A / 2, L, A, r);
    ctx.fill();
    ctx.shadowBlur = 0;
    ctx.fillStyle = "#0e7490";
    ctx.beginPath();
    ctx.roundRect(L / 2 - Math.min(4, L * 0.22), -A / 2, Math.min(4, L * 0.22), A, r / 2);
    ctx.fill();
    ctx.restore();
  }

  // ---------- loop ----------
  useEffect(() => {
    let vivo = true;
    let prev = performance.now();
    let acumHud = 0;
    const tick = (now: number) => {
      if (!vivo) return;
      const dt = Math.min(0.25, (now - prev) / 1000);
      prev = now;
      const cv = lienzoRef.current;
      const cor = corridaRef.current;
      if (cv) {
        const dpr = window.devicePixelRatio || 1;
        if (cv.width !== Math.round(cv.clientWidth * dpr) || mapaRef.current.dpr !== dpr) ajustarMapa();
        const ctx = cv.getContext("2d")!;
        ctx.save();
        ctx.scale(dpr, dpr);
        let info: { vivas: number; spread: number; vel: number } | null = null;
        try {
          if (cor) info = paso(cor, dt);
          dibujar(ctx, cor, cv.clientWidth, cv.clientHeight);
        } catch (e) {
          console.error("error en el tick:", e);
        }
        ctx.restore();
        acumHud += dt;
        if (acumHud > 0.12 && cor) {
          acumHud = 0;
          setHud({
            fase: cor.fin ? "fin" : "corriendo",
            clase: cor.track.clase,
            estado: cor.fin
              ? "RUN COMPLETE"
              : cor.lock
                ? "TRAJECTORY LOCKED"
                : cor.finFan
                  ? "RESOLVING THE EXIT…"
                  : info && info.vivas === 20
                    ? "OBSERVING"
                    : "PRUNING HYPOTHESES",
            vivas: info?.vivas ?? (cor.lock ? 1 : 20),
            spread: info?.spread ?? 0,
            t: cor.ft,
            vel: info?.vel ?? 0,
            fde: cor.resumen ? cor.resumen.fde : null,
          });
        }
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
    return () => {
      vivo = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    velRef.current = vel;
  }, [vel]);
  useEffect(() => {
    fantasmasRef.current = verFantasmas;
  }, [verFantasmas]);

  // ---------- UI ----------
  const corriendo = hud.fase === "corriendo";
  return (
    <div className="relative h-full w-full">
      <canvas ref={lienzoRef} className="h-full w-full" />

      {/* título */}
      <div className="absolute left-4 right-4 top-16 select-none md:left-5 md:right-auto md:top-5">
        <div className="hidden font-mono text-[11px] tracking-[0.22em] text-cyan-300/90 md:block">
          SYNTHETIC SCENARIO · REAL CVAE-TCN CHECKPOINT
        </div>
        <h1 className="font-grotesk text-xl font-bold text-slate-100 md:mt-1 md:text-2xl">
          A 2D latent uncovers intent<span className="text-cyan-300">.</span>
        </h1>
        <div className="mt-0.5 hidden text-[13px] text-slate-400 md:block">
          CVAE-TCN · 20 futures per step · evidence prunes them down to one
        </div>
      </div>

      {/* panel de estado */}
      <div className={`panel absolute right-4 top-28 w-48 p-3 font-mono text-[11px] md:right-5 md:top-5 md:w-64 md:p-4 md:text-[12px] ${hud.estado === "TRAJECTORY LOCKED" ? "ring-1 ring-cyan-400/50" : ""}`}>
        <div className="flex items-baseline justify-between">
          <span className="text-slate-400">VEHICLE</span>
          <span className="text-slate-100">{hud.clase ? NOMBRES[hud.clase] : "—"}</span>
        </div>
        <div className="mt-2 flex items-baseline justify-between gap-3">
          <span className="text-slate-400">STATUS</span>
          <span
            className={`text-right ${
              hud.estado === "TRAJECTORY LOCKED"
                ? "text-cyan-300"
                : hud.fase === "error"
                  ? "text-rose-300"
                  : "text-slate-100"
            }`}
          >
            {hud.estado || "—"}
          </span>
        </div>
        <div className="mt-3 flex items-baseline justify-between">
          <span className="text-slate-400">LIVE HYPOTHESES</span>
          <span className="text-slate-100">{corriendo || hud.fase === "fin" ? `${hud.vivas} / 20` : "—"}</span>
        </div>
        <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded bg-slate-700/40">
          <div
            className="h-full rounded bg-cyan-400/80 transition-[width] duration-300"
            style={{ width: `${(hud.vivas / 20) * 100}%` }}
          />
        </div>
        <div className="mt-3 flex items-baseline justify-between">
          <span className="text-slate-400">SPREAD</span>
          <span className="text-slate-100">{hud.spread ? `${hud.spread.toFixed(1)} m` : "—"}</span>
        </div>
        <div className="mt-2 flex items-baseline justify-between">
          <span className="text-slate-400">SPEED</span>
          <span className={hud.vel < 4 && corriendo ? "text-amber-300" : "text-slate-100"}>
            {corriendo || hud.fase === "fin" ? `${hud.vel.toFixed(0)} km/h${hud.vel < 4 && corriendo ? " · yielding" : ""}` : "—"}
          </span>
        </div>
        <div className="mt-2 flex items-baseline justify-between">
          <span className="text-slate-400">TIME</span>
          <span className="text-slate-100">{hud.t ? `${hud.t.toFixed(1)} s` : "—"}</span>
        </div>
        {hud.fde !== null && (
          <div className="mt-3 border-t border-slate-600/40 pt-2 text-cyan-200">
            The locked hypothesis ended {hud.fde.toFixed(1)} m from the driven path.
          </div>
        )}
      </div>

      {/* controles */}
      <div className="absolute bottom-4 left-1/2 flex w-[calc(100%-2rem)] -translate-x-1/2 flex-wrap items-center justify-center gap-2 md:bottom-6 md:w-auto md:flex-nowrap md:gap-3">
        <button
          onClick={generar}
          disabled={!listo || hud.fase === "cargando" || corriendo}
          className={`font-grotesk rounded-full px-7 py-3 text-[15px] font-semibold transition-all
            ${
              !listo || corriendo || hud.fase === "cargando"
                ? "cursor-not-allowed bg-slate-700/50 text-slate-400"
                : "pulso bg-cyan-400 text-slate-950 hover:bg-cyan-300"
            }`}
        >
          {hud.fase === "vacio"
            ? "▶ Spawn a vehicle"
            : hud.fase === "cargando"
              ? "Loading…"
              : corriendo
                ? "Driving…"
                : "▶ Another vehicle"}
        </button>
        <div className="panel flex items-center gap-1 p-1 font-mono text-[12px]">
          {[1, 2, 4].map((v) => (
            <button
              key={v}
              onClick={() => setVel(v)}
              className={`rounded-lg px-2.5 py-1.5 ${vel === v ? "bg-cyan-400/20 text-cyan-200" : "text-slate-400 hover:text-slate-200"}`}
            >
              {v}×
            </button>
          ))}
        </div>
        <button
          onClick={() => setVerFantasmas(!verFantasmas)}
          className={`panel px-3 py-2 font-mono text-[12px] ${verFantasmas ? "text-slate-200" : "text-slate-500"}`}
        >
          {verFantasmas ? "ghosts: on" : "ghosts: off"}
        </button>
      </div>

      {/* leyenda */}
      <div className="panel absolute bottom-6 left-5 hidden p-3 font-mono text-[11px] text-slate-400 md:block">
        <div className="flex items-center gap-2">
          <span className="inline-block h-[2px] w-6 bg-sky-300/80" /> CVAE-TCN hypotheses (20 per step)
        </div>
        <div className="mt-1.5 flex items-center gap-2">
          <span className="inline-block h-[2px] w-6 bg-slate-500/50" /> pruned by evidence
        </div>
        <div className="mt-1.5 flex items-center gap-2">
          <span className="inline-block h-[3px] w-6 bg-cyan-300" /> locked trajectory
        </div>
      </div>

      {/* synthetic-data disclaimer */}
      <div className="panel absolute bottom-32 left-4 right-4 p-2.5 font-mono text-[10px] leading-relaxed text-slate-500 md:bottom-6 md:left-auto md:right-5 md:max-w-[15rem] md:p-3">
        Traffic is <span className="text-slate-300">synthetic</span> (the rounD license forbids
        redistribution) — every prediction fan is a real sample from the trained checkpoint.{" "}
        <a
          href="https://github.com/LuisEmbonStrizzi/cvae-trajectory-prediction"
          target="_blank"
          rel="noreferrer"
          className="text-cyan-400/90 hover:text-cyan-300"
        >
          Code & paper ↗
        </a>
      </div>
    </div>
  );
}
