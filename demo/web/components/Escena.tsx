"use client";

/**
 * Multi-vehicle scene: several SYNTHETIC vehicles (procedural paths; the rounD license
 * forbids redistributing real trajectories) on a SHARED timeline (each one enters at its
 * own offset). Every vehicle runs its own fan → prune → final fan → locked machine, in
 * its own color. The interaction scene carries annotated "momentos" (yielding, etc.)
 * shown as subtitles. Prediction fans are real samples from the trained checkpoint.
 *
 * Misma mecánica y contrato de datos que Playground.tsx (ventanas cada 1.0 s, puntos
 * de predicción cada 0.2 s); acá el reloj es de la ESCENA y cada vehículo vive en
 * [offset, offset + T + extra].
 */

import { useCallback, useEffect, useRef, useState } from "react";

type XY = [number, number];
interface Rotonda {
  centro: XY;
  radio: number;
  bounds: [number, number, number, number];
  bg: XY[];
}
interface VehiculoDoc {
  id: string;
  clase: string;
  rol?: string;
  offset: number;
  camino: [number, number, number][];
  extra: XY[];
  preds: number[][][][];
}
interface EscenaDoc {
  id: string;
  titulo: string;
  dur: number;
  momentos: { t: number; texto: string }[];
  vehiculos: VehiculoDoc[];
}

const PRED_DT = 0.2;
const REFRESH_S = 4.0;
const TAU0 = 0.35;
const TAU_S = 0.55;
const LOCK_RESTANTE = 3.5;
const DIMS: Record<string, [number, number]> = { auto: [4.6, 2.0], camion: [10.2, 2.6], van: [5.8, 2.2] };
const NOMBRES: Record<string, string> = { auto: "Car", camion: "Truck", van: "Van" };
const COLORES = [
  { linea: "125,211,252", hot: "34,211,238" }, //   cian
  { linea: "252,211,77", hot: "245,158,11" }, //    ámbar
  { linea: "196,181,253", hot: "167,139,250" }, //  violeta
  { linea: "110,231,183", hot: "52,211,153" }, //   esmeralda
  { linea: "253,164,175", hot: "251,113,133" }, //  rosa
];

interface Muestra {
  pts: XY[];
  viva: boolean;
  err: number;
  alpha: number;
  delay: number;
  reveal: number;
}
interface Veh {
  doc: VehiculoDoc;
  color: (typeof COLORES)[number];
  P: XY[];
  TH: number[];
  T: number;
  ft: number;
  activo: boolean;
  fanIdx: number;
  muestras: Muestra[];
  fantasmas: { pts: XY[]; desde: number; alpha: number }[];
  lock: { pts: XY[]; t0: number } | null;
  finFan: boolean;
  lockEdad: number;
  fin: boolean;
}

const angLerp = (a: number, b: number, u: number) => {
  let d = b - a;
  while (d > Math.PI) d -= 2 * Math.PI;
  while (d < -Math.PI) d += 2 * Math.PI;
  return a + d * u;
};

export default function Escena({ archivo, descripcion }: { archivo: string; descripcion: string }) {
  const lienzoRef = useRef<HTMLCanvasElement>(null);
  const fondoRef = useRef<HTMLCanvasElement | null>(null);
  const rotondaRef = useRef<Rotonda | null>(null);
  const escenaRef = useRef<EscenaDoc | null>(null);
  const vehsRef = useRef<Veh[]>([]);
  const ftRef = useRef(0);
  const andandoRef = useRef(false);
  const velRef = useRef(1);
  const fantasmasRef = useRef(true);
  const mapaRef = useRef({ esc: 1, ox: 0, oy: 0, ymax: 0, dpr: 1 });

  const [fase, setFase] = useState<"cargando" | "listo" | "corriendo" | "fin" | "error">("cargando");
  const [titulo, setTitulo] = useState("");
  const [vel, setVel] = useState(1);
  const [verFantasmas, setVerFantasmas] = useState(true);
  const [momento, setMomento] = useState("");
  const [chips, setChips] = useState<{ id: string; clase: string; color: string; estado: string; rol?: string }[]>([]);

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
    mapaRef.current = { esc, ox: (W - (x1 - x0) * esc) / 2 - x0 * esc, oy: (H - (y1 - y0) * esc) / 2, ymax: y1, dpr };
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

  // ---------- carga ----------
  useEffect(() => {
    Promise.all([
      fetch("data/rotonda.json").then((r) => {
        if (!r.ok) throw new Error(`rotonda ${r.status}`);
        return r.json();
      }),
      fetch(archivo).then((r) => {
        if (!r.ok) throw new Error(`${archivo} ${r.status}`);
        return r.json();
      }),
    ])
      .then(([rot, esc]: [Rotonda, EscenaDoc]) => {
        rotondaRef.current = rot;
        escenaRef.current = esc;
        setTitulo(esc.titulo);
        armarVehiculos(esc);
        ajustarMapa();
        setFase("listo");
      })
      .catch((e) => {
        console.error("Failed to load the scene:", e);
        setFase("error");
      });
    const obs = new ResizeObserver(() => ajustarMapa());
    if (lienzoRef.current) obs.observe(lienzoRef.current);
    return () => obs.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [archivo]);

  function nuevoAbanico(doc: VehiculoDoc, idx: number): Muestra[] {
    return doc.preds[idx].map((pts, k) => ({
      pts: pts as XY[], viva: true, err: 0, alpha: 0, delay: k * 0.03, reveal: 0,
    }));
  }

  function armarVehiculos(esc: EscenaDoc) {
    vehsRef.current = esc.vehiculos.map((doc, i) => {
      const P: XY[] = doc.camino.map((p) => [p[0], p[1]]);
      const TH: number[] = doc.camino.map((p) => p[2]);
      for (const q of doc.extra) {
        const prev = P[P.length - 1];
        P.push(q);
        TH.push(Math.atan2(q[1] - prev[1], q[0] - prev[0]));
      }
      return {
        doc, color: COLORES[i % COLORES.length], P, TH, T: doc.camino.length,
        ft: 0, activo: false, fanIdx: 0, muestras: [], fantasmas: [],
        lock: null, finFan: false, lockEdad: 0, fin: false,
      };
    });
    ftRef.current = 0;
  }

  const reproducir = useCallback(() => {
    const esc = escenaRef.current;
    if (!esc) return;
    if (fase === "fin") armarVehiculos(esc);
    andandoRef.current = true;
    setFase("corriendo");
  }, [fase]);

  // ---------- lógica por vehículo (misma mecánica que el playground) ----------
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

  function pasoVeh(v: Veh, tau: number, dt: number) {
    const tope = v.P.length - 1.001;
    if (tau < 0) return;
    if (!v.activo) {
      // puede incorporarse a MITAD de su recorrido (offset negativo): abanico de su ventana actual
      v.activo = true;
      v.fanIdx = Math.max(0, Math.min(Math.floor(tau), v.T - 1));
      v.muestras = nuevoAbanico(v.doc, v.fanIdx);
    }
    v.ft = Math.min(tau, tope);
    if (v.ft >= tope) v.fin = true;

    for (const f of v.fantasmas) f.alpha -= dt * 0.55;
    v.fantasmas = v.fantasmas.filter((f) => f.alpha > 0.02);

    const elapsed = v.ft - v.fanIdx;
    for (const mu of v.muestras) {
      if (elapsed > mu.delay) mu.reveal = Math.min(1, mu.reveal + dt * 2.4);
      const objetivo = mu.viva ? 0.85 : 0.0;
      mu.alpha += (objetivo - mu.alpha) * Math.min(1, dt * (mu.viva ? 6 : v.lock ? 4.5 : 1.4));
    }
    if (v.lock) {
      v.lockEdad += dt;
      return;
    }
    if (v.fin) return;

    const jmax = Math.min(19, Math.floor(elapsed / PRED_DT) - 1);
    if (jmax >= 0) {
      const tau_ = TAU0 + TAU_S * elapsed;
      for (const mu of v.muestras) {
        if (!mu.viva) continue;
        let s = 0;
        for (let j = 0; j <= jmax; j++) {
          const q = mu.pts[j], r = pInterp(v.P, v.fanIdx + (j + 1) * PRED_DT);
          s += Math.hypot(q[0] - r[0], q[1] - r[1]);
        }
        mu.err = s / (jmax + 1);
        if (mu.err > tau_) mu.viva = false;
      }
    }
    const vivas = v.muestras.filter((mu) => mu.viva);
    const restante = v.T - 1 - v.ft;
    if (!v.finFan && restante <= LOCK_RESTANTE) {
      const desde = Math.min(18, Math.floor(elapsed / PRED_DT));
      for (const mu of v.muestras)
        if (mu.alpha > 0.05) v.fantasmas.push({ pts: mu.pts, desde, alpha: mu.viva ? 0.4 : mu.alpha * 0.5 });
      v.fanIdx = Math.min(Math.floor(v.ft), v.T - 1);
      v.muestras = nuevoAbanico(v.doc, v.fanIdx);
      v.finFan = true;
    } else if (v.finFan && elapsed >= 1.1) {
      const pool = vivas.length ? vivas : v.muestras;
      const mejor = pool.reduce((a, b) => (a.err <= b.err ? a : b));
      v.lock = { pts: mejor.pts, t0: v.fanIdx };
      for (const mu of v.muestras) if (mu !== mejor) mu.viva = false;
    } else if (!v.finFan && (elapsed >= REFRESH_S || (vivas.length === 0 && elapsed >= 1)) && Math.floor(v.ft) < v.T - 1) {
      const desde = Math.min(18, Math.floor(elapsed / PRED_DT));
      for (const mu of v.muestras)
        if (mu.alpha > 0.05) v.fantasmas.push({ pts: mu.pts, desde, alpha: mu.viva ? 0.4 : mu.alpha * 0.5 });
      v.fanIdx = Math.floor(v.ft);
      v.muestras = nuevoAbanico(v.doc, v.fanIdx);
    }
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

  function dibujarVeh(ctx: CanvasRenderingContext2D, v: Veh) {
    if (!v.activo) return;
    const elapsed = v.ft - v.fanIdx;
    const C = v.color;

    if (fantasmasRef.current) {
      ctx.lineWidth = 1;
      for (const f of v.fantasmas) {
        ctx.strokeStyle = `rgba(148, 163, 184, ${f.alpha * 0.4})`;
        trazar(ctx, f.pts, Math.min(f.desde, f.pts.length - 2));
      }
    }
    if (!v.lock) {
      const desde = Math.max(0, Math.min(18, Math.floor(elapsed / PRED_DT)));
      ctx.globalCompositeOperation = "lighter";
      for (const mu of v.muestras) {
        if (mu.alpha < 0.02) continue;
        ctx.lineWidth = 1.6;
        ctx.strokeStyle = `rgba(${C.linea}, ${mu.alpha * 0.42})`;
        trazar(ctx, mu.pts, desde, mu.reveal);
      }
      ctx.globalCompositeOperation = "source-over";
    } else {
      const pulso = Math.exp(-2.5 * v.lockEdad);
      const desde = Math.max(0, Math.min(18, Math.floor((v.ft - v.lock.t0) / PRED_DT)));
      if (desde < 18) {
        ctx.lineWidth = 2.8 + 3 * pulso;
        ctx.strokeStyle = `rgba(${C.hot}, 0.95)`;
        ctx.shadowColor = `rgba(${C.hot}, 0.8)`;
        ctx.shadowBlur = 12 + 22 * pulso;
        trazar(ctx, v.lock.pts, desde);
        ctx.shadowBlur = 0;
      }
      const fin = proyectar(v.lock.pts[19]);
      const anillo = 1 - Math.exp(-1.8 * v.lockEdad);
      if (anillo < 0.97) {
        ctx.strokeStyle = `rgba(${C.hot}, ${0.6 * (1 - anillo)})`;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(fin[0], fin[1], 6 + 28 * anillo, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.fillStyle = `rgba(${C.hot}, 0.9)`;
      ctx.beginPath();
      ctx.arc(fin[0], fin[1], 3.5 + 1.5 * pulso, 0, Math.PI * 2);
      ctx.fill();
    }

    // vehículo (cuerpo claro, trompa del color de su abanico)
    const pos = pInterp(v.P, v.ft);
    const th = rumbo(v.P, v.TH, v.ft);
    const [px, py] = proyectar(pos);
    const esc = mapaRef.current.esc;
    const [lg, an] = DIMS[v.doc.clase] ?? DIMS.auto;
    const apagado = v.fin ? 0.45 : 1;
    ctx.save();
    ctx.globalAlpha = apagado;
    ctx.translate(px, py);
    ctx.rotate(-th);
    ctx.shadowColor = "rgba(226, 232, 240, 0.6)";
    ctx.shadowBlur = v.fin ? 0 : 9;
    ctx.fillStyle = "#e8eef6";
    const L = lg * esc, A = an * esc, r = Math.min(3, A / 3);
    ctx.beginPath();
    ctx.roundRect(-L / 2, -A / 2, L, A, r);
    ctx.fill();
    ctx.shadowBlur = 0;
    ctx.fillStyle = `rgb(${C.hot})`;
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
      if (cv) {
        const dpr = window.devicePixelRatio || 1;
        if (cv.width !== Math.round(cv.clientWidth * dpr) || mapaRef.current.dpr !== dpr) ajustarMapa();
        const ctx = cv.getContext("2d")!;
        ctx.save();
        ctx.scale(dpr, dpr);
        try {
          if (andandoRef.current) ftRef.current += velRef.current * dt;
          const esc = escenaRef.current;
          if (fondoRef.current) ctx.drawImage(fondoRef.current, 0, 0, cv.clientWidth, cv.clientHeight);
          else {
            ctx.fillStyle = "#070b11";
            ctx.fillRect(0, 0, cv.clientWidth, cv.clientHeight);
          }
          if (esc && andandoRef.current) {
            for (const v of vehsRef.current) pasoVeh(v, ftRef.current - v.doc.offset, dt);
            for (const v of vehsRef.current) dibujarVeh(ctx, v);
            if (ftRef.current >= esc.dur) {
              andandoRef.current = false;
              setFase("fin");
            }
          }
        } catch (e) {
          console.error("error en el tick:", e);
        }
        ctx.restore();
        acumHud += dt;
        if (acumHud > 0.15 && andandoRef.current) {
          acumHud = 0;
          const esc = escenaRef.current!;
          const m = esc.momentos.filter((m) => ftRef.current >= m.t && ftRef.current < m.t + 4.5).pop();
          setMomento(m ? m.texto : "");
          setChips(
            vehsRef.current.map((v) => ({
              id: v.doc.id, clase: v.doc.clase, color: `rgb(${v.color.hot})`, rol: v.doc.rol,
              estado: !v.activo
                ? "on its way"
                : v.fin
                  ? "done"
                  : v.lock
                    ? "locked"
                    : `${v.muestras.filter((mu) => mu.viva).length}/20`,
            })),
          );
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
  return (
    <div className="relative h-full w-full">
      <canvas ref={lienzoRef} className="h-full w-full" />

      <div className="absolute left-4 right-4 top-16 select-none md:left-5 md:right-auto md:top-5">
        <div className="hidden font-mono text-[11px] tracking-[0.22em] text-cyan-300/90 md:block">
          SYNTHETIC SCENARIO · REAL CVAE-TCN CHECKPOINT
        </div>
        <h1 className="font-grotesk text-xl font-bold text-slate-100 md:mt-1 md:text-2xl">
          {titulo || "Scene"}
          <span className="text-cyan-300">.</span>
        </h1>
        <div className="mt-0.5 hidden max-w-md text-[13px] text-slate-400 md:block">{descripcion}</div>
      </div>

      {/* vehículos */}
      <div className="panel absolute right-4 top-28 w-48 p-3 font-mono text-[11px] md:right-5 md:top-5 md:w-64 md:p-4 md:text-[12px]">
        <div className="mb-2 text-slate-400">VEHICLES IN THE SCENE</div>
        {chips.length === 0 && <div className="text-slate-500">—</div>}
        {chips.map((ch) => (
          <div key={ch.id} className="mt-1.5 flex items-center justify-between">
            <span className="flex items-center gap-2 text-slate-100">
              <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: ch.color }} />
              {NOMBRES[ch.clase] ?? ch.clase}
              {ch.rol && <span className="text-amber-300/90">· {ch.rol}</span>}
            </span>
            <span className={ch.estado === "locked" ? "text-cyan-300" : "text-slate-400"}>{ch.estado}</span>
          </div>
        ))}
      </div>

      {/* momento (subtítulo) */}
      {momento && (
        <div className="panel absolute bottom-52 left-1/2 w-max max-w-[calc(100%-2rem)] -translate-x-1/2 px-4 py-2 text-center font-mono text-[12px] text-amber-200 md:bottom-24 md:px-5 md:py-2.5 md:text-[13px]">
          {momento}
        </div>
      )}

      {/* controles */}
      <div className="absolute bottom-4 left-1/2 flex w-[calc(100%-2rem)] -translate-x-1/2 flex-wrap items-center justify-center gap-2 md:bottom-6 md:w-auto md:flex-nowrap md:gap-3">
        <button
          onClick={reproducir}
          disabled={fase === "cargando" || fase === "corriendo" || fase === "error"}
          className={`font-grotesk rounded-full px-7 py-3 text-[15px] font-semibold transition-all ${
            fase === "listo" || fase === "fin"
              ? "pulso bg-cyan-400 text-slate-950 hover:bg-cyan-300"
              : "cursor-not-allowed bg-slate-700/50 text-slate-400"
          }`}
        >
          {fase === "cargando" ? "Loading…" : fase === "error" ? "Missing data" : fase === "listo" ? "▶ Play the scene" : fase === "fin" ? "↻ Replay the scene" : "Playing…"}
        </button>
        <div className="panel flex items-center gap-1 p-1 font-mono text-[12px]">
          {[1, 2].map((v) => (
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
