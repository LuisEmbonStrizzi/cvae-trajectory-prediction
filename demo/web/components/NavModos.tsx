"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const MODOS = [
  { href: "/", txt: "Playground" },
  { href: "/escena", txt: "Multi-vehicle" },
  { href: "/interaccion", txt: "Interaction" },
];

export default function NavModos() {
  const ruta = usePathname();
  return (
    <nav className="panel fixed left-1/2 top-3 z-10 flex -translate-x-1/2 whitespace-nowrap md:top-5 items-center gap-1 p-1 font-mono text-[12px]">
      {MODOS.map((m) => (
        <Link
          key={m.href}
          href={m.href}
          className={`rounded-lg px-3 py-1.5 transition-colors ${
            ruta === m.href ? "bg-cyan-400/20 text-cyan-200" : "text-slate-400 hover:text-slate-200"
          }`}
        >
          {m.txt}
        </Link>
      ))}
    </nav>
  );
}
