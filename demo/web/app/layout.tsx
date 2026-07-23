import type { Metadata } from "next";
import { IBM_Plex_Mono, Inter, Space_Grotesk } from "next/font/google";
import "./globals.css";
import NavModos from "@/components/NavModos";

const grotesk = Space_Grotesk({ subsets: ["latin"], variable: "--font-grotesk" });
const inter = Inter({ subsets: ["latin"], variable: "--font-inter" });
const mono = IBM_Plex_Mono({ subsets: ["latin"], weight: ["400", "500", "600"], variable: "--font-mono" });

export const metadata: Metadata = {
  title: "One past, twenty futures · CVAE-TCN demo",
  description:
    "Interactive demo of multimodal trajectory prediction in roundabouts. A synthetic vehicle drives in, " +
    "the trained CVAE-TCN proposes 20 futures per step, and evidence prunes them down to one.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${grotesk.variable} ${inter.variable} ${mono.variable} h-full`}>
      {/* suppressHydrationWarning: extensiones del navegador (ColorZilla, Grammarly, etc.)
          inyectan atributos en <body> antes de hidratar y React 19 lo marca como mismatch */}
      <body suppressHydrationWarning className="h-full bg-[#070b11] text-slate-200 antialiased">
        <NavModos />
        {children}
      </body>
    </html>
  );
}
