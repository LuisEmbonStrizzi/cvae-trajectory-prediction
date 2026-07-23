import Escena from "@/components/Escena";

export default function PaginaEscena() {
  return (
    <Escena
      archivo="data/escenas/multi.json"
      descripcion="Several vehicles at once, each with its own 20 CVAE-TCN hypotheses in its own color. The model predicts every agent independently, in parallel."
    />
  );
}
