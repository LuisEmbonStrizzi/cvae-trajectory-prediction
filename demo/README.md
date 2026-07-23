# Interactive demo — one past, twenty futures

A Next.js playground where vehicles drive through a roundabout while the trained
CVAE-TCN proposes **20 futures per second**; incoming evidence prunes the fan until a
single trajectory is locked. Three views: free playground, a multi-vehicle scene and a
scripted *yield-at-the-entry* interaction.

**Live:** the demo is deployed on Vercel (link in the main README).

## Why the traffic is synthetic

The rounD license does not allow redistributing the data, so the demo ships **no real
trajectories**. Instead, `generate_data.py` builds procedural paths through a fictional
roundabout (same scale and circulation sense as rounD loc0, so the model stays
in-distribution): entry straight → blended merge → ring arc → blended exit, with a
curvature-limited speed profile. The **predictions are real**: every fan is sampled from
`checkpoints/CVAE-TCN_s18042303_f0.pt` through the exact same pipeline as the paper
(agent-centered windows, 2 s of past at 5 Hz, context c ∈ R²⁶).

## Regenerate the data

```bash
# from the repository root (needs torch + numpy, no dataset required)
python demo/generate_data.py --out demo/web/public/data
```

## Run the web app

```bash
cd demo/web
npm install
npm run dev
```
