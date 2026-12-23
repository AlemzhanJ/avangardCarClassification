# Garage reel

`garage.py` builds a small private garage at night around a car model and renders it in
Blender Cycles. Everything except the car is modelled in code. No AI video.

## Run

Needs Python 3.13 and `pip install bpy==5.1.2`, or an installed Blender 5.1
(`blender -b -P garage.py -- <same options>`).

```bash
python garage.py --car car.glb --layer 5 --out still.png
python garage.py --car car.glb --layer 6 --frames 0-59 --out out/move/%04d.png
```

| Option | Meaning |
|---|---|
| `--layer 1..6` | 1 boxes, 2 shapes, 3 materials, 4 clutter, 5 light, 6 camera (cumulative) |
| `--frame N` / `--frames A-B` | position on the 60-frame push toward the car (layer 6) |
| `--car-yaw DEG` | turn a car that does not face -Y after import |
| `--text "..."` | chalk text on the 2 m board; empty by default |
| `--lamp 0..1` | lamp brightness, 0 is off |
| `--sway` | swing the lamp |
| `--size`, `--samples` | defaults 1080x1920 and 96 |

For the reel, render `step1.png` to `step5.png`, `step5_dark.png` (`--layer 5 --lamp 0`) and
`move/%04d.png` into `out/`, then run `./make_reel.sh` (needs ffmpeg).

Besides the hanging lamp there are three weak helper lights, plus the car's own headlights.

## Car model credit

The renders use "Car Concept" by Eric Chadwick, (c) 2024 Darmstadt Graphics Group GmbH, licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), from the
[Khronos glTF Sample Assets](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/CarConcept).
Scaled to 4.5 m; steps 1 and 2 replace its shape or materials. The model is not stored here. Any glTF/GLB car
works; check its licence and credit its author.
