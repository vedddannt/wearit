# WearIt — AI Virtual Try-On System

> Upload a garment photo. See it on a person. Built with a 4-stage computer vision pipeline.

## The 4-Stage Pipeline

```
Stage 1: DensePose (Meta Research)
├── Input: Person photo
├── Output: UV surface map (24 body parts) + 18 keypoints
└── What it does: Maps every pixel of the body to a 3D coordinate

Stage 2: CatVTON (Garment Warping)
├── Input: Garment photo + DensePose output
├── Method: Appearance Flow + TPS (Thin Plate Spline) transformation
└── What it does: Warps the garment to fit the body's exact pose and shape

Stage 3: Stable Diffusion v2.1 (Inpainting)
├── Input: Warped garment + original body photo
├── Method: 30-step DDIM sampling with masked inpainting
└── What it does: Fills the clothing region with photorealistic texture

Stage 4: ESRGAN (Super Resolution)
├── Input: SD output (512×512)
├── Method: GAN-based 2× upscaling + edge sharpening
└── What it does: Produces a high-resolution output with crisp edges
```

## Why this is hard

Garment alignment is the core challenge. A garment has texture, folds, and shadows that need to deform correctly based on the person's pose. Getting this wrong produces the "pasted on" look.

I tried 3 warping approaches:
1. **ACGPN** — poor alignment on non-frontal poses
2. **PF-AFN** — better, but visible seams at edges
3. **CatVTON** — best balance of alignment quality and edge blending

Known failure cases: very loose garments (the warp model assumes body-conforming fit) and extreme poses (DensePose loses accuracy past ~60° rotation).

## Setup

```bash
git clone https://github.com/vedantkamble/wearit
cd wearit
pip install -r requirements.txt

# Download model weights
python download_models.py   # DensePose, CatVTON, SD v2.1, ESRGAN

python app.py   # FastAPI server
```

## What I learned

The failure cases were as instructive as the successes. Understanding *why* loose garments fail (the warp model assumes structure that isn't there) led me to add an optional "garment type" input that adjusts the warp parameters — a real product insight that came from debugging, not planning.
