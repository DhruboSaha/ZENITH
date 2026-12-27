# Overview videos

Open `index.html` directly in a browser to use the carousel locally. All videos, posters, styles and scripts are local; no build, Python packages or CDN are needed. You can also serve the repository root with `python3 -m http.server 8000` and open `http://localhost:8000/website/`.

The carousel advances when a video ends, in this circular order: ImageNet-100 → CIFAR-10 → CIFAR-100 → MNIST → Food-101 → Tiny ImageNet → ImageNet-100. The arrows, dataset buttons and left/right keyboard shortcuts allow manual navigation. Native video controls support pausing, seeking and fullscreen. If autoplay is blocked, a Play videos button appears. Reduced-motion preferences start playback paused.

## Publish with GitHub Pages

GitHub Pages is configured to publish from **main / (root)**. To configure it again, open repository **Settings → Pages**, choose **Deploy from a branch**, and select that source. The interactive page will be at <https://dhrubosaha.github.io/ZENITH/website/>. The root site address redirects to the interactive page, and the README links directly to it. No custom Actions workflow or docs directory is required. GitHub may create its own Pages deployment run.

GitHub sanitizes README HTML and removes scripts, so a carousel with working arrows cannot run inside README.md itself. The Overview therefore shows a looping GIF preview linked to this page.

## Replace the preview videos

The current MP4s are the approved 480p / 15 fps drafts from **Learning Rate Progressions.xlsx → New LR Mine**. Keep the filenames under `assets/videos/` when replacing them with the final high-quality renders. Update their corresponding first-frame posters under `assets/posters/` and the README GIF at the same time.

| Dataset | Last iteration |
|---|---:|
| ImageNet-100 | 100,000 |
| CIFAR-10 | 40,000 |
| CIFAR-100 | 35,000 |
| MNIST | 35,000 |
| Food-101 | 50,000 |
| Tiny ImageNet | 60,000 |

Gradient norm uses a trailing mean over 500 iterations. LR uses the corresponding recorded row. Both moving readouts use 3 significant figures. The videos are silent.
