# ZENITH project website

Open `index.html` directly in a browser to use the carousel locally. All videos, posters, styles and scripts are local; no build, Python packages or CDN are needed. You can also serve the repository root with `python3 -m http.server 8000` and open `http://localhost:8000/website/`.

The carousel advances when a video ends, in this circular order: ImageNet-100 → CIFAR-10 → CIFAR-100 → MNIST → Food-101 → Tiny ImageNet → ImageNet-100. The arrows, dataset buttons and left/right keyboard shortcuts allow manual navigation. Custom controls support pausing, restarting, seeking and fullscreen; native controls remain available without JavaScript. Dataset thumbnails also allow direct selection. If autoplay is blocked, a Play videos button appears. Reduced-motion preferences start playback paused.

## Publish with GitHub Pages

GitHub Pages is configured to publish from **main / (root)**. To configure it again, open repository **Settings → Pages**, choose **Deploy from a branch**, and select that source. The interactive page will be at <https://dhrubosaha.github.io/ZENITH/website/>. The root site address redirects to the interactive page, and the README links directly to it. No custom Actions workflow or docs directory is required. GitHub may create its own Pages deployment run.

GitHub sanitizes README HTML and removes scripts, so a carousel with working arrows cannot run inside README.md itself. The main README therefore shows a 1280 × 720 / 30 fps animated WebP preview linked to this page, with a 960 × 540 / 15 fps GIF fallback.

## Replace the preview videos

The current MP4s are native **3840 × 2160 / 60 fps** Manim `-qk` renders from **Learning Rate Progressions.xlsx → New LR Mine**. Keep the filenames under `assets/videos/` when replacing the videos. Update the asset version in `carousel.js` and `index.html` to avoid stale browser caches. Update their corresponding first-frame posters under `assets/posters/` and the README animated WebP and GIF fallback at the same time.

| Dataset | Last iteration |
|---|---:|
| ImageNet-100 | 100,000 |
| CIFAR-10 | 40,000 |
| CIFAR-100 | 35,000 |
| MNIST | 22,500 |
| Food-101 | 50,000 |
| Tiny ImageNet | 60,000 |

Gradient norm uses a trailing mean over 500 iterations. LR uses the corresponding recorded row. Both moving readouts use 3 significant figures. The videos are silent.

MNIST ends at 22,500; its ticks are 5,000, 10,000, 15,000, and 20,000. CIFAR-100 ends at 35,000 but labels only 10,000, 20,000, and 30,000.

## Paper content

The page uses the supplied ZENITH manuscript for its title, abstract, and results. The Paper button links to arXiv; `assets/paper/zenith.pdf` retains the supplied manuscript, and `assets/figures/figure2.png` is a high-resolution crop of Figure 2 from page 5. The BibTeX retains the canonical arXiv metadata so citations resolve to arXiv. The page has no build step or external runtime dependencies.
