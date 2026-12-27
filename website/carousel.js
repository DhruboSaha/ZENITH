(() => {
  "use strict";
  const ASSET_VERSION = "qk60-v2";
  const slides = [
    { name: "ImageNet-100", file: "ImageNet100" },
    { name: "CIFAR-10", file: "CIFAR10" },
    { name: "CIFAR-100", file: "CIFAR100" },
    { name: "MNIST", file: "MNIST" },
    { name: "Food-101", file: "Food101" },
    { name: "Tiny ImageNet", file: "TinyImageNet" },
  ];
  const carousel = document.querySelector(".carousel");
  const video = document.querySelector("#training-video");
  const previous = document.querySelector("#previous");
  const next = document.querySelector("#next");
  const start = document.querySelector("#start-playback");
  const error = document.querySelector("#video-error");
  const openVideo = document.querySelector("#open-video");
  const status = document.querySelector("#video-status");
  const choices = [...document.querySelectorAll("[data-index]")];
  let index = 0;
  let generation = 0;
  const wrap = value => (value + slides.length) % slides.length;

  async function play() {
    const request = generation;
    try {
      await video.play();
      if (request === generation) start.hidden = true;
    } catch (cause) {
      // A later click may have replaced the source while play() was pending.
      if (request === generation && cause.name !== "AbortError") {
        if (video.error) { error.hidden = false; start.hidden = true; }
        else start.hidden = false;
      }
    }
  }

  function select(value) {
    index = wrap(value);
    generation += 1;
    const slide = slides[index];
    video.pause();
    start.hidden = true;
    error.hidden = true;
    video.poster = `assets/posters/${slide.file}.png?v=${ASSET_VERSION}`;
    video.src = `assets/videos/${slide.file}.mp4?v=${ASSET_VERSION}`;
    video.setAttribute("aria-label", `${slide.name} training animation`);
    openVideo.href = video.getAttribute("src");
    previous.setAttribute("aria-label", `Previous video: ${slides[wrap(index - 1)].name}`);
    previous.title = `Previous: ${slides[wrap(index - 1)].name}`;
    next.setAttribute("aria-label", `Next video: ${slides[wrap(index + 1)].name}`);
    next.title = `Next: ${slides[wrap(index + 1)].name}`;
    for (const choice of choices) {
      if (Number(choice.dataset.index) === index) choice.setAttribute("aria-current", "true");
      else choice.removeAttribute("aria-current");
    }
    status.textContent = `${slide.name}, video ${index + 1} of ${slides.length}.`;
    video.load();
    void play();
  }

  previous.addEventListener("click", () => select(index - 1));
  next.addEventListener("click", () => select(index + 1));
  for (const choice of choices) {
    choice.addEventListener("click", () => select(Number(choice.dataset.index)));
  }
  video.addEventListener("ended", () => {
    if (video.ended) select(index + 1);
  });
  video.addEventListener("playing", () => { start.hidden = true; error.hidden = true; });
  video.addEventListener("error", () => { error.hidden = false; start.hidden = true; });
  start.addEventListener("click", () => { void play(); });
  carousel.addEventListener("keydown", event => {
    // Keep the native player's seek and volume keyboard controls intact.
    if (event.target === video || /INPUT|TEXTAREA|SELECT/.test(event.target.tagName)) return;
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();
      select(index + (event.key === "ArrowLeft" ? -1 : 1));
    }
  });
  video.muted = true;
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    video.autoplay = false;
    video.pause();
    start.hidden = false;
  } else {
    void play();
  }
})();
