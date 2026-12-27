(() => {
  'use strict';
  const ASSET_VERSION = 'qk60-v2';
  const slides = [
    { name: 'ImageNet-100', file: 'ImageNet100' },
    { name: 'CIFAR-10', file: 'CIFAR10' },
    { name: 'CIFAR-100', file: 'CIFAR100' },
    { name: 'MNIST', file: 'MNIST' },
    { name: 'Food-101', file: 'Food101' },
    { name: 'Tiny ImageNet', file: 'TinyImageNet' },
  ];
  const $ = id => document.getElementById(id);
  const video = $('training-video');
  const player = $('media-player');
  const previous = $('previous');
  const next = $('next');
  const start = $('start-playback');
  const error = $('video-error');
  const toggle = $('play-pause');
  const seek = $('seek');
  const fullscreen = $('fullscreen');
  const choices = [...document.querySelectorAll('[data-index]')];
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  let index = 0, generation = 0, frame = 0;
  let wantPlaying = !reducedMotion.matches, scrubbing = false, resumeAfterScrub = false;
  const wrap = value => (value + slides.length) % slides.length;
  const time = seconds => {
    const total = Math.max(0, Math.floor(Number.isFinite(seconds) ? seconds : 0));
    return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`;
  };
  function update() {
    const duration = Number.isFinite(video.duration) ? video.duration : 0;
    if (!scrubbing) seek.value = duration ? Math.round(video.currentTime / duration * 1000) : 0;
    $('video-time').textContent = `${time(video.currentTime)} / ${time(duration)}`;
    seek.setAttribute('aria-valuetext', `${time(video.currentTime)} of ${time(duration)}`);
    const playing = !video.paused && !video.ended;
    const label = playing ? 'Pause' : 'Play';
    if (toggle.getAttribute('aria-label') !== label) {
      toggle.setAttribute('aria-label', label);
      toggle.title = label;
      toggle.innerHTML = playing
        ? '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5v14M16 5v14"/></svg>'
        : '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m8 5 11 7-11 7z"/></svg>';
    }
  }
  function tick() {
    update();
    frame = video.paused ? 0 : requestAnimationFrame(tick);
  }
  async function play() {
    const request = generation;
    wantPlaying = true;
    try {
      await video.play();
      if (request === generation) start.hidden = true;
    } catch (failure) {
      if (request !== generation || failure.name === 'AbortError') return;
      if (video.error) error.hidden = false;
      else start.hidden = false;
    }
    update();
  }
  function select(value) {
    index = wrap(value);
    generation++;
    scrubbing = false;
    video.pause();
    start.hidden = true;
    error.hidden = true;
    const slide = slides[index];
    video.poster = `assets/posters/${slide.file}.png?v=${ASSET_VERSION}`;
    video.src = `assets/videos/${slide.file}.mp4?v=${ASSET_VERSION}`;
    video.setAttribute('aria-label', `${slide.name} training animation`);
    $('open-video').href = video.src;
    previous.setAttribute('aria-label', `Previous video: ${slides[wrap(index - 1)].name}`);
    previous.title = `Previous: ${slides[wrap(index - 1)].name}`;
    next.setAttribute('aria-label', `Next video: ${slides[wrap(index + 1)].name}`);
    next.title = `Next: ${slides[wrap(index + 1)].name}`;
    choices.forEach((button, i) => button.setAttribute('aria-pressed', String(i === index)));
    $('video-status').textContent = `${slide.name}, video ${index + 1} of ${slides.length}.`;
    seek.value = 0;
    video.load();
    update();
    if (wantPlaying) void play();
  }
  previous.addEventListener('click', () => select(index - 1));
  next.addEventListener('click', () => select(index + 1));
  choices.forEach(button => button.addEventListener('click', () => select(Number(button.dataset.index))));
  start.addEventListener('click', () => void play());
  toggle.addEventListener('click', () => {
    if (video.paused) void play();
    else { wantPlaying = false; video.pause(); }
  });
  $('restart').addEventListener('click', () => {
    video.currentTime = 0;
    update();
    if (wantPlaying) void play();
  });
  function beginScrub() {
    if (scrubbing) return;
    resumeAfterScrub = wantPlaying && !video.paused;
    scrubbing = true;
    video.pause();
  }
  function endScrub() {
    if (!scrubbing) return;
    scrubbing = false;
    if (resumeAfterScrub) void play();
    update();
  }
  seek.addEventListener('pointerdown', beginScrub);
  seek.addEventListener('input', () => {
    if (!Number.isFinite(video.duration)) return;
    const target = Number(seek.value) / 1000 * video.duration;
    beginScrub();
    video.currentTime = target;
    update();
  });
  seek.addEventListener('change', endScrub);
  window.addEventListener('pointerup', endScrub);
  seek.addEventListener('blur', endScrub);
  video.addEventListener('ended', () => {
    if (video.ended && wantPlaying && !scrubbing) select(index + 1);
  });
  video.addEventListener('playing', () => {
    start.hidden = true;
    error.hidden = true;
    cancelAnimationFrame(frame);
    tick();
  });
  ['pause', 'timeupdate', 'loadedmetadata', 'seeked', 'durationchange'].forEach(event => video.addEventListener(event, update));
  video.addEventListener('error', () => { error.hidden = false; start.hidden = true; update(); });
  document.querySelector('.carousel').addEventListener('keydown', event => {
    if (/^(VIDEO|INPUT|TEXTAREA|SELECT)$/.test(event.target.tagName)) return;
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      event.preventDefault();
      select(index + (event.key === 'ArrowRight' ? 1 : -1));
    }
  });
  fullscreen.addEventListener('click', async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else if (player.requestFullscreen) await player.requestFullscreen();
      else if (video.webkitEnterFullscreen) video.webkitEnterFullscreen();
    } catch (_) { /* Browser may deny fullscreen outside a trusted user gesture. */ }
  });
  document.addEventListener('fullscreenchange', () => {
    fullscreen.setAttribute('aria-label', document.fullscreenElement ? 'Exit fullscreen' : 'Enter fullscreen');
  });
  function motionChanged() {
    if (reducedMotion.matches) { wantPlaying = false; video.pause(); start.hidden = false; }
  }
  reducedMotion.addEventListener('change', motionChanged);
  video.muted = true;
  video.autoplay = wantPlaying;
  video.controls = false;
  $('playback-controls').hidden = false;
  fullscreen.hidden = !(player.requestFullscreen || video.webkitEnterFullscreen);
  if (wantPlaying) void play();
  else { video.pause(); start.hidden = false; }
  update();

  const copy = $('copy-bibtex');
  copy.hidden = false;
  copy.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText($('citation').textContent);
      copy.textContent = 'Copied';
      $('copy-status').textContent = 'BibTeX copied to clipboard.';
    } catch (_) {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents($('citation'));
      selection.removeAllRanges();
      selection.addRange(range);
      $('copy-status').textContent = 'BibTeX selected. Press Ctrl+C or Command+C to copy.';
      copy.textContent = 'Selected';
    }
  });
})();
