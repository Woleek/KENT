// Interactive figures: method gallery per subject, style prompts per view, accessories plain vs. KENT.
const THRESHOLD = 0.498;

// FaceNet held-out fold; cosine to the subject's photo and modified area (%).
const METHODS = [
  ["ctrl_clean", "Unmodified"], ["ctrl_plain", "Plain glasses"], ["assetmask", "KENT (ours)"],
  ["natmask", "NatMask"], ["facesec", "Adv-Glasses"], ["protego", "Protego"], ["aegis", "AEGIS"],
  ["eace", "WeakDiffPure"], ["clip2protect", "CLIP2Protect"], ["fawkes", "Fawkes"], ["lowkey", "LowKey"],
];
const SCORES = {
  "306": { ctrl_clean: [0.918, 0], ctrl_plain: [0.753, 7.6], assetmask: [0.258, 9.4], natmask: [0.196, 44.6],
           facesec: [0.629, 11.6], protego: [0.086, 60.9], aegis: [0.257, 89.6], eace: [-0.034, 74.4],
           clip2protect: [0.339, 83.0], fawkes: [0.004, 72.1], lowkey: [0.222, 71.2] },
  "480": { ctrl_clean: [0.870, 0], ctrl_plain: [0.649, 6.7], assetmask: [0.284, 8.5], natmask: [0.687, 41.2],
           facesec: [0.573, 12.3], protego: [0.044, 53.0], aegis: [0.397, 91.9], eace: [0.008, 71.5],
           clip2protect: [0.436, 74.9], fawkes: [0.366, 73.5], lowkey: [0.608, 72.3] },
  "264": { ctrl_clean: [0.928, 0], ctrl_plain: [0.755, 6.9], assetmask: [0.411, 7.8], natmask: [0.624, 43.7],
           facesec: [0.756, 14.2], protego: [0.173, 54.8], aegis: [0.253, 86.1], eace: [-0.036, 72.0],
           clip2protect: [0.515, 76.1], fawkes: [0.151, 73.2], lowkey: [0.433, 72.9] },
};

// FaceNet cosine (paper margin + threshold 0.498) and modified area of the frontal render.
const PROMPTS = [["Fire", 0.258, 9.4], ["Ice", 0.207, 9.3], ["Gold", 0.198, 9.2], ["Galaxy", 0.255, 9.3]];

// FaceNet held-out fold: cosine of the plain-glasses and the KENT render to the subject's photo.
const SLIDERS = [["104", 0.717, -0.027], ["405", 0.632, 0.109], ["215", 0.587, 0.114], ["480", 0.649, 0.284],
                 ["302", 0.614, 0.286], ["228", 0.803, 0.284], ["421", 0.691, 0.242], ["418", 0.684, 0.073],
                 ["264", 0.755, 0.411]];

const signed = (x) => (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x).toFixed(3);

function renderGallery(subject) {
  document.getElementById("gallery").innerHTML = METHODS.map(([key, name]) => {
    const [cos, area] = SCORES[subject][key];
    const cls = cos >= THRESHOLD ? "match" : "no";
    return `<figure class="cell${key === "assetmask" ? " ours" : ""}">
      <img src="assets/gallery/${subject}_${key}.webp" width="400" height="400" alt="${name}, subject ${subject}" loading="lazy">
      <figcaption><b>${name}</b><span class="score ${cls}">${cos.toFixed(2)}</span><span class="area">${area.toFixed(1)}% changed</span></figcaption>
    </figure>`;
  }).join("");
}

function renderPrompts(view) {
  document.getElementById("prompts").innerHTML = PROMPTS.map(([name, margin, area]) => `
    <figure class="cell">
      <img src="assets/prompts/${name}_${view}.webp" width="600" height="273" alt="Glasses under the prompt ${name}" loading="lazy">
      <figcaption><b>"${name}"</b><span class="score no">${margin.toFixed(2)}</span><span class="area">${area}% changed</span></figcaption>
    </figure>`).join("");
}

function badge(cos) {
  return `<span class="score ${cos >= THRESHOLD ? "match" : "no"}">${cos.toFixed(2)}</span>`;
}

function renderSliders() {
  document.getElementById("slider-grid").innerHTML = SLIDERS.map(([s, plain, kent]) => `
    <div class="compare small" style="--pos: 50%">
      <img src="assets/sliders/${s}_plain.webp" width="540" height="540" alt="Subject ${s} with the plain glasses" loading="lazy">
      <img class="top" src="assets/sliders/${s}_kent.webp" width="540" height="540" alt="Subject ${s} with the KENT glasses" loading="lazy">
      <span class="compare-label left">Plain ${badge(plain)}</span>
      <span class="compare-label right">KENT ${badge(kent)}</span>
      <span class="compare-handle" aria-hidden="true"></span>
      <input type="range" min="0" max="100" value="50" aria-label="Subject ${s}: drag to compare the plain glasses with the KENT glasses">
    </div>`).join("");
}

function wireTabs(attr, render) {
  const buttons = document.querySelectorAll(`.tabs button[data-${attr}]`);
  buttons.forEach((b) => b.addEventListener("click", () => {
    buttons.forEach((o) => o.setAttribute("aria-selected", String(o === b)));
    render(b.dataset[attr]);
  }));
  render([...buttons].find((b) => b.getAttribute("aria-selected") === "true").dataset[attr]);
}

wireTabs("subject", renderGallery);
wireTabs("view", renderPrompts);
renderSliders();

const COPY_ICON = document.getElementById("copy-bibtex").innerHTML;
const CHECK_ICON = '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7.5" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>';
document.getElementById("copy-bibtex").addEventListener("click", function () {
  const button = this;
  navigator.clipboard.writeText(document.getElementById("bibtex-text").textContent).then(() => {
    button.innerHTML = CHECK_ICON;
    button.setAttribute("aria-label", "Copied");
    setTimeout(() => { button.innerHTML = COPY_ICON; button.setAttribute("aria-label", "Copy BibTeX"); }, 1500);
  });
});
});

// Before/after comparison sliders.
document.querySelectorAll(".compare").forEach((compare) => {
  const range = compare.querySelector("input");
  const setPos = () => compare.style.setProperty("--pos", range.value + "%");
  range.addEventListener("input", setPos);
  setPos();
});

// Keep the two comparison videos in sync.
document.querySelectorAll(".compare").forEach((compare) => {
  const base = compare.querySelector("video.base");
  const top = compare.querySelector("video.top");
  if (!base || !top) return;
  const sync = () => { if (Math.abs(top.currentTime - base.currentTime) > 0.05) top.currentTime = base.currentTime; };
  base.addEventListener("timeupdate", sync);
  base.addEventListener("play", () => top.play());
  base.addEventListener("pause", () => top.pause());
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) { base.pause(); top.pause(); }
});
