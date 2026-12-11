const form = document.querySelector("#train-form");
const wakeword = document.querySelector("#wakeword");
const pronunciation = document.querySelector("#pronunciation");
const samples = document.querySelector("#samples");
const plan = document.querySelector("#plan");
const clips = document.querySelector("#clips");
const clipList = document.querySelector("#clip-list");
const drop = document.querySelector(".drop");
const formError = document.querySelector("#form-error");
const submit = document.querySelector("#submit");
const accentText = document.querySelector("#accent-text");
const customList = document.querySelector("#custom-accents");
const meterNum = document.querySelector("#meter-num");
const meterMsg = document.querySelector("#meter-msg");
const phaseLabel = document.querySelector("#phase-label");

const presets = [...document.querySelectorAll("[data-accent]")];
const custom = [];
let ownFiles = [];
let polling = 0;
let pronounceTimer = 0;
let finishClock = 0;
let finishJob = "";

presets.forEach((button) => {
  button.addEventListener("click", () => {
    const on = button.getAttribute("aria-pressed") === "true";
    button.setAttribute("aria-pressed", on ? "false" : "true");
    schedulePronunciation();
  });
});

document.querySelectorAll("[data-format]").forEach((button) => {
  button.addEventListener("click", () => {
    const on = button.getAttribute("aria-pressed") === "true";
    button.setAttribute("aria-pressed", on ? "false" : "true");
    if (selectedFormats().length) hideError();
  });
});

document.querySelector("#add-accent").addEventListener("click", addAccent);
accentText.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    addAccent();
  }
});

samples.addEventListener("input", renderPlan);
renderPlan();
wakeword.addEventListener("input", schedulePronunciation);

clips.addEventListener("change", () => {
  addFiles(clips.files);
  clips.value = "";
});

["dragenter", "dragover"].forEach((name) => {
  drop.addEventListener(name, (event) => {
    event.preventDefault();
    drop.classList.add("is-over");
  });
});
["dragleave", "drop"].forEach((name) => {
  drop.addEventListener(name, (event) => {
    event.preventDefault();
    drop.classList.remove("is-over");
  });
});
drop.addEventListener("drop", (event) => addFiles(event.dataTransfer.files));

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const accents = selectedAccents();
  const formats = selectedFormats();
  const count = Number(samples.value);
  hideError();
  if (!wakeword.value.trim()) {
    showError("Enter a wake word.");
    return;
  }
  if (accents.length === 0) {
    showError("Pick at least one accent.");
    return;
  }
  if (formats.length === 0) {
    showError("Pick at least one model file.");
    return;
  }
  if (!Number.isInteger(count) || count < 0 || count > 2000) {
    showError("Choose between 0 and 2000 wake-word clips.");
    return;
  }
  if (count === 0 && ownFiles.length === 0) {
    showError("Choose some generated clips, or add your own recordings.");
    return;
  }
  const body = new FormData();
  body.set("wakeword", wakeword.value.trim());
  body.set("samples", String(count));
  accents.forEach((accent) => body.append("accent", accent));
  formats.forEach((format) => body.append("format", format));
  ownFiles.forEach((file) => body.append("clips", file, file.name));
  submit.disabled = true;
  try {
    const response = await fetch("/api/jobs", { method: "POST", body });
    const payload = await response.json();
    if (!response.ok) {
      showError(payload.error || "The training run did not start.");
      submit.disabled = false;
      return;
    }
    showJob(payload);
    document.querySelector("#meter").scrollIntoView({ block: "nearest" });
    poll(payload.id);
  } catch (error) {
    showError("The page could not reach the trainer.");
    submit.disabled = false;
  }
});

function schedulePronunciation() {
  window.clearTimeout(pronounceTimer);
  pronounceTimer = window.setTimeout(showPronunciation, 180);
}

async function showPronunciation() {
  const phrase = wakeword.value.trim();
  if (!phrase) {
    pronunciation.textContent = "Type a wake word and its pronunciation appears here.";
    return;
  }
  const accents = selectedAccents();
  const query = new URLSearchParams();
  query.set("wakeword", phrase);
  accents.forEach((accent) => query.append("accent", accent));
  try {
    const response = await fetch("/api/pronounce?" + query.toString());
    const payload = await response.json();
    const lines = payload.lines || [];
    pronunciation.replaceChildren();
    if (!lines.length) {
      pronunciation.textContent = "Type a wake word and its pronunciation appears here.";
      return;
    }
    lines.forEach((line) => {
      const row = document.createElement("span");
      row.className = "phone-line";
      const play = document.createElement("button");
      play.type = "button";
      play.className = "speaker";
      const heard = line.accent ? `${line.phrase} in ${line.accent}` : line.phrase;
      play.setAttribute("aria-label", `Play ${heard}`);
      play.innerHTML =
        '<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M11 5 6 9H3v6h3l5 4V5z"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/></svg>';
      play.addEventListener("click", () =>
        playPronunciation(line.phrase, line.phones, line.accent, play),
      );
      const phones = document.createElement("b");
      phones.textContent = line.phones;
      if (line.accent) {
        const name = document.createElement("em");
        name.textContent = line.accent;
        row.append(play, name, phones);
      } else {
        row.append(play, line.phrase, phones);
      }
      pronunciation.append(row);
    });
  } catch (error) {
    pronunciation.textContent = "The pronunciation could not be built from that wake word.";
  }
}

let currentAudio = null;

async function playPronunciation(word, phones, accent, button) {
  if (currentAudio) {
    currentAudio.pause();
    currentAudio = null;
  }
  button.disabled = true;
  button.setAttribute("aria-busy", "true");
  try {
    const query = new URLSearchParams({ word, phones });
    if (accent) query.set("accent", accent);
    const response = await fetch("/api/speak?" + query.toString());
    if (!response.ok) {
      const payload = await response.json();
      throw new Error(payload.error || "The pronunciation could not be played.");
    }
    const url = URL.createObjectURL(await response.blob());
    const audio = new Audio(url);
    currentAudio = audio;
    audio.addEventListener("ended", () => URL.revokeObjectURL(url));
    await audio.play();
  } catch (error) {
    showError(error.message || "The pronunciation could not be played.");
  } finally {
    button.disabled = false;
    button.removeAttribute("aria-busy");
  }
}

function addAccent() {
  const label = accentText.value.trim().replace(/\s+/g, " ");
  if (!label) return;
  const known = new Set(selectedAccents().map((item) => item.toLowerCase()));
  if (known.has(label.toLowerCase())) {
    accentText.value = "";
    return;
  }
  custom.push(label);
  accentText.value = "";
  renderCustom();
  schedulePronunciation();
}

function renderCustom() {
  customList.replaceChildren();
  custom.forEach((label, index) => {
    const item = document.createElement("li");
    item.className = "token";
    const name = document.createElement("span");
    name.textContent = label;
    const remove = document.createElement("button");
    remove.type = "button";
    remove.setAttribute("aria-label", `Remove ${label}`);
    remove.textContent = "×";
    remove.addEventListener("click", () => {
      custom.splice(index, 1);
      renderCustom();
      schedulePronunciation();
    });
    item.append(name, remove);
    customList.append(item);
  });
}

function selectedAccents() {
  const picked = presets
    .filter((button) => button.getAttribute("aria-pressed") === "true")
    .map((button) => button.dataset.accent);
  return picked.concat(custom);
}

function selectedFormats() {
  return [...document.querySelectorAll("[data-format]")]
    .filter((button) => button.getAttribute("aria-pressed") === "true")
    .map((button) => button.dataset.format);
}

function renderPlan() {
  const count = Math.max(0, Math.round(Number(samples.value) || 0));
  if (count === 0) {
    plan.textContent =
      "No generated wake-word clips. Similar-sounding lines and ordinary sentences are still spoken when you add your own recordings.";
    return;
  }
  const sentences = Math.max(1, Math.round(count * 0.3));
  plan.textContent = `${count} clips of the phrase, ${count} similar-sounding clips, and ${sentences} ordinary sentences.`;
}

function addFiles(list) {
  [...list].forEach((file) => {
    if (ownFiles.length >= 30) return;
    ownFiles.push(file);
  });
  renderFiles();
  renderPlan();
}

function renderFiles() {
  clipList.replaceChildren();
  ownFiles.forEach((file, index) => {
    const item = document.createElement("li");
    item.className = "token";
    const name = document.createElement("span");
    name.textContent = file.name;
    const remove = document.createElement("button");
    remove.type = "button";
    remove.setAttribute("aria-label", `Remove ${file.name}`);
    remove.textContent = "×";
    remove.addEventListener("click", () => {
      ownFiles.splice(index, 1);
      renderFiles();
    });
    item.append(name, remove);
    clipList.append(item);
  });
}

function showError(message) {
  formError.hidden = false;
  formError.textContent = message;
}

function hideError() {
  formError.hidden = true;
  formError.textContent = "";
}

function poll(id) {
  window.clearTimeout(polling);
  polling = window.setTimeout(async () => {
    try {
      const response = await fetch(`/api/jobs/${id}`);
      if (!response.ok) {
        submit.disabled = false;
        return;
      }
      const job = await response.json();
      showJob(job);
      if (job.phase === "done" || job.phase === "error") {
        submit.disabled = false;
        return;
      }
      poll(id);
    } catch (error) {
      showError("Lost the progress update. Refresh the page and start again if it stays quiet.");
      submit.disabled = false;
    }
  }, 700);
}

function showJob(job) {
  const samplesPercent = clamp(job.samples_percent);
  const trainPercent = clamp(job.train_percent);
  const finishing = job.phase === "training" && trainPercent >= 100 && !job.ready;
  const active = job.phase === "training" ? trainPercent : samplesPercent;
  meterNum.firstChild.textContent = String(job.phase === "done" ? 100 : active);
  meterMsg.textContent = finishing
    ? "Training is finished. The model is not ready until this wait closes."
    : job.message || "";
  phaseLabel.textContent = finishing ? "Finishing the file" : phaseName(job.phase);
  setBar("samples", samplesPercent, job.phase === "samples" || job.phase === "queued");
  setBar("train", trainPercent, job.phase === "training" && !finishing);
  showFinish(job, finishing);
  if (job.phase === "error" && job.error) showError(job.error);
  const downloads = document.querySelector("#downloads");
  downloads.replaceChildren();
  const files = job.files || [];
  downloads.hidden = files.length === 0;
  files.forEach((file) => {
    const link = document.createElement("a");
    link.href = file.href;
    link.textContent = `Download ${file.label}`;
    downloads.append(link);
  });
  const hasSmall = files.some((file) => file.id === "micro-tflite");
  if (job.phase === "done" && job.ready && !hasSmall) {
    const make = document.createElement("button");
    make.type = "button";
    make.className = "more";
    make.textContent = "Make the Micro TFLite file";
    make.addEventListener("click", () => makeSmall(job.id, make));
    const note = document.createElement("small");
    note.textContent =
      "Uses this standard model and the clips already spoken. A second training pass builds the small integer file.";
    downloads.hidden = false;
    downloads.append(make, note);
  }
  if (job.ready) document.querySelector("#meter").scrollIntoView({ block: "nearest" });
}

async function makeSmall(id, button) {
  button.disabled = true;
  hideError();
  try {
    const response = await fetch(`/api/jobs/${id}/micro`, { method: "POST" });
    const payload = await response.json();
    if (!response.ok) {
      showError(payload.error || "The small model did not start.");
      button.disabled = false;
      return;
    }
    submit.disabled = true;
    showJob(payload);
    poll(id);
  } catch (error) {
    showError("The page could not reach the trainer.");
    button.disabled = false;
  }
}

function showFinish(job, finishing) {
  const panel = document.querySelector("#phase-finish");
  if (!finishing) {
    panel.hidden = true;
    window.clearInterval(finishClock);
    finishClock = 0;
    if (job.phase === "done" || job.phase === "error") {
      sessionStorage.removeItem(`finish-${job.id}`);
      finishJob = "";
    }
    return;
  }
  if (finishJob !== job.id) {
    finishJob = job.id;
    const key = `finish-${job.id}`;
    const saved = Number(sessionStorage.getItem(key));
    if (!saved) sessionStorage.setItem(key, String(Date.now()));
  }
  panel.hidden = false;
  paintFinish(job.id);
  if (!finishClock) finishClock = window.setInterval(() => paintFinish(job.id), 1000);
}

function paintFinish(id) {
  const started = Number(sessionStorage.getItem(`finish-${id}`)) || Date.now();
  const elapsed = Math.max(0, Math.round((Date.now() - started) / 1000));
  const minutes = Math.floor(elapsed / 60);
  const seconds = String(elapsed % 60).padStart(2, "0");
  document.querySelector("#finish-wait").textContent = `${minutes}:${seconds}`;
  document.querySelector("#finish-note").textContent =
    `Training is at 100%. The threshold is being set and the file is being written. Waiting ${minutes} min ${seconds} sec.`;
}

function setBar(name, percent, active) {
  document.querySelector(`#${name}-pct`).textContent = `${percent}%`;
  document.querySelector(`#${name}-fill`).style.width = `${percent}%`;
  document.querySelector(`#phase-${name === "train" ? "training" : "samples"}`).classList.toggle(
    "is-active",
    active && percent < 100,
  );
}

function phaseName(phase) {
  if (phase === "samples") return "Speaking clips";
  if (phase === "training") return "Training";
  if (phase === "done") return "Ready";
  if (phase === "error") return "Stopped";
  if (phase === "queued") return "Waiting";
  return "Not started";
}

function clamp(value) {
  const number = Number(value) || 0;
  return Math.max(0, Math.min(100, Math.round(number)));
}

async function resumeVisibleJob() {
  try {
    const response = await fetch("/static/current-job.json", { cache: "no-store" });
    if (!response.ok) return;
    const payload = await response.json();
    if (!payload.id) return;
    submit.disabled = true;
    poll(payload.id);
  } catch (error) {
    /* The page still works when no training run is recorded. */
  }
}

resumeVisibleJob();
