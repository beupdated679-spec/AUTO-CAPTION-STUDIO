
import { pipeline } from
  "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2";

const $ = id => document.getElementById(id);

const videoInput = $("videoFile");
const video = $("previewVideo");
const overlay = $("captionOverlay");
const status = $("status");
const transcript = $("transcript");
const loadButton = $("loadEngine");
const transcribeButton = $("transcribeAudio");
const exportButton = $("exportVideo");
const downloadLink = $("downloadLink");

let model = null;
let videoURL = "";
let captionChunks = [];
let originalTranscript = "";
let busy = false;

function setStatus(message) {
  status.textContent = message;
}

function getSetting(id, fallback) {
  return $(id)?.value || fallback;
}

function updateStyle() {
  overlay.className =
    "pos-" + getSetting("captionPosition", "bottom") +
    " style-" + getSetting("captionStyle", "karaoke");

  const sizes = {
    small: "24px",
    medium: "34px",
    large: "46px"
  };

  overlay.style.fontSize =
    sizes[getSetting("fontSize", "medium")];

  overlay.style.fontFamily =
    getSetting("fontFamily", "Arial Black");
  overlay.style.fontWeight = "900";
  overlay.style.textAlign = "center";
  overlay.style.lineHeight = "1.5";
}

function normalizeChunks(result, duration) {
  const words = [];

  for (const item of result.chunks || []) {
    const timestamp = item.timestamp;

    if (
      !Array.isArray(timestamp) ||
      !Number.isFinite(timestamp[0]) ||
      !Number.isFinite(timestamp[1]) ||
      timestamp[1] <= timestamp[0]
    ) continue;

    const parts = (item.text || "")
      .trim()
      .split(/\s+/)
      .filter(Boolean);

    if (!parts.length) continue;

    const start = timestamp[0];
    const end = timestamp[1];
    const interval = (end - start) / parts.length;

    parts.forEach((text, i) => {
      words.push({
        text,
        start: start + interval * i,
        end: start + interval * (i + 1)
      });
    });
  }

  if (words.length) return words;

  const fallback = (result.text || "")
    .trim()
    .split(/\s+/)
    .filter(Boolean);

  return fallback.map((text, i) => ({
    text,
    start: duration * i / Math.max(fallback.length, 1),
    end: duration * (i + 1) / Math.max(fallback.length, 1)
  }));
}

function chunksFromEditedTranscript(text, duration) {
  const words = text.trim().split(/\s+/).filter(Boolean);

  return words.map((text, i) => ({
    text,
    start: duration * i / Math.max(words.length, 1),
    end: duration * (i + 1) / Math.max(words.length, 1)
  }));
}

function getCaptionState(time, chunks = captionChunks) {
  const index = chunks.findIndex(word =>
    time >= word.start && time < word.end
  );

  if (index === -1) {
    return { words: [], activeIndex: -1, progress: 0 };
  }

  let start = index;

  while (start > 0 && index - start < 4) {
    if (/[.!?]$/.test(chunks[start - 1].text)) break;
    start--;
  }

  const words = chunks.slice(start, index + 1);

  const current = chunks[index];

  return {
    words,
    activeIndex: words.length - 1,
    progress: Math.max(0, Math.min(
      1,
      (time - current.start) /
      Math.max(current.end - current.start, 0.001)
    ))
  };
}

function refreshPreviewCaption() {
  const state = getCaptionState(video.currentTime);

  overlay.replaceChildren();

  if (!state.words.length) {
    updateStyle();
    return;
  }

  const highlight = getSetting("highlightColor", "#ffe45e");

  state.words.forEach((word, index) => {
    const span = document.createElement("span");

    span.textContent = word.text + " ";
    span.style.display = "inline-block";
    span.style.margin = "0 3px";
    span.style.fontWeight = "900";
    span.style.transition = "transform 0.12s ease";

    if (index === state.activeIndex) {
      span.style.color = "#111";
      span.style.backgroundColor = highlight;
      span.style.borderRadius = "5px";
      span.style.padding = "2px 5px";
      span.style.transform = "scale(1.08)";
    } else {
      span.style.color = "#fff";
    }

    span.style.textShadow = "2px 3px 5px rgba(0,0,0,.9)";

    overlay.appendChild(span);
  });

  updateStyle();
}

videoInput.addEventListener("change", () => {
  const file = videoInput.files[0];
  if (!file) return;

  if (videoURL) URL.revokeObjectURL(videoURL);

  videoURL = URL.createObjectURL(file);
  video.src = videoURL;
  video.load();

  captionChunks = [];
  originalTranscript = "";
  transcript.value = "";
  overlay.textContent = "";
  downloadLink.hidden = true;

  setStatus("Video selected. Load the AI model.");
});

video.addEventListener("timeupdate", refreshPreviewCaption);
video.addEventListener("seeked", refreshPreviewCaption);

["captionStyle", "captionPosition", "fontSize",
 "fontFamily", "highlightColor"].forEach(id => {
  $(id)?.addEventListener("change", refreshPreviewCaption);
  $(id)?.addEventListener("input", refreshPreviewCaption);
});

loadButton.addEventListener("click", async () => {
  if (busy) return;

  try {
    busy = true;
    loadButton.disabled = true;

    setStatus("Loading AI speech model...");

    model = await pipeline(
      "automatic-speech-recognition",
      "onnx-community/whisper-tiny",
      { dtype: "q8" }
    );

    setStatus("AI model loaded successfully.");
  } catch (error) {
    setStatus("Model loading failed: " + error.message);
  } finally {
    busy = false;
    loadButton.disabled = false;
  }
});

transcribeButton.addEventListener("click", async () => {
  const file = videoInput.files[0];

  if (!file) return setStatus("Choose a video first.");
  if (!model) return setStatus("Load the AI model first.");
  if (busy) return;

  let audioContext;
  let audioVideo;
  let source;
  let processor;
  let silentGain;
  let finished = false;

  const samples = [];

  try {
    busy = true;
    transcribeButton.disabled = true;

    setStatus("Preparing video audio...");

    audioVideo = document.createElement("video");
    audioVideo.src = URL.createObjectURL(file);
    audioVideo.preload = "auto";
    audioVideo.playsInline = true;

    await new Promise((resolve, reject) => {
      audioVideo.onloadedmetadata = resolve;
      audioVideo.onerror = () =>
        reject(new Error("Could not read video."));
    });

    audioContext = new AudioContext();
    await audioContext.resume();

    source = audioContext.createMediaElementSource(audioVideo);
    processor = audioContext.createScriptProcessor(4096, 1, 1);
    silentGain = audioContext.createGain();
    silentGain.gain.value = 0;

    source.connect(processor);
    processor.connect(silentGain);
    silentGain.connect(audioContext.destination);

    processor.onaudioprocess = event => {
      if (!finished) {
        samples.push(
          new Float32Array(
            event.inputBuffer.getChannelData(0)
          )
        );
      }
    };

    setStatus("Extracting audio...");

    await audioVideo.play();

    await new Promise((resolve, reject) => {
      audioVideo.onended = resolve;
      audioVideo.onerror = () =>
        reject(new Error("Audio extraction failed."));
    });

    finished = true;

    const total = samples.reduce(
      (sum, part) => sum + part.length, 0
    );

    if (!total) throw new Error("No audio captured.");

    const combined = new Float32Array(total);
    let offset = 0;

    for (const part of samples) {
      combined.set(part, offset);
      offset += part.length;
    }

    const inputRate = audioContext.sampleRate;
    const rate = 16000;

    const output = new Float32Array(
      Math.floor(combined.length * rate / inputRate)
    );

    for (let i = 0; i < output.length; i++) {
      output[i] =
        combined[Math.floor(i * inputRate / rate)];
    }

    const language = $("language").value;

    const options = {
      sampling_rate: rate,
      return_timestamps: "word",
      chunk_length_s: 20,
      stride_length_s: 3
    };

    if (language !== "auto") {
      options.language = language;
    }

    setStatus("AI is recognizing individual words...");

    const result = await model(output, options);

    transcript.value = result.text || "";
    originalTranscript = transcript.value;

    captionChunks = normalizeChunks(
      result,
      audioVideo.duration || video.duration || 1
    );

    setStatus(
      captionChunks.length
        ? "Word-level captions generated successfully!"
        : "No captions found."
    );

    refreshPreviewCaption();

  } catch (error) {
    setStatus("Transcription failed: " + error.message);
  } finally {
    finished = true;

    if (processor) processor.disconnect();
    if (source) source.disconnect();

    if (audioContext && audioContext.state !== "closed") {
      await audioContext.close();
    }

    if (audioVideo) {
      const oldURL = audioVideo.src;
      audioVideo.pause();
      audioVideo.removeAttribute("src");
      audioVideo.load();

      if (oldURL.startsWith("blob:")) {
        URL.revokeObjectURL(oldURL);
      }
    }

    busy = false;
    transcribeButton.disabled = false;
  }
});

function drawCaption(ctx, state, width, height) {
  if (!state || !state.words.length) return;

  const style = getSetting("captionStyle", "karaoke");
  const position = getSetting("captionPosition", "bottom");
  const sizeChoice = getSetting("fontSize", "medium");
  const font = getSetting("fontFamily", "Arial Black");
  const highlight = getSetting("highlightColor", "#ffe45e");

  const fontSize = Math.max(
    18,
    Math.round(width * (
      sizeChoice === "small" ? 0.035 :
      sizeChoice === "large" ? 0.065 : 0.05
    ))
  );

  ctx.save();
  ctx.font = `900 ${fontSize}px "${font}"`;

  const gap = fontSize * 0.28;
  const maxWidth = width * 0.88;

  const lines = [];
  let line = [];
  let lineWidth = 0;

  state.words.forEach((word, index) => {
    const wordWidth = ctx.measureText(word.text).width;
    const extra = wordWidth + (line.length ? gap : 0);

    if (lineWidth + extra > maxWidth && line.length) {
      lines.push(line);
      line = [];
      lineWidth = 0;
    }

    line.push({ text: word.text, index, width: wordWidth });
    lineWidth += wordWidth + (line.length > 1 ? gap : 0);
  });

  if (line.length) lines.push(line);

  const lineHeight = fontSize * 1.5;
  const totalHeight = lines.length * lineHeight;

  let startY =
    position === "top" ? height * 0.12 :
    position === "middle" ? (height - totalHeight) / 2 :
    height * 0.84 - totalHeight;

  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.lineJoin = "round";

  lines.forEach((words, lineIndex) => {
    const totalWidth =
      words.reduce((sum, word) => sum + word.width, 0) +
      gap * (words.length - 1);

    let x = (width - totalWidth) / 2;
    const y = startY + lineIndex * lineHeight;

    words.forEach(word => {
      const active = word.index === state.activeIndex;

      if (active) {
        const padding = fontSize * 0.17;

        ctx.fillStyle = highlight;
        ctx.beginPath();
        ctx.roundRect(
          x - padding,
          y - fontSize * 0.65,
          word.width + padding * 2,
          fontSize * 1.3,
          fontSize * 0.16
        );
        ctx.fill();
      } else if (style === "boxed") {
        ctx.fillStyle = "rgba(0,0,0,.75)";
        ctx.fillRect(
          x - 3, y - fontSize * 0.65,
          word.width + 6, fontSize * 1.3
        );
      }

      ctx.save();

      if (active) {
        const scale = 1 + (state.progress || 0) * 0.08;
        ctx.translate(x + word.width / 2, y);
        ctx.scale(scale, scale);
        ctx.translate(-(x + word.width / 2), -y);
      }

      ctx.font = `900 ${fontSize}px "${font}"`;

      if (style !== "clean") {
        ctx.lineWidth = fontSize * 0.12;
        ctx.strokeStyle = "#000";
        ctx.strokeText(word.text, x, y);
      }

      ctx.shadowColor =
        style === "neon" ? "#00eaff" : "transparent";
      ctx.shadowBlur =
        style === "neon" ? fontSize * 0.4 : 0;

      ctx.fillStyle = active ? "#111" : "#fff";
      ctx.fillText(word.text, x, y);

      ctx.restore();

      x += word.width + gap;
    });
  });

  ctx.restore();
}

function getExportChunks(duration) {
  const edited = transcript.value.trim();

  if (!edited) return [];

  if (edited !== originalTranscript) {
    return chunksFromEditedTranscript(edited, duration);
  }

  return captionChunks;
}

exportButton.addEventListener("click", async () => {
  const file = videoInput.files[0];

  if (!file) return setStatus("Choose a video first.");
  if (!transcript.value.trim()) {
    return setStatus("Generate captions first.");
  }
  if (busy) return;

  const supportedType = [
    "video/webm;codecs=vp9,opus",
    "video/webm;codecs=vp8,opus",
    "video/webm"
  ].find(type => MediaRecorder.isTypeSupported(type));

  if (!supportedType) {
    return setStatus("WebM recording is not supported.");
  }

  let exportVideo;
  let audioContext;
  let source;
  let canvasStream;
  let combinedStream;
  let recorder;
  let animationId;
  let finished = false;

  const parts = [];

  try {
    busy = true;
    exportButton.disabled = true;
    downloadLink.hidden = true;

    setStatus("Preparing video export...");

    exportVideo = document.createElement("video");
    exportVideo.src = URL.createObjectURL(file);
    exportVideo.playsInline = true;
    exportVideo.preload = "auto";

    await new Promise((resolve, reject) => {
      exportVideo.onloadedmetadata = resolve;
      exportVideo.onerror = () =>
        reject(new Error("Could not open video."));
    });

    const width = exportVideo.videoWidth || 1280;
    const height = exportVideo.videoHeight || 720;

    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;

    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Canvas unavailable.");

    const chunks = getExportChunks(exportVideo.duration);

    audioContext = new AudioContext();
    await audioContext.resume();

    source = audioContext.createMediaElementSource(exportVideo);

    const audioDestination =
      audioContext.createMediaStreamDestination();

    source.connect(audioDestination);

    canvasStream = canvas.captureStream(30);

    combinedStream = new MediaStream([
      ...canvasStream.getVideoTracks(),
      ...audioDestination.stream.getAudioTracks()
    ]);

    recorder = new MediaRecorder(combinedStream, {
      mimeType: supportedType
    });

    recorder.ondataavailable = event => {
      if (event.data && event.data.size) {
        parts.push(event.data);
      }
    };

    const recorderDone = new Promise((resolve, reject) => {
      recorder.onstop = resolve;
      recorder.onerror = () =>
        reject(new Error("Recording failed."));
    });

    const drawFrame = () => {
      if (finished) return;

      ctx.drawImage(exportVideo, 0, 0, width, height);

      const state = getCaptionState(
        exportVideo.currentTime,
        chunks
      );

      drawCaption(ctx, state, width, height);

      animationId = requestAnimationFrame(drawFrame);
    };

    recorder.start(1000);
    drawFrame();

    setStatus("Exporting video. Keep this page open...");

    await exportVideo.play();

    await new Promise((resolve, reject) => {
      exportVideo.onended = resolve;
      exportVideo.onerror = () =>
        reject(new Error("Video playback failed."));
    });

    finished = true;
    cancelAnimationFrame(animationId);

    recorder.stop();
    await recorderDone;

    const blob = new Blob(parts, { type: supportedType });

    if (!blob.size) throw new Error("Exported video is empty.");

    const downloadURL = URL.createObjectURL(blob);

    downloadLink.href = downloadURL;
    downloadLink.download = "captioned-video.webm";
    downloadLink.textContent = "Download captioned video";
    downloadLink.hidden = false;

    setStatus("Export complete! Download your video.");

  } catch (error) {
    finished = true;

    if (animationId) cancelAnimationFrame(animationId);

    if (recorder && recorder.state !== "inactive") {
      try { recorder.stop(); } catch {}
    }

    setStatus("Export failed: " + error.message);

  } finally {
    finished = true;

    if (exportVideo) {
      const oldURL = exportVideo.src;
      exportVideo.pause();
      exportVideo.removeAttribute("src");
      exportVideo.load();

      if (oldURL.startsWith("blob:")) {
        URL.revokeObjectURL(oldURL);
      }
    }

    if (audioContext && audioContext.state !== "closed") {
      await audioContext.close();
    }

    if (combinedStream) {
      combinedStream.getTracks().forEach(track => track.stop());
    }

    if (canvasStream) {
      canvasStream.getTracks().forEach(track => track.stop());
    }

    busy = false;
    exportButton.disabled = false;
  }
});

updateStyle();
  
