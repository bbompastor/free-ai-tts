/**
 * PureTTS Native Piper VITS ONNX Engine
 * Runs genuine native neural voices (Arabic, German, Russian, Turkish, Indonesian)
 * 100% client-side inside a Web Worker using eSpeak-NG WASM + ONNX Runtime Web.
 *
 * Key engineering choices:
 * - Zero COOP/COEP SharedArrayBuffer requirement (single-threaded WASM fallback on GitHub Pages)
 * - Persistent Cache API storage with graceful in-memory fallback (works in Safari Private Mode)
 * - Session caching (loads each ~60 MB ONNX model once per voice, not per chunk)
 * - Multi-sentence print collection (never drops 2nd+ sentences in a chunk)
 * - Exact config.phoneme_id_map compatibility across Piper v1.0 / v1.2 / v1.3 / v1.5 models
 * - Native neural speaking speed control via VITS length_scale
 */

const HF_PIPER_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main";
const ORT_WASM_BASE = "https://cdnjs.cloudflare.com/ajax/libs/onnxruntime-web/1.18.0/";
const PIPER_WASM_BASE = "https://cdn.jsdelivr.net/npm/@diffusionstudio/piper-wasm@1.0.0/build/piper_phonemize";
const PIPER_PHONEMIZE_ESM = "https://cdn.jsdelivr.net/npm/@diffusionstudio/vits-web@1.0.3/dist/piper-DeOu3H9E.js/+esm";
const ORT_ESM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/+esm";
const PIPER_CACHE_NAME = "puretts-piper-voices-v1";

/**
 * Canonical native Piper VITS voices hosted on rhasspy/piper-voices.
 */
export const PIPER_VOICES = {
  // 🇸🇦 Arabic (Modern Standard & Classical — العربية)
  ar_kareem: {
    id: "ar_JO-kareem-medium",
    path: "ar/ar_JO/kareem/medium/ar_JO-kareem-medium.onnx",
    lang: "ar",
    label: "Arabic · Kareem",
    sizeMB: 60
  },
  ar_clartts: {
    id: "ar_JO-clartts-medium",
    path: "ar/ar_JO/clartts/medium/ar_JO-clartts-medium.onnx",
    lang: "ar",
    label: "Arabic Classical · Tariq",
    sizeMB: 60
  },

  // 🇩🇪 German (Hochdeutsch — Deutsch)
  de_kerstin: {
    id: "de_DE-kerstin-medium",
    path: "de/de_DE/kerstin/medium/de_DE-kerstin-medium.onnx",
    lang: "de",
    label: "German · Kerstin",
    sizeMB: 60
  },
  de_thorsten: {
    id: "de_DE-thorsten-medium",
    path: "de/de_DE/thorsten/medium/de_DE-thorsten-medium.onnx",
    lang: "de",
    label: "German · Thorsten",
    sizeMB: 60
  },
  de_thorsten_hd: {
    id: "de_DE-thorsten-high",
    path: "de/de_DE/thorsten/high/de_DE-thorsten-high.onnx",
    lang: "de",
    label: "German Studio HD · Thorsten",
    sizeMB: 109
  },

  // 🇷🇺 Russian (Русский)
  ru_irina: {
    id: "ru_RU-irina-medium",
    path: "ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx",
    lang: "ru",
    label: "Russian · Irina",
    sizeMB: 60
  },
  ru_dmitri: {
    id: "ru_RU-dmitri-medium",
    path: "ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium.onnx",
    lang: "ru",
    label: "Russian · Dmitri",
    sizeMB: 60
  },
  ru_denis: {
    id: "ru_RU-denis-medium",
    path: "ru/ru_RU/denis/medium/ru_RU-denis-medium.onnx",
    lang: "ru",
    label: "Russian · Denis",
    sizeMB: 60
  },
  ru_ruslan: {
    id: "ru_RU-ruslan-medium",
    path: "ru/ru_RU/ruslan/medium/ru_RU-ruslan-medium.onnx",
    lang: "ru",
    label: "Russian · Ruslan",
    sizeMB: 60
  },

  // 🇹🇷 Turkish (Türkçe)
  tr_dfki: {
    id: "tr_TR-dfki-medium",
    path: "tr/tr_TR/dfki/medium/tr_TR-dfki-medium.onnx",
    lang: "tr",
    label: "Turkish · Kerem",
    sizeMB: 60
  },

  // 🇮🇩 Indonesian (Bahasa Indonesia)
  id_news: {
    id: "id_ID-news_tts-medium",
    path: "id/id_ID/news_tts/medium/id_ID-news_tts-medium.onnx",
    lang: "id",
    label: "Indonesian · Putri",
    sizeMB: 60
  },

  // 🇵🇹 European Portuguese (Portugal — Native Piper PT-PT)
  pt_tugao: {
    id: "pt_PT-tugao-medium",
    path: "pt/pt_PT/tug%C3%A3o/medium/pt_PT-tug%C3%A3o-medium.onnx",
    lang: "pt",
    label: "Portuguese Portugal · Miguel",
    sizeMB: 60
  }
};

/**
 * Backward-compatible aliases so legacy saved voice IDs or cached HTML pages
 * automatically upgrade to genuine native Piper voices.
 */
const PIPER_VOICE_ALIASES = {
  ar_layla: "ar_kareem",
  ar_omar: "ar_kareem",
  ar_tariq: "ar_clartts",
  de_hanna: "de_kerstin",
  de_lukas: "de_thorsten",
  de_markus: "de_thorsten_hd",
  ru_elena: "ru_irina",
  tr_elif: "tr_dfki",
  tr_emre: "tr_dfki",
  id_putri: "id_news",
  id_budi: "id_news"
};

export function resolvePiperVoice(voiceId) {
  if (!voiceId) return null;
  const canonical = PIPER_VOICE_ALIASES[voiceId] || voiceId;
  return PIPER_VOICES[canonical] || null;
}

export function isPiperVoice(voiceId) {
  return !!resolvePiperVoice(voiceId);
}

// Lazy-loaded runtime singletons
let ortModule = null;
let piperPhonemizeModule = null;

// Active ONNX session cache (keep 1 Piper session resident at a time to conserve mobile RAM)
let activeModelId = null;
let activeSession = null;
let activeConfig = null;

// In-memory cache for tiny JSON configs & downloaded WASM/data resilience
const configMemoryCache = new Map();

async function ensureRuntimes(onProgress) {
  if (!piperPhonemizeModule || !ortModule) {
    onProgress?.({
      status: "loading",
      percent: 5,
      message: "Loading native Piper neural runtime & eSpeak-NG phonemizer..."
    });
  }

  if (!piperPhonemizeModule) {
    piperPhonemizeModule = await import(PIPER_PHONEMIZE_ESM);
  }
  if (!ortModule) {
    ortModule = await import(ORT_ESM);
    const ort = ortModule.default || ortModule;
    if (ort?.env?.wasm) {
      // Safe on GitHub Pages without COOP/COEP headers (SharedArrayBuffer requires crossOriginIsolated)
      ort.env.wasm.numThreads =
        typeof self !== "undefined" && self.crossOriginIsolated
          ? Math.min(4, navigator.hardwareConcurrency || 2)
          : 1;
      ort.env.wasm.wasmPaths = ORT_WASM_BASE;
      ort.env.wasm.proxy = false;
    }
  }
  return {
    ort: ortModule.default || ortModule,
    createPiperPhonemize: piperPhonemizeModule.createPiperPhonemize
  };
}

async function openPiperCache() {
  try {
    if (typeof caches !== "undefined") {
      return await caches.open(PIPER_CACHE_NAME);
    }
  } catch (e) {
    // Safari Private Mode or restricted context: continue without persistent cache
  }
  return null;
}

/**
 * Fetches a file from Cache Storage or network with streaming byte-level progress.
 */
async function fetchCachedArrayBuffer(url, onByteProgress) {
  const cache = await openPiperCache();
  if (cache) {
    try {
      const cached = await cache.match(url);
      if (cached && cached.ok) {
        return await cached.arrayBuffer();
      }
    } catch (e) {
      // Ignore cache read errors
    }
  }

  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to download voice asset (${response.status}): ${url}`);
  }

  const contentLength = parseInt(response.headers.get("Content-Length") || "0", 10);
  const contentType = response.headers.get("Content-Type") || "application/octet-stream";

  let arrayBuffer;
  if (response.body && typeof response.body.getReader === "function" && onByteProgress) {
    const reader = response.body.getReader();
    const chunks = [];
    let loaded = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      onByteProgress(loaded, contentLength);
    }
    const merged = new Uint8Array(loaded);
    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.byteLength;
    }
    arrayBuffer = merged.buffer;
  } else {
    arrayBuffer = await response.arrayBuffer();
  }

  if (cache) {
    try {
      const cacheResponse = new Response(arrayBuffer.slice(0), {
        status: 200,
        headers: { "Content-Type": contentType }
      });
      await cache.put(url, cacheResponse);
    } catch (e) {
      // Quota exceeded or restricted storage: ignore, we still have arrayBuffer in RAM
    }
  }

  return arrayBuffer;
}

async function getOrLoadPiperModel(voiceMeta, onProgress) {
  if (activeModelId === voiceMeta.id && activeSession && activeConfig) {
    return { session: activeSession, config: activeConfig };
  }

  const { ort } = await ensureRuntimes(onProgress);

  const onnxUrl = `${HF_PIPER_BASE}/${voiceMeta.path}`;
  const jsonUrl = `${onnxUrl}.json`;

  // 1. Load model config (.onnx.json)
  let config = configMemoryCache.get(voiceMeta.id);
  if (!config) {
    const configBuf = await fetchCachedArrayBuffer(jsonUrl);
    const configText = new TextDecoder("utf-8").decode(configBuf);
    config = JSON.parse(configText);
    configMemoryCache.set(voiceMeta.id, config);
  }

  // 2. Load ONNX weights (.onnx) with live percentage progress
  let lastReportedPct = -1;
  onProgress?.({
    status: "loading",
    percent: 8,
    message: `Loading native ${voiceMeta.label} voice (~${voiceMeta.sizeMB} MB, cached locally)...`
  });

  const modelBuffer = await fetchCachedArrayBuffer(onnxUrl, (loaded, total) => {
    const denom = total > 0 ? total : voiceMeta.sizeMB * 1024 * 1024;
    const pct = Math.min(92, Math.max(8, Math.round(8 + (loaded / denom) * 84)));
    if (pct !== lastReportedPct) {
      lastReportedPct = pct;
      const loadedMB = (loaded / (1024 * 1024)).toFixed(1);
      const totalMB = (denom / (1024 * 1024)).toFixed(0);
      onProgress?.({
        status: "loading",
        percent: pct,
        message: `Downloading native ${voiceMeta.label} voice (${loadedMB} / ${totalMB} MB)...`
      });
    }
  });

  // Release any previous Piper session before allocating the new one
  if (activeSession && typeof activeSession.release === "function") {
    try {
      await activeSession.release();
    } catch (e) {
      // Ignore release errors
    }
  }
  activeSession = null;
  activeModelId = null;
  activeConfig = null;

  onProgress?.({
    status: "loading",
    percent: 95,
    message: `Initializing ${voiceMeta.label} neural model...`
  });

  const session = await ort.InferenceSession.create(new Uint8Array(modelBuffer), {
    executionProviders: ["wasm"]
  });

  activeModelId = voiceMeta.id;
  activeSession = session;
  activeConfig = config;

  onProgress?.({
    status: "ready",
    percent: 100,
    message: `Native ${voiceMeta.label} voice ready!`
  });

  return { session, config };
}

/**
 * Cleans Markdown formatting, emojis, and raw symbols so eSpeak-NG reads natural speech
 * instead of pronouncing "hash", "asterisk", or "vertical bar".
 */
function sanitizeTextForPiper(rawText, lang) {
  let t = (rawText || "").trim();
  if (!t) return "";

  // Strip Markdown headings, bold/italic markers, code ticks, blockquotes
  t = t
    .replace(/^\s{0,3}#{1,6}\s+/gm, "")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/\*([^*\n]+)\*/g, "$1")
    .replace(/__([^_]+)__/g, "$1")
    .replace(/`+([^`]+)`+/g, "$1")
    .replace(/^\s*>\s+/gm, "");

  // Convert Markdown bullets and pipe separators into natural spoken pauses
  const commaSep = lang === "ar" ? "، " : ", ";
  t = t
    .replace(/\s*\|\s*/g, commaSep)
    .replace(/^\s*[-•●▪▫–—]\s+/gm, "")
    .replace(/\s+[-–—]\s+/g, commaSep);

  // Strip emojis & pictographs so eSpeak doesn't spell out Unicode descriptions
  try {
    t = t.replace(/\p{Extended_Pictographic}/gu, " ");
  } catch (e) {
    // Older regex engine fallback
  }

  // Collapse whitespace
  t = t.replace(/\s+/g, " ").trim();
  return t;
}

/**
 * Converts a phoneme string array into Piper phoneme IDs using the model's exact phoneme_id_map,
 * or sanitizes precomputed phoneme_ids to stay strictly within config.num_symbols.
 */
function mapSentenceToPhonemeIds(parsedLine, config) {
  const pmap = config.phoneme_id_map || {};
  const maxSymbols = config.num_symbols || 256;
  const bosId = (pmap["^"] && pmap["^"][0]) ?? 1;
  const eosId = (pmap["$"] && pmap["$"][0]) ?? 2;
  const padId = (pmap["_"] && pmap["_"][0]) ?? 0;

  // Prefer mapping from raw IPA phonemes if present, guaranteeing 100% version fidelity
  if (Array.isArray(parsedLine.phonemes) && parsedLine.phonemes.length > 0 && Object.keys(pmap).length > 0) {
    const ids = [bosId];
    for (const ph of parsedLine.phonemes) {
      const mapped = pmap[ph];
      if (mapped && mapped.length > 0) {
        for (const id of mapped) {
          if (id >= 0 && id < maxSymbols) {
            ids.push(id);
          }
        }
        ids.push(padId);
      } else if (ph.length > 1) {
        // Fallback: split multi-char phoneme (e.g. diphthong) into individual IPA chars
        for (const ch of ph) {
          const sub = pmap[ch];
          if (sub && sub.length > 0) {
            for (const id of sub) {
              if (id >= 0 && id < maxSymbols) ids.push(id);
            }
            ids.push(padId);
          }
        }
      }
    }
    ids.push(eosId);
    return ids;
  }

  // Otherwise use piper_phonemize's precomputed phoneme_ids, safely bounded by num_symbols
  if (Array.isArray(parsedLine.phoneme_ids) && parsedLine.phoneme_ids.length > 0) {
    return parsedLine.phoneme_ids.filter((id) => Number.isInteger(id) && id >= 0 && id < maxSymbols);
  }

  return [];
}

/**
 * Runs eSpeak-NG WASM phonemizer and collects ALL sentence phoneme_id sequences
 * (never dropping 2nd+ sentences in a multi-sentence chunk).
 */
async function phonemizeText(text, config) {
  const { createPiperPhonemize } = await ensureRuntimes();
  const espeakVoice = config.espeak?.voice || "en-us";
  const inputJson = JSON.stringify([{ text }]);

  const printedLines = [];
  const errLines = [];

  const mod = await createPiperPhonemize({
    print: (line) => {
      if (line && typeof line === "string" && line.trim().startsWith("{")) {
        printedLines.push(line.trim());
      }
    },
    printErr: (err) => {
      if (err) errLines.push(String(err));
    },
    locateFile: (file) => {
      if (file.endsWith(".wasm")) return `${PIPER_WASM_BASE}.wasm`;
      if (file.endsWith(".data")) return `${PIPER_WASM_BASE}.data`;
      return file;
    }
  });

  mod.callMain([
    "-l",
    espeakVoice,
    "--input",
    inputJson,
    "--espeak_data",
    "/espeak-ng-data"
  ]);

  const sentenceIdLists = [];
  for (const line of printedLines) {
    try {
      const parsed = JSON.parse(line);
      const ids = mapSentenceToPhonemeIds(parsed, config);
      if (ids.length > 2) {
        sentenceIdLists.push(ids);
      }
    } catch (e) {
      // Skip non-JSON diagnostic lines
    }
  }

  if (sentenceIdLists.length === 0 && errLines.length > 0) {
    throw new Error(`Piper phonemizer error: ${errLines.join(" ")}`);
  }

  return sentenceIdLists;
}

/**
 * Preloads the Piper ONNX model and runtime for a given voice ID.
 */
export async function preloadPiperVoice(voiceId, onProgress) {
  const voiceMeta = resolvePiperVoice(voiceId);
  if (!voiceMeta) {
    throw new Error(`Unknown Piper voice: ${voiceId}`);
  }
  await getOrLoadPiperModel(voiceMeta, onProgress);
  return voiceMeta;
}

/**
 * Synthesizes a text chunk with a native Piper VITS ONNX model.
 * Returns { audio: Float32Array, sampling_rate: number } matching Kokoro's return contract.
 */
export async function generatePiperChunk(text, voiceId, speedValue = 1.0, onProgress) {
  const voiceMeta = resolvePiperVoice(voiceId);
  if (!voiceMeta) {
    throw new Error(`Unknown Piper voice: ${voiceId}`);
  }

  const { ort } = await ensureRuntimes(onProgress);
  const { session, config } = await getOrLoadPiperModel(voiceMeta, onProgress);

  const cleaned = sanitizeTextForPiper(text, voiceMeta.lang);
  const sampleRate = config.audio?.sample_rate || 22050;
  if (!cleaned) {
    return { audio: new Float32Array(0), sampling_rate: sampleRate };
  }

  const sentenceIdLists = await phonemizeText(cleaned, config);
  if (sentenceIdLists.length === 0) {
    return { audio: new Float32Array(0), sampling_rate: sampleRate };
  }

  const noiseScale = config.inference?.noise_scale ?? 0.667;
  const baseLengthScale = config.inference?.length_scale ?? 1.0;
  const lengthScale = baseLengthScale / Math.max(0.5, Math.min(2.0, speedValue || 1.0));
  const noiseW = config.inference?.noise_w ?? 0.8;
  const hasSpeakers = config.speaker_id_map && Object.keys(config.speaker_id_map).length > 0;
  const speakerId = voiceMeta.speakerId || 0;

  const pcmParts = [];
  const interSentencePause = new Float32Array(Math.round(sampleRate * 0.14));

  for (let s = 0; s < sentenceIdLists.length; s++) {
    const ids = sentenceIdLists[s];
    const inputTensor = new ort.Tensor(
      "int64",
      BigInt64Array.from(ids, (n) => BigInt(n)),
      [1, ids.length]
    );
    const lengthsTensor = new ort.Tensor(
      "int64",
      BigInt64Array.from([BigInt(ids.length)]),
      [1]
    );
    const scalesTensor = new ort.Tensor(
      "float32",
      new Float32Array([noiseScale, lengthScale, noiseW]),
      [3]
    );

    const feeds = {
      input: inputTensor,
      input_lengths: lengthsTensor,
      scales: scalesTensor
    };
    if (hasSpeakers) {
      feeds.sid = new ort.Tensor("int64", BigInt64Array.from([BigInt(speakerId)]), [1]);
    }

    const results = await session.run(feeds);
    const outTensor = results.output || Object.values(results)[0];
    if (outTensor?.data && outTensor.data.length > 0) {
      // Clone float data out of WASM heap so subsequent inference calls cannot overwrite it
      pcmParts.push(new Float32Array(outTensor.data));
      if (s < sentenceIdLists.length - 1) {
        pcmParts.push(interSentencePause);
      }
    }
  }

  let finalPcm;
  if (pcmParts.length === 0) {
    return { audio: new Float32Array(0), sampling_rate: sampleRate };
  } else if (pcmParts.length === 1) {
    finalPcm = pcmParts[0];
  } else {
    const totalLen = pcmParts.reduce((acc, part) => acc + part.length, 0);
    finalPcm = new Float32Array(totalLen);
    let offset = 0;
    for (const part of pcmParts) {
      finalPcm.set(part, offset);
      offset += part.length;
    }
  }

  // Gentle loudness normalization so quieter Piper models (e.g. Turkish DFKI, Arabic) match Kokoro studio levels
  let peak = 0;
  for (let i = 0; i < finalPcm.length; i++) {
    const a = Math.abs(finalPcm[i]);
    if (a > peak) peak = a;
  }
  if (peak > 0.01 && peak < 0.72) {
    const gain = Math.min(3.2, 0.76 / peak);
    for (let i = 0; i < finalPcm.length; i++) {
      finalPcm[i] = Math.max(-0.98, Math.min(0.98, finalPcm[i] * gain));
    }
  }

  return { audio: finalPcm, sampling_rate: sampleRate };
}
