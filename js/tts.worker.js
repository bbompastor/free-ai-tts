/**
 * OpenVoice TTS Worker
 * Runs Kokoro-82M ONNX model client-side in an isolated Web Worker.
 * Supports US/UK English + European Portuguese (Portugal, pt-PT) with native client-side G2P IPA phonemization.
 * Handles automatic text chunking and seamless WAV concatenation.
 */
import { KokoroTTS } from "https://cdn.jsdelivr.net/npm/kokoro-js@1.2.1/dist/kokoro.web.js";
import { phonemize as espeakPhonemize } from "https://cdn.jsdelivr.net/npm/phonemizer@1.2.1/dist/phonemizer.min.js";

let ttsInstance = null;
let currentDtype = null;
let currentDevice = null;

// Native Piper VITS ONNX voice IDs (Arabic, German, Russian, Turkish, Indonesian) + legacy aliases.
// Loaded lazily via ./piper-engine.js ONLY when a user selects one of these languages.
const PIPER_VOICE_IDS = new Set([
  // Arabic (ar_JO)
  "ar_kareem", "ar_clartts", "ar_layla", "ar_omar", "ar_tariq",
  // German (de_DE)
  "de_kerstin", "de_thorsten", "de_thorsten_hd", "de_hanna", "de_lukas", "de_markus",
  // Russian (ru_RU)
  "ru_irina", "ru_dmitri", "ru_denis", "ru_ruslan", "ru_elena",
  // Turkish (tr_TR)
  "tr_dfki", "tr_elif", "tr_emre",
  // Indonesian (id_ID)
  "id_news", "id_putri", "id_budi",
  // European Portuguese Native Piper (pt_PT)
  "pt_tugao"
]);

let piperEnginePromise = null;
function isPiperVoiceId(voiceId) {
  return !!voiceId && PIPER_VOICE_IDS.has(voiceId);
}
function getPiperEngine() {
  if (!piperEnginePromise) {
    piperEnginePromise = import("./piper-engine.js?v=2");
  }
  return piperEnginePromise;
}

/**
 * Simple linear PCM resampler used only when a multi-speaker script mixes
 * Piper (22,050 Hz) and Kokoro (24,000 Hz) voices in the same job.
 */
function resampleFloat32(pcm, fromRate, toRate) {
  if (!pcm || pcm.length === 0 || !fromRate || !toRate || fromRate === toRate) {
    return pcm;
  }
  const ratio = fromRate / toRate;
  const outLen = Math.max(1, Math.round(pcm.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const srcIdx = i * ratio;
    const i0 = Math.floor(srcIdx);
    const i1 = Math.min(i0 + 1, pcm.length - 1);
    const frac = srcIdx - i0;
    out[i] = pcm[i0] * (1 - frac) + pcm[i1] * frac;
  }
  return out;
}

const STYLE_DIM = 256;
const VOICE_URLS = [
  "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/voices",
  "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX-timestamped/resolve/main/voices"
];

// Map multilingual voice IDs (pt-PT, pt-BR, es-ES, es-419, fr-FR, it-IT, hi-IN, ja-JP, zh-CN) to Kokoro v1.0 voice embedding files
const PORTUGUESE_VOICE_MAP = {
  // 🇵🇹 European Portuguese (Portugal)
  pt_dora: { bin: "pf_dora", lang: "pt-PT" },
  pt_alex: { bin: "pm_alex", lang: "pt-PT" },
  pt_santa: { bin: "pm_santa", lang: "pt-PT" },
  // 🇧🇷 Brazilian Portuguese (Brasil)
  ptbr_dora: { bin: "pf_dora", lang: "pt-BR" },
  ptbr_alex: { bin: "pm_alex", lang: "pt-BR" },
  ptbr_santa: { bin: "pm_santa", lang: "pt-BR" },
  pf_dora: { bin: "pf_dora", lang: "pt-BR" },
  pm_alex: { bin: "pm_alex", lang: "pt-BR" },
  pm_santa: { bin: "pm_santa", lang: "pt-BR" },
  // 🇪🇸 Spanish (Spain — Castilian)
  es_dora: { bin: "ef_dora", lang: "es-ES" },
  es_alex: { bin: "em_alex", lang: "es-ES" },
  es_santa: { bin: "em_santa", lang: "es-ES" },
  // 🇲🇽 Spanish (Latin America)
  esla_dora: { bin: "ef_dora", lang: "es-419" },
  esla_alex: { bin: "em_alex", lang: "es-419" },
  esla_santa: { bin: "em_santa", lang: "es-419" },
  ef_dora: { bin: "ef_dora", lang: "es-419" },
  em_alex: { bin: "em_alex", lang: "es-419" },
  em_santa: { bin: "em_santa", lang: "es-419" },
  // 🇫🇷 French (France)
  ff_siwis: { bin: "ff_siwis", lang: "fr-FR" },
  // 🇮🇹 Italian (Italy)
  if_sara: { bin: "if_sara", lang: "it-IT" },
  im_nicola: { bin: "im_nicola", lang: "it-IT" },
  // 🇮🇳 Hindi (India)
  hf_alpha: { bin: "hf_alpha", lang: "hi-IN" },
  hf_beta: { bin: "hf_beta", lang: "hi-IN" },
  hm_omega: { bin: "hm_omega", lang: "hi-IN" },
  hm_psi: { bin: "hm_psi", lang: "hi-IN" },
  // 🇯🇵 Japanese (Japan)
  jf_alpha: { bin: "jf_alpha", lang: "ja-JP" },
  jf_gongitsune: { bin: "jf_gongitsune", lang: "ja-JP" },
  jf_nezumi: { bin: "jf_nezumi", lang: "ja-JP" },
  jf_tebukuro: { bin: "jf_tebukuro", lang: "ja-JP" },
  jm_kumo: { bin: "jm_kumo", lang: "ja-JP" },
  // 🇨🇳 Mandarin Chinese (China)
  zf_xiaobei: { bin: "zf_xiaobei", lang: "zh-CN" },
  zf_xiaoni: { bin: "zf_xiaoni", lang: "zh-CN" },
  zf_xiaoxiao: { bin: "zf_xiaoxiao", lang: "zh-CN" },
  zf_xiaoyi: { bin: "zf_xiaoyi", lang: "zh-CN" },
  zm_yunjian: { bin: "zm_yunjian", lang: "zh-CN" },
  zm_yunxi: { bin: "zm_yunxi", lang: "zh-CN" },
  zm_yunxia: { bin: "zm_yunxia", lang: "zh-CN" },
  zm_yunyang: { bin: "zm_yunyang", lang: "zh-CN" },
  // 🇩🇪 German (Deutschland / DACH)
  de_hanna: { bin: "bf_emma", lang: "de-DE" },
  de_lukas: { bin: "bm_lewis", lang: "de-DE" },
  de_markus: { bin: "bm_george", lang: "de-DE" },
  // 🇵🇰 Urdu (Pakistan — اردو & Roman Urdu)
  ur_ayesha: { bin: "hf_alpha", lang: "ur-PK" },
  ur_hamza: { bin: "hm_omega", lang: "ur-PK" },
  ur_bilal: { bin: "hm_psi", lang: "ur-PK" },
  // 🇸🇦 Arabic (Standard & Gulf/Maghreb — العربية)
  ar_layla: { bin: "if_sara", lang: "ar-SA" },
  ar_omar: { bin: "im_nicola", lang: "ar-SA" },
  ar_tariq: { bin: "am_adam", lang: "ar-SA" },
  // 🇮🇩 Indonesian / Malay (Bahasa Indonesia & Melayu)
  id_putri: { bin: "af_bella", lang: "id-ID" },
  id_budi: { bin: "am_michael", lang: "id-ID" },
  // 🇹🇷 Turkish (Türkiye — Türkçe)
  tr_elif: { bin: "if_sara", lang: "tr-TR" },
  tr_emre: { bin: "im_nicola", lang: "tr-TR" },
  // 🇷🇺 Russian (Русский)
  ru_elena: { bin: "bf_emma", lang: "ru-RU" },
  ru_dmitri: { bin: "bm_george", lang: "ru-RU" }
};

const customVoiceMemoryCache = new Map();

/**
 * Fetches and caches a 256-dim Kokoro voice style binary (.bin) for multilingual voices.
 */
async function getCustomVoiceData(binName) {
  if (customVoiceMemoryCache.has(binName)) {
    return customVoiceMemoryCache.get(binName);
  }

  let cache = null;
  try {
    if (typeof caches !== "undefined") {
      cache = await caches.open("kokoro-voices-v1");
    }
  } catch (e) {
    // Ignore Cache Storage errors in restricted contexts
  }

  for (const baseUrl of VOICE_URLS) {
    const url = `${baseUrl}/${binName}.bin`;
    try {
      let response = cache ? await cache.match(url) : null;
      if (!response) {
        response = await fetch(url);
        if (response.ok && cache) {
          await cache.put(url, response.clone());
        }
      }
      if (response && response.ok) {
        const buffer = await response.arrayBuffer();
        const floatArray = new Float32Array(buffer);
        customVoiceMemoryCache.set(binName, floatArray);
        return floatArray;
      }
    } catch (err) {
      console.warn(`Voice fetch attempt failed for ${url}:`, err);
    }
  }

  throw new Error(`Could not load Portuguese voice embedding (${binName}.bin).`);
}

/**
 * High-frequency European Portuguese (pt-PT, Lisbon/Coimbra standard) lexicon
 * for function words, irregular open/closed mid-vowels, and common vocabulary.
 */
const PT_PT_LEXICON = {
  // Function words & clitics (unstressed or lightly stressed in pt-PT)
  "o": "u", "a": "ɐ", "os": "uʃ", "as": "ɐʃ",
  "um": "ˈũ", "uma": "ˈumɐ", "uns": "ˈũʃ", "umas": "ˈumɐʃ",
  "de": "dɨ", "do": "du", "da": "dɐ", "dos": "duʃ", "das": "dɐʃ",
  "dum": "dˈũ", "duma": "dˈumɐ",
  "em": "ɐ̃j̃", "no": "nu", "na": "nɐ", "nos": "nuʃ", "nas": "nɐʃ",
  "num": "nˈũ", "numa": "nˈumɐ", "nuns": "nˈũʃ", "numas": "nˈumɐʃ",
  "por": "puɾ", "pelo": "pɨlu", "pela": "pɨlɐ", "pelos": "pɨluʃ", "pelas": "pɨlɐʃ",
  "para": "pˈɐɾɐ", "pra": "pɾɐ", "pro": "pɾu",
  "com": "kˈõ", "sem": "sˈɐ̃j̃", "sob": "sˈɔb", "sobre": "sˈobɾɨ", "entre": "ˈẽtɾɨ",
  "até": "ɐtˈɛ", "desde": "dˈeʒdɨ", "contra": "kˈõtɾɐ", "perante": "pɨɾˈɐ̃tɨ",
  "e": "i", "ou": "o", "mas": "mɐʃ", "nem": "nˈɐ̃j̃", "que": "kɨ", "se": "sɨ",
  "como": "kˈomu", "quando": "kwˈɐ̃du", "onde": "ˈõdɨ", "porque": "puɾkˈɨ", "porquê": "puɾkˈe",
  "quem": "kˈɐ̃j̃", "qual": "kwˈal", "quais": "kwˈajʃ", "quanto": "kwˈɐ̃tu", "quantos": "kwˈɐ̃tuʃ",
  "ao": "aw", "aos": "awʃ", "à": "a", "às": "aʃ",
  // Pronouns & determiners
  "eu": "ˈew", "tu": "tˈu", "ele": "ˈelɨ", "ela": "ˈɛlɐ", "eles": "ˈelɨʃ", "elas": "ˈɛlɐʃ",
  "nós": "nˈɔʃ", "vós": "vˈɔʃ", "você": "vusˈe", "vocês": "vusˈeʃ",
  "me": "mɨ", "te": "tɨ", "lhe": "ʎɨ", "lhes": "ʎɨʃ",
  "mim": "mˈĩ", "ti": "tˈi", "si": "sˈi", "comigo": "kumˈiɡu", "contigo": "kõtˈiɡu", "consigo": "kõsˈiɡu",
  "meu": "mˈew", "minha": "mˈiɲɐ", "meus": "mˈewʃ", "minhas": "mˈiɲɐʃ",
  "teu": "tˈew", "tua": "tˈuɐ", "teus": "tˈewʃ", "tuas": "tˈuɐʃ",
  "seu": "sˈew", "sua": "sˈuɐ", "seus": "sˈewʃ", "suas": "sˈuɐʃ",
  "nosso": "nˈɔsu", "nossa": "nˈɔsɐ", "nossos": "nˈɔsuʃ", "nossas": "nˈɔsɐʃ",
  "vosso": "vˈɔsu", "vossa": "vˈɔsɐ", "vossos": "vˈɔsuʃ", "vossas": "vˈɔsɐʃ",
  "este": "ˈeʃtɨ", "esta": "ˈɛʃtɐ", "estes": "ˈeʃtɨʃ", "estas": "ˈɛʃtɐʃ", "isto": "ˈiʃtu",
  "esse": "ˈesɨ", "essa": "ˈɛsɐ", "esses": "ˈesɨʃ", "essas": "ˈɛsɐʃ", "isso": "ˈisu",
  "aquele": "ɐkˈelɨ", "aquela": "ɐkˈɛlɐ", "aqueles": "ɐkˈelɨʃ", "aquelas": "ɐkˈɛlɐʃ", "aquilo": "ɐkˈilu",
  "todo": "tˈodu", "toda": "tˈodɐ", "todos": "tˈoduʃ", "todas": "tˈodɐʃ", "tudo": "tˈudu",
  "outro": "ˈotɾu", "outra": "ˈotɾɐ", "outros": "ˈotɾuʃ", "outras": "ˈotɾɐʃ",
  "mesmo": "mˈeʒmu", "mesma": "mˈeʒmɐ", "mesmos": "mˈeʒmuʃ", "mesmas": "mˈeʒmɐʃ",
  "muito": "mˈũj̃tu", "muita": "mˈũj̃tɐ", "muitos": "mˈũj̃tuʃ", "muitas": "mˈũj̃tɐʃ",
  "pouco": "pˈoku", "pouca": "pˈokɐ", "poucos": "pˈokuʃ", "poucas": "pˈokɐʃ",
  "mais": "mˈajʃ", "menos": "mˈenuʃ", "tão": "tˈɐ̃w̃", "tanto": "tˈɐ̃tu", "tanta": "tˈɐ̃tɐ",
  "algum": "alɡˈũ", "alguma": "alɡˈumɐ", "alguns": "alɡˈũʃ", "algumas": "alɡˈumɐʃ", "alguém": "alɡˈɐ̃j̃",
  "nenhum": "nɨɲˈũ", "nenhuma": "nɨɲˈumɐ", "ninguém": "nĩɡˈɐ̃j̃", "nada": "nˈadɐ", "cada": "kˈadɐ",
  // Common verbs & irregular vowel apertures
  "ser": "sˈeɾ", "sou": "sˈo", "és": "ˈɛʃ", "é": "ˈɛ", "somos": "sˈomuʃ", "são": "sˈɐ̃w̃",
  "era": "ˈɛɾɐ", "eram": "ˈɛɾɐ̃w̃", "foi": "fˈoj", "foram": "fˈoɾɐ̃w̃", "seja": "sˈɐjʒɐ",
  "estar": "iʃtˈaɾ", "estou": "iʃtˈo", "estás": "iʃtˈaʃ", "está": "iʃtˈa", "estamos": "iʃtˈɐmuʃ", "estão": "iʃtˈɐ̃w̃",
  "ter": "tˈeɾ", "tenho": "tˈɐɲu", "tens": "tˈɐ̃j̃ʃ", "tem": "tˈɐ̃j̃", "temos": "tˈemuʃ", "têm": "tˈɐ̃j̃ɐ̃j̃",
  "tinha": "tˈiɲɐ", "teve": "tˈevɨ", "tiveram": "tivˈɛɾɐ̃w̃",
  "haver": "ɐvˈeɾ", "há": "ˈa", "havia": "ɐvˈiɐ", "houve": "ˈovɨ",
  "ir": "ˈiɾ", "vou": "vˈo", "vais": "vˈajʃ", "vai": "vˈaj", "vamos": "vˈɐmuʃ", "vão": "vˈɐ̃w̃",
  "vir": "vˈiɾ", "venho": "vˈɐɲu", "vens": "vˈɐ̃j̃ʃ", "vem": "vˈɐ̃j̃", "vimos": "vˈimuʃ", "vêm": "vˈɐ̃j̃ɐ̃j̃",
  "fazer": "fɐzˈeɾ", "faço": "fˈasu", "faz": "fˈaʃ", "fez": "fˈeʃ", "feito": "fˈɐjtu",
  "dizer": "dizˈeɾ", "digo": "dˈiɡu", "diz": "dˈiʃ", "disse": "dˈisɨ", "dito": "dˈitu",
  "poder": "pudˈeɾ", "posso": "pˈɔsu", "pode": "pˈɔdɨ", "podem": "pˈɔdɐ̃j̃", "pôde": "pˈodɨ",
  "querer": "kɨɾˈeɾ", "quero": "kˈɛɾu", "quer": "kˈɛɾ", "querem": "kˈɛɾɐ̃j̃", "quis": "kˈiʃ",
  "saber": "sɐbˈeɾ", "sei": "sˈɐj", "sabe": "sˈabɨ", "sabem": "sˈabɐ̃j̃", "soube": "sˈobɨ",
  "ver": "vˈeɾ", "vejo": "vˈɐjʒu", "vê": "vˈe", "visto": "vˈiʃtu", "viu": "vˈiw",
  "dar": "dˈaɾ", "dou": "dˈo", "dá": "dˈa", "dão": "dˈɐ̃w̃", "deu": "dˈew",
  "pôr": "pˈoɾ", "ponho": "pˈoɲu", "põe": "pˈõj̃", "põem": "pˈõj̃ɐ̃j̃", "pôs": "pˈoʃ", "posto": "pˈoʃtu",
  // Common nouns, adjectives & adverbs with specific PT-PT pronunciation
  "não": "nˈɐ̃w̃", "sim": "sˈĩ", "bem": "bˈɐ̃j̃", "mal": "mˈal",
  "bom": "bˈõ", "boa": "bˈoɐ", "bons": "bˈõʃ", "boas": "bˈoɐʃ",
  "mau": "mˈaw", "má": "mˈa", "maus": "mˈawʃ", "más": "mˈaʃ",
  "maior": "mɐjˈɔɾ", "menor": "mɨnˈɔɾ", "melhor": "mɨʎˈɔɾ", "pior": "piˈɔɾ",
  "novo": "nˈovu", "nova": "nˈɔvɐ", "novos": "nˈɔvuʃ", "novas": "nˈɔvɐʃ",
  "povo": "pˈovu", "povos": "pˈɔvuʃ", "fogo": "fˈoɡu", "jogo": "ʒˈoɡu", "jogos": "ʒˈɔɡuʃ",
  "olho": "ˈoʎu", "olhos": "ˈɔʎuʃ", "ovo": "ˈovu", "ovos": "ˈɔvuʃ",
  "hora": "ˈɔɾɐ", "horas": "ˈɔɾɐʃ", "agora": "ɐɡˈɔɾɐ", "fora": "fˈɔɾɐ", "embora": "ĩbˈɔɾɐ", "ocorre": "ɔkˈɔʁɨ",
  "hoje": "ˈoʒɨ", "ontem": "ˈõtɐ̃j̃", "amanhã": "ɐmɐɲˈɐ̃", "sempre": "sˈẽpɾɨ", "nunca": "nˈũkɐ",
  "já": "ʒˈa", "ainda": "ɐˈĩdɐ", "também": "tɐ̃bˈɐ̃j̃", "assim": "ɐsˈĩ", "aqui": "ɐkˈi", "ali": "ɐlˈi",
  "portugal": "puɾtuɡˈal", "português": "puɾtuɡˈeʃ", "portuguesa": "puɾtuɡˈezɐ",
  "portugueses": "puɾtuɡˈezɨʃ", "portuguesas": "puɾtuɡˈezɐʃ",
  "lisboa": "liʒbˈoɐ", "porto": "pˈoɾtu", "coimbra": "kuˈĩbɾɐ",
  "olá": "ɔlˈa", "adeus": "ɐdˈewʃ", "obrigado": "ɔbɾiɡˈadu", "obrigada": "ɔbɾiɡˈadɐ",
  "voz": "vˈɔʃ", "vozes": "vˈɔzɨʃ", "vez": "vˈeʃ", "vezes": "vˈezɨʃ",
  "luz": "lˈuʃ", "paz": "pˈaʃ", "cruz": "kɾˈuʃ", "raiz": "ʁɐˈiʃ",
  "mês": "mˈeʃ", "meses": "mˈezɨʃ", "três": "tɾˈeʃ", "dez": "dˈɛʃ", "seis": "sˈɐjʃ", "dois": "dˈojʃ", "duas": "dˈuɐʃ",
  "país": "pɐˈiʃ", "países": "pɐˈizɨʃ", "pessoas": "pɨsˈoɐʃ", "pessoa": "pɨsˈoɐ",
  "tempo": "tˈẽpu", "mundo": "mˈũdu", "vida": "vˈidɐ", "dia": "dˈiɐ", "dias": "dˈiɐʃ",
  "noite": "nˈojtɨ", "tarde": "tˈaɾdɨ", "manhã": "mɐɲˈɐ̃",
  "texto": "tˈeʃtu", "textos": "tˈeʃtuʃ", "exemplo": "izˈẽplu", "exemplos": "izˈẽpluʃ",
  "exame": "izˈɐmɨ", "exames": "izˈɐmɨʃ", "êxito": "ˈezitu",
  "próximo": "pɾˈɔsimu", "próxima": "pɾˈɔsimɐ", "próximos": "pɾˈɔsimuʃ", "próximas": "pɾˈɔsimɐʃ",
  "máximo": "mˈasimu", "máxima": "mˈasimɐ", "mínimo": "mˈinimu", "mínima": "mˈinimɐ",
  "auxílio": "awsˈilju", "táxi": "tˈaksi", "fixo": "fˈiksu", "fixa": "fˈiksɐ",
  "complexo": "kõplˈɛksu", "complexa": "kõplˈɛksɐ", "fluxo": "flˈuksu",
  // High-frequency PT-PT open /ɛ/ & /ɔ/ words and irregular pronunciations
  "obra": "ˈɔbɾɐ", "obras": "ˈɔbɾɐʃ", "velho": "vˈɛʎu", "velha": "vˈɛʎɐ", "velhos": "vˈɛʎuʃ", "velhas": "vˈɛʎɐʃ",
  "mulher": "muʎˈɛɾ", "mulheres": "muʎˈɛɾɨʃ", "qualquer": "kwɐlkˈɛɾ", "colher": "kuʎˈɛɾ", "talher": "tɐʎˈɛɾ",
  "homem": "ˈɔmɐ̃j̃", "homens": "ˈɔmɐ̃j̃ʃ", "fome": "fˈɔmɨ", "nome": "nˈomɨ", "nomes": "nˈomɨʃ",
  "selva": "sˈɛlvɐ", "selvas": "sˈɛlvɐʃ", "pele": "pˈɛlɨ", "neve": "nˈɛvɨ", "breve": "bɾˈɛvɨ", "leve": "lˈɛvɨ", "greve": "ɡɾˈɛvɨ",
  "pedra": "pˈɛdɾɐ", "pedras": "pˈɛdɾɐʃ", "regra": "ʁˈɛɡɾɐ", "regras": "ʁˈɛɡɾɐʃ", "febre": "fˈɛbɾɨ", "lebre": "lˈɛbɾɨ",
  "peça": "pˈɛsɐ", "peças": "pˈɛsɐʃ", "inveja": "ĩvˈɛʒɐ", "excesso": "iʃsˈɛsu", "exceto": "iʃsˈɛtu",
  "mestre": "mˈɛʃtɾɨ", "mestres": "mˈɛʃtɾɨʃ", "semestre": "sɨmˈɛʃtɾɨ", "terrestre": "tɨʁˈɛʃtɾɨ", "silvestre": "silvˈɛʃtɾɨ",
  "orquestra": "ɔɾkˈɛʃtɾɐ", "palestra": "pɐlˈɛʃtɾɐ", "ideia": "idˈɐjɐ", "ideias": "idˈɐjɐʃ",
  "joia": "ʒˈɔjɐ", "joias": "ʒˈɔjɐʃ", "herói": "iɾˈɔj", "heróis": "iɾˈɔjʃ",
  "luis": "luˈiʃ", "luís": "luˈiʃ", "redor": "ʁɨdˈɔɾ", "arroz": "ɐʁˈoʃ",
  "corpos": "kˈɔɾpuʃ", "fogos": "fˈɔɡuʃ", "esforços": "iʃfˈɔɾsuʃ", "socorro": "sukˈoʁu",
  "pobre": "pˈɔbɾɨ", "pobres": "pˈɔbɾɨʃ", "nobre": "nˈɔbɾɨ", "nobres": "nˈɔbɾɨʃ", "cobre": "kˈɔbɾɨ",
  "sobra": "sˈɔbɾɐ", "sobras": "sˈɔbɾɐʃ", "cobra": "kˈɔbɾɐ", "cobras": "kˈɔbɾɐʃ", "dobro": "dˈobɾu",
  "moda": "mˈɔdɐ", "roda": "ʁˈɔdɐ", "rodas": "ʁˈɔdɐʃ", "corda": "kˈɔɾdɐ", "cordas": "kˈɔɾdɐʃ",
  "costa": "kˈɔʃtɐ", "costas": "kˈɔʃtɐʃ", "proposta": "pɾupˈɔʃtɐ", "resposta": "ʁɨʃpˈɔʃtɐ", "aposta": "ɐpˈɔʃtɐ",
  "escola": "iʃkˈɔlɐ", "escolas": "iʃkˈɔlɐʃ", "bola": "bˈɔlɐ", "bolas": "bˈɔlɐʃ", "prova": "pɾˈɔvɐ", "provas": "pɾˈɔvɐʃ",
  "volta": "vˈɔltɐ", "voltas": "vˈɔltɐʃ", "nota": "nˈɔtɐ", "notas": "nˈɔtɐʃ", "troca": "tɾˈɔkɐ", "rocha": "ʁˈɔʃɐ",
  "bloco": "blˈɔku", "foco": "fˈɔku", "voto": "vˈɔtu", "votos": "vˈɔtuʃ", "foto": "fˈɔtu", "fotos": "fˈɔtuʃ",
  "boca": "bˈokɐ", "gosto": "ɡˈoʃtu", "rosto": "ʁˈoʃtu", "agosto": "ɐɡˈoʃtu",
  "trouxe": "tɾˈosɨ", "trouxeram": "tɾosˈɛɾɐ̃w̃", "trouxessem": "tɾosˈɛsɐ̃j̃",
  "puretts": "pˈuɾɨ tˈe tˈe ˈɛsɨ",
  "tts": "tˈe tˈe ˈɛsɨ",
  "ai": "ˈaj", "ia": "ˈi ˈa", "pdf": "pˈe dˈe ˈɛfɨ", "mp3": "ˈɛmɨ pˈe tɾˈeʃ", "wav": "wˈav",
  "webgpu": "wˈɛb ʒˈe pˈe ˈu", "cpu": "sˈe pˈe ˈu", "gpu": "ʒˈe pˈe ˈu"
};

const PT_UNITS = ["zˈɛɾu", "ˈũ", "dˈojʃ", "tɾˈeʃ", "kwˈatɾu", "sˈĩku", "sˈɐjʃ", "sˈɛtɨ", "ˈojtu", "nˈɔvɨ"];
const PT_TEENS = ["dˈɛʃ", "ˈõzɨ", "dˈozɨ", "tɾˈezɨ", "kɐtˈoɾzɨ", "kˈĩzɨ", "dɨzɐsˈɐjʃ", "dɨzɐsˈɛtɨ", "dɨzˈojtu", "dɨzɐnˈɔvɨ"];
const PT_TENS = ["", "", "vˈĩtɨ", "tɾˈĩtɐ", "kwɐɾˈẽtɐ", "sĩkwˈẽtɐ", "sɨsˈẽtɐ", "sɨtˈẽtɐ", "ojtˈẽtɐ", "nuvˈẽtɐ"];
const PT_HUNDREDS = ["", "sˈẽtu", "duzˈẽtuʃ", "tɾɨzˈẽtuʃ", "kwatɾusˈẽtuʃ", "kiɲˈẽtuʃ", "sɐjʃsˈẽtuʃ", "sɛtɨsˈẽtuʃ", "ojtusˈẽtuʃ", "nɔvɨsˈẽtuʃ"];

/**
 * Converts an integer (0 - 999999) into European Portuguese IPA phonemes.
 */
function numberToPortugueseIPA(n) {
  if (!Number.isFinite(n) || n < 0) return "";
  if (n < 10) return PT_UNITS[n];
  if (n < 20) return PT_TEENS[n - 10];
  if (n < 100) {
    const t = Math.floor(n / 10);
    const u = n % 10;
    return u === 0 ? PT_TENS[t] : `${PT_TENS[t]} i ${PT_UNITS[u]}`;
  }
  if (n === 100) return "sˈɐ̃j̃";
  if (n < 1000) {
    const h = Math.floor(n / 100);
    const rem = n % 100;
    return rem === 0 ? PT_HUNDREDS[h] : `${PT_HUNDREDS[h]} i ${numberToPortugueseIPA(rem)}`;
  }
  if (n < 1000000) {
    const th = Math.floor(n / 1000);
    const rem = n % 1000;
    const thStr = th === 1 ? "mˈil" : `${numberToPortugueseIPA(th)} mˈil`;
    if (rem === 0) return thStr;
    const conj = rem < 100 || rem % 100 === 0 ? " i " : " ";
    return `${thStr}${conj}${numberToPortugueseIPA(rem)}`;
  }
  return String(n);
}

/**
 * Rule-based European Portuguese (pt-PT) word-to-IPA converter.
 * Implements standard Portugal phonology:
 * - Unstressed vowel reduction (a -> ɐ, e -> ɨ / initial i, o -> u)
 * - Syllable-final sibilant palatalization ("chiado": coda s/z -> ʃ)
 * - Non-palatalized dental stops (/t/ and /d/ before /i/ and /ɨ/)
 * - European Portuguese -ei- -> ɐj and -em/-ens -> ɐ̃j̃ / ɐ̃j̃ʃ
 */
function phonemizePortugueseWord(rawWord, isBrazil = false) {
  const w = rawWord.toLowerCase().trim();
  if (!w) return "";
  if (!isBrazil && PT_PT_LEXICON[w]) return PT_PT_LEXICON[w];

  // Numeric strings
  if (/^\d+$/.test(w)) {
    return numberToPortugueseIPA(parseInt(w, 10));
  }

  // Handle hyphenated compounds recursively (e.g. "bem-vindo")
  if (w.includes("-")) {
    return w
      .split("-")
      .filter(Boolean)
      .map(part => isBrazil ? phonemizePortugueseBrazilWord(part) : phonemizePortugueseWord(part, false))
      .join(" ");
  }

  const chars = Array.from(w);
  const len = chars.length;
  const isVowelChar = (c) => Boolean(c) && "aáàâãeéêiíoóôõuú".includes(c);
  const hasAccent = (c) => Boolean(c) && "áàâãéêíóôõú".includes(c);

  // Words/stems where 'u' in qu/gu before e/i is pronounced /w/ (e.g. frequente, consequência, tranquilo, aguentar)
  const hasPronouncedQuGuW = /(?:frequen|consequ|cinquen|tranquil|sequestr|eloquen|delinqu|sequên|sequen|equestr|bilíngu|linguiç|aguent|argui|unguent|antiguid|ambiguid|pinguim)/.test(w);

  // 1. Identify vowel nuclei indices to determine primary stress position in Portuguese
  const vowelIndices = [];
  for (let i = 0; i < len; i++) {
    const c = chars[i];
    const prev = i > 0 ? chars[i - 1] : "";
    const next = i + 1 < len ? chars[i + 1] : "";
    // Skip 'u' in qu/gu before e/i when finding syllable nuclei (even when pronounced /w/, it is a glide, never the vowel peak)
    if (c === "u" && (prev === "q" || prev === "g") && (next === "e" || next === "é" || next === "ê" || next === "i" || next === "í")) {
      continue;
    }
    if (isVowelChar(c)) {
      vowelIndices.push(i);
    }
  }

  if (vowelIndices.length === 0) {
    return w;
  }

  // Group adjacent vowels into syllable nuclei (diphthongs vs hiatus)
  const nuclei = [];
  let idx = 0;
  while (idx < vowelIndices.length) {
    const vIdx = vowelIndices[idx];
    const c = chars[vIdx];
    const nextVIdx = idx + 1 < vowelIndices.length ? vowelIndices[idx + 1] : -1;
    if (nextVIdx === vIdx + 1) {
      const nextC = chars[nextVIdx];
      const afterNext = nextVIdx + 1 < len ? chars[nextVIdx + 1] : "";
      const afterNext2 = nextVIdx + 2 < len ? chars[nextVIdx + 2] : "";
      // Hiatus guards in Portuguese:
      // 1. -uiu at word end (construiu, incluiu, concluiu) -> u + iw (NOT uj + u)
      const isUiuEnding = c === "u" && nextC === "i" && afterNext === "u" && nextVIdx + 2 === len;
      // 2. Vowel + i/u before 'nh' (rainha, moinho, bainha) -> hiatus
      const beforeNh = afterNext === "n" && afterNext2 === "h";
      // 3. Vowel + i/u before word-final r, z, l, m, n (sair, cair, construir, juiz, raiz, raul, ruim, caim) -> hiatus
      const beforeFinalCoda = (nextC === "i" || nextC === "u") && nextVIdx + 2 === len && "rzlmn".includes(afterNext);
      // 4. Prefix reun- (reunir, reunião, reunido) -> hiatus e + u
      const isReunPrefix = c === "e" && nextC === "u" && vIdx === 1 && chars[0] === "r" && afterNext === "n";

      // Falling diphthongs or nasal diphthongs stay in one syllable nucleus unless second vowel has an accent or hiatus guard triggers
      const formsDiphthong =
        !hasAccent(nextC) &&
        !isUiuEnding &&
        !beforeNh &&
        !beforeFinalCoda &&
        !isReunPrefix &&
        (("aáâãeéêoóôõu".includes(c) && (nextC === "i" || nextC === "u")) ||
          (c === "ã" && (nextC === "e" || nextC === "o")) ||
          (c === "õ" && nextC === "e") ||
          (c === "i" && nextC === "u") ||
          (c === "u" && nextC === "i"));
      if (formsDiphthong) {
        nuclei.push({ start: vIdx, end: nextVIdx });
        idx += 2;
        continue;
      }
    }
    nuclei.push({ start: vIdx, end: vIdx });
    idx++;
  }

  // Determine which nucleus carries primary stress
  let stressedNucleusIdx = -1;
  for (let n = nuclei.length - 1; n >= 0; n--) {
    const nuc = nuclei[n];
    if (hasAccent(chars[nuc.start]) || hasAccent(chars[nuc.end])) {
      stressedNucleusIdx = n;
      break;
    }
  }

  if (stressedNucleusIdx === -1) {
    if (nuclei.length === 1) {
      stressedNucleusIdx = 0;
    } else {
      // Portuguese default stress rule:
      // Paroxytone (penultimate) if ending in -a(s), -e(s), -o(s), -am, -em, -ens
      // Oxytone (final) if ending in -i(s), -u(s), -r, -l, -z, -x, -im, -ins, -um, -uns, -om, -ons, or diphthong
      const lastNuc = nuclei[nuclei.length - 1];
      const endsInDiphthong = lastNuc.end > lastNuc.start;
      if (!endsInDiphthong && /(?:[aeo]s?|am|em|ens)$/.test(w)) {
        stressedNucleusIdx = nuclei.length - 2;
      } else {
        stressedNucleusIdx = nuclei.length - 1;
      }
    }
  }

  const stressedVowelPos = nuclei[stressedNucleusIdx].start;

  // 2. Scan graphemes left-to-right and emit European Portuguese IPA
  let ipa = "";
  let i = 0;
  while (i < len) {
    const c = chars[i];
    const prev = i > 0 ? chars[i - 1] : "";
    const next = i + 1 < len ? chars[i + 1] : "";
    const next2 = i + 2 < len ? chars[i + 2] : "";
    const isStressed = i === stressedVowelPos;
    const stressMark = isStressed ? "ˈ" : "";

    // Multi-character consonant digraphs
    if (c === "l" && next === "h") {
      ipa += "ʎ";
      i += 2;
      continue;
    }
    if (c === "n" && next === "h") {
      ipa += "ɲ";
      i += 2;
      continue;
    }
    if (c === "c" && next === "h") {
      ipa += "ʃ";
      i += 2;
      continue;
    }
    if (c === "r" && next === "r") {
      ipa += "ʁ";
      i += 2;
      continue;
    }
    if (c === "s" && next === "s") {
      ipa += "s";
      i += 2;
      continue;
    }
    if (c === "s" && next === "c" && (next2 === "e" || next2 === "é" || next2 === "ê" || next2 === "i" || next2 === "í")) {
      ipa += "ʃs";
      i += 2;
      continue;
    }
    if (c === "q" && next === "u") {
      if ((next2 === "e" || next2 === "é" || next2 === "ê" || next2 === "i" || next2 === "í") && !hasPronouncedQuGuW) {
        ipa += "k";
        i += 2;
      } else {
        ipa += "kw";
        i += 2;
      }
      continue;
    }
    if (c === "g" && next === "u") {
      if ((next2 === "e" || next2 === "é" || next2 === "ê" || next2 === "i" || next2 === "í") && !hasPronouncedQuGuW) {
        ipa += "ɡ";
        i += 2;
      } else {
        ipa += "ɡw";
        i += 2;
      }
      continue;
    }

    // Nasal diphthongs with tilde (ão, ãos, ãe, ães, õe, ões)
    if (c === "ã" && next === "o") {
      ipa += `${stressMark}ɐ̃w̃`;
      i += 2;
      continue;
    }
    if (c === "ã" && next === "e") {
      ipa += `${stressMark}ɐ̃j̃`;
      i += 2;
      continue;
    }
    if (c === "õ" && next === "e") {
      ipa += `${stressMark}õj̃`;
      i += 2;
      continue;
    }

    // Word-final -em / -ens in European Portuguese -> ɐ̃j̃ / ɐ̃j̃ʃ (e.g. "viagem", "homens", "também")
    if ((c === "e" || c === "é" || c === "ê") && ((next === "m" && i + 2 === len) || (next === "n" && next2 === "s" && i + 3 === len))) {
      ipa += `${stressMark}ɐ̃j̃`;
      if (next === "n") {
        ipa += "ʃ";
        i += 3;
      } else {
        i += 2;
      }
      continue;
    }

    // Word-final -am (3rd person plural verbs like "falam", "ocorre" vs "ocorrem") -> ɐ̃w̃
    if (c === "a" && next === "m" && i + 2 === len) {
      ipa += `${stressMark}ɐ̃w̃`;
      i += 2;
      continue;
    }

    // Pre-consonantal nasal vowels (vowel + m/n before another consonant or word-end)
    if (isVowelChar(c) && (next === "m" || next === "n") && !isVowelChar(next2) && !(next === "n" && next2 === "h")) {
      if ("aáâã".includes(c)) ipa += `${stressMark}ɐ̃`;
      else if ("eéê".includes(c)) ipa += `${stressMark}ẽ`;
      else if ("ií".includes(c)) ipa += `${stressMark}ĩ`;
      else if ("oóôõ".includes(c)) ipa += `${stressMark}õ`;
      else if ("uú".includes(c)) ipa += `${stressMark}ũ`;
      i += 2;
      continue;
    }

    // Oral diphthongs (vowel + i/u in same nucleus, respecting Portuguese hiatus guards)
    const afterDiphthong = i + 2 < len ? chars[i + 2] : "";
    const afterDiphthong2 = i + 3 < len ? chars[i + 3] : "";
    const isHiatusHere =
      (c === "u" && next === "i" && afterDiphthong === "u" && i + 3 === len) ||
      (afterDiphthong === "n" && afterDiphthong2 === "h") ||
      ((next === "i" || next === "u") && i + 3 === len && "rzlmn".includes(afterDiphthong)) ||
      (c === "e" && next === "u" && i === 1 && prev === "r" && afterDiphthong === "n");
    if (isVowelChar(c) && (next === "i" || next === "u") && !hasAccent(next) && !isHiatusHere) {
      // European Portuguese "-ei-" centralized diphthong -> ɐj (e.g. "inteiramente", "primeiro", "leite")
      if ((c === "e" || c === "ê") && next === "i") {
        ipa += `${stressMark}ɐj`;
        i += 2;
        continue;
      }
      if ((c === "a" || c === "á") && next === "i") {
        ipa += `${stressMark}aj`;
        i += 2;
        continue;
      }
      if (c === "é" && next === "i") {
        ipa += `${stressMark}ɛj`;
        i += 2;
        continue;
      }
      if ((c === "o" || c === "ô") && next === "i") {
        ipa += `${stressMark}oj`;
        i += 2;
        continue;
      }
      if (c === "ó" && next === "i") {
        ipa += `${stressMark}ɔj`;
        i += 2;
        continue;
      }
      if ((c === "u" || c === "ú") && next === "i") {
        ipa += `${stressMark}uj`;
        i += 2;
        continue;
      }
      if ((c === "a" || c === "á") && next === "u") {
        ipa += `${stressMark}aw`;
        i += 2;
        continue;
      }
      if ((c === "e" || c === "ê") && next === "u") {
        ipa += `${stressMark}ew`;
        i += 2;
        continue;
      }
      if (c === "é" && next === "u") {
        ipa += `${stressMark}ɛw`;
        i += 2;
        continue;
      }
      if ((c === "o" || c === "ô") && next === "u") {
        // In European Portuguese, "ou" monophthongizes to /o/
        ipa += `${stressMark}o`;
        i += 2;
        continue;
      }
      if ((c === "i" || c === "í") && next === "u") {
        ipa += `${stressMark}iw`;
        i += 2;
        continue;
      }
    }

    // Rising diphthongs (unstressed i/u before a vowel in hiatus, e.g. "estúdio", "inteligência", "artificial")
    // Guard: keep full vowel 'u' before stressed 'i'/'í' (Luís, ruína, juízo, construído) and full 'i' after consonant clusters (criança, triunfo)
    const prev2 = i > 1 ? chars[i - 2] : "";
    const afterConsonantCluster = prev && prev2 && !isVowelChar(prev) && !isVowelChar(prev2);
    const isUBeforeStressedI = c === "u" && (next === "í" || (next === "i" && i + 1 === stressedVowelPos));
    if ((c === "i" || c === "u") && !isStressed && isVowelChar(next) && !isUBeforeStressedI && !(c === "i" && afterConsonantCluster)) {
      ipa += c === "i" ? "j" : "w";
      i++;
      continue;
    }

    // Single vowels (with European Portuguese vowel reduction when unstressed)
    if (isVowelChar(c)) {
      if (c === "á" || c === "à") {
        ipa += `${stressMark}a`;
      } else if (c === "â") {
        ipa += `${stressMark}ɐ`;
      } else if (c === "ã") {
        ipa += `${stressMark}ɐ̃`;
      } else if (c === "a") {
        if (isStressed) {
          // Stressed 'a' before intervocalic nasal m/n/nh is central /ɐ/ in PT-PT, open /a/ or /ɐ/ in PT-BR
          const beforeNasal = (next === "m" || next === "n") && isVowelChar(next2);
          ipa += `${stressMark}${beforeNasal ? "ɐ" : "a"}`;
        } else if (isBrazil) {
          // In PT-BR, pretonic 'a' stays open /a/; only post-tonic word-final -a(s) softens to /ɐ/
          const isFinalA = i === len - 1 || (i === len - 2 && next === "s");
          ipa += isFinalA ? "ɐ" : "a";
        } else {
          ipa += "ɐ";
        }
      } else if (c === "é") {
        ipa += `${stressMark}ɛ`;
      } else if (c === "ê") {
        ipa += `${stressMark}e`;
      } else if (c === "e") {
        if (isStressed) {
          // Only genuine Lisbon closed-e palatal words centralize to /ɐ/ (never open /ɛ/ like velho/velha/inveja)
          const isClosedPalatalE = !isBrazil && /^(?:espelh|vermelh|coelh|joelh|conselh|aparelh|fech|desenh|lenh|senh|tenh|venh|desej|igrej|sej|vej|tej|alentej|cerej|bandej|cervej)/.test(w);
          // Open /ɛ/ morphological patterns in Portuguese (with closed-e exceptions)
          const isOpenE =
            !isClosedPalatalE &&
            (
              /el$/.test(w) ||
              (/el[oa]s?$/.test(w) && !/^(?:pelo|pelos|cabelo|cabelos|gelo|gelos|selo|selos|zelo|estrela|estrelas)$/.test(w)) ||
              (/et[oa]s?$/.test(w) && !/^(?:preto|preta|pretos|pretas|espeto|espetos|secrete)$/.test(w)) ||
              (/ern[oa]s?$/.test(w) && !/^govern/.test(w)) ||
              /ert[oa]s?$/.test(w) ||
              (/err[oa]s?$/.test(w) && !/^erros?$/.test(w)) ||
              (/est[oa]s?$/.test(w) && !/^(?:cest[oa]s?|estes?|textos?|contextos?|pretextos?|sext[oa]s?)$/.test(w))
            );
          ipa += `${stressMark}${isClosedPalatalE ? "ɐ" : (isOpenE ? "ɛ" : "e")}`;
        } else if (!isBrazil && i === 0) {
          // Word-initial unstressed 'e-' in PT-PT is /i/ (e.g. "estúdio", "episódio", "eterno", "educação", "enorme")
          ipa += "i";
        } else if (isBrazil) {
          // In PT-BR, word-final unstressed -e(s) raises to /i(s)/, pretonic 'e' stays /e/
          const isFinalE = i === len - 1 || (i === len - 2 && next === "s");
          ipa += (isFinalE || isVowelChar(next)) ? "i" : "e";
        } else if (isVowelChar(next)) {
          ipa += "i";
        } else {
          // Signature European Portuguese unstressed 'e' -> /ɨ/
          ipa += "ɨ";
        }
      } else if (c === "í" || c === "i") {
        ipa += `${stressMark}i`;
      } else if (c === "ó") {
        ipa += `${stressMark}ɔ`;
      } else if (c === "ô") {
        ipa += `${stressMark}o`;
      } else if (c === "õ") {
        ipa += `${stressMark}õ`;
      } else if (c === "o") {
        if (isStressed) {
          // Open /ɔ/ morphological patterns in Portuguese (with closed-o exceptions)
          const isOpenO =
            /ol$/.test(w) ||
            (/oz$/.test(w) && w !== "arroz") ||
            (/ort[eoa]s?$/.test(w) && !/^(?:porto|portos|conforto|aborto)$/.test(w)) ||
            /orm[aeo]s?$/.test(w) ||
            /orç[ao]s?$/.test(w) ||
            /ol[tv]as?$/.test(w) ||
            /olas?$/.test(w) ||
            /dox[oa]s?$/.test(w) ||
            (/ot[ao]s?$/.test(w) && !/^(?:piloto|pilotos|garoto|garotos|esgoto)$/.test(w));
          ipa += `${stressMark}${isOpenO ? "ɔ" : "o"}`;
        } else if (isBrazil) {
          // In PT-BR, pretonic 'o' stays full /o/ (roteiro -> ʁotˈejɾu, tomando -> tomˈɐ̃du); only final -o(s) raises to /u/
          const isFinalO = i === len - 1 || (i === len - 2 && next === "s");
          ipa += isFinalO ? "u" : "o";
        } else if (i === 0 && next === "c" && next2 === "o") {
          ipa += "ɔ";
        } else {
          // Signature European Portuguese unstressed 'o' -> /u/
          ipa += "u";
        }
      } else if (c === "ú" || c === "u") {
        ipa += `${stressMark}u`;
      }
      i++;
      continue;
    }

    // Single consonants
    switch (c) {
      case "b":
      case "d":
      case "f":
      case "k":
      case "m":
      case "n":
      case "p":
      case "t":
      case "v":
        ipa += c;
        break;
      case "c":
        if (next === "e" || next === "é" || next === "ê" || next === "i" || next === "í") {
          ipa += "s";
        } else {
          ipa += "k";
        }
        break;
      case "ç":
        ipa += "s";
        break;
      case "g":
        if (next === "e" || next === "é" || next === "ê" || next === "i" || next === "í") {
          ipa += "ʒ";
        } else {
          ipa += "ɡ";
        }
        break;
      case "h":
        // Silent in Portuguese
        break;
      case "j":
        ipa += "ʒ";
        break;
      case "l":
        ipa += "l";
        break;
      case "q":
        ipa += "k";
        break;
      case "r":
        // Word-initial 'r' or 'r' after n/l/s is uvular /ʁ/; single intervocalic/coda 'r' is tap /ɾ/
        if (i === 0 || prev === "n" || prev === "l" || prev === "s") {
          ipa += "ʁ";
        } else {
          ipa += "ɾ";
        }
        break;
      case "s":
        if (i === 0) {
          ipa += "s";
        } else if (isVowelChar(prev) && isVowelChar(next)) {
          // Intervocalic 's' is voiced /z/
          ipa += "z";
        } else if (!isVowelChar(next)) {
          // European Portuguese coda 's' ("chiado"):
          // Voiced /ʒ/ before voiced consonants (b, d, g, v, m, n, l, r), voiceless /ʃ/ at word end or before voiceless consonants
          if (next && "bdgvmnlr".includes(next)) {
            ipa += "ʒ";
          } else {
            ipa += "ʃ";
          }
        } else {
          ipa += "s";
        }
        break;
      case "w":
        ipa += "w";
        break;
      case "x":
        if (i === 0) {
          ipa += "ʃ";
        } else if ((i === 1 && prev === "e" && isVowelChar(next)) || (i === 3 && w.startsWith("inex") && isVowelChar(next))) {
          // "ex-" / "inex-" + vowel -> /z/ (e.g. "exato", "exame", "existir", "inexistente")
          ipa += "z";
        } else if (/(?:próxim|proxim|aproxim|máxim|maxim|auxil|troux|sintax)/.test(w)) {
          // Sibilant /s/ words (próximo, aproximar, máximo, auxiliar, trouxe, sintaxe)
          ipa += "s";
        } else if (/(?:reflex|conex|anex|sex|tóxic|toxic|oxig|oxid|flex|fix|paradox|ortodox|complex|perplex|convex|nexo|flux|clímax|tórax|índex|boxe|saxof|galáx|axil|táxi|taxi|asfix|hexa)/.test(w)) {
          // /ks/ words (reflexão, conexão, paradoxo, flexível, fixar, complexo, táxi, tóxico)
          ipa += "ks";
        } else if (!isVowelChar(next)) {
          ipa += "ʃ";
        } else {
          ipa += "ʃ";
        }
        break;
      case "y":
        ipa += `${stressMark}i`;
        break;
      case "z":
        if (i === len - 1 || !isVowelChar(next)) {
          // Word-final or coda 'z' in PT-PT is /ʃ/ (e.g. "voz" -> vˈɔʃ, "luz" -> lˈuʃ)
          ipa += "ʃ";
        } else {
          ipa += "z";
        }
        break;
      default:
        break;
    }
    i++;
  }

  return ipa;
}

/**
 * Converts a Portuguese word into Brazilian Portuguese (pt-BR) IPA phonemes.
 * Implements standard Brazilian phonology:
 * - Affrication/palatalization of /t/ and /d/ before /i/ -> /ʧ/ and /ʤ/
 * - L-vocalization in syllable coda -> /w/ (e.g. "Brasil" -> bɾazˈiw, "artificial" -> aɾʧifisjˈaw)
 * - Alveolar coda sibilants (/s/, /z/ instead of European /ʃ/, /ʒ/)
 * - Unstressed final -e(s) raised to /i(s)/, internal unstressed 'e' kept as /e/
 */
function phonemizePortugueseBrazilWord(rawWord) {
  const w = rawWord.toLowerCase().trim();
  if (!w) return "";
  const brLexicon = {
    "de": "ʤi", "do": "du", "da": "dɐ", "dos": "dus", "das": "dɐs",
    "te": "ʧi", "ti": "ʧˈi", "me": "mi", "se": "si", "lhe": "ʎi", "lhes": "ʎis",
    "o": "u", "a": "a", "os": "us", "as": "as", "e": "i", "mas": "mas", "mais": "mˈajs",
    "em": "ẽj̃", "no": "nu", "na": "nɐ", "nos": "nus", "nas": "nɐs",
    "com": "kˈõ", "sem": "sˈẽj̃", "bem": "bˈẽj̃", "tem": "tˈẽj̃", "também": "tɐ̃bˈẽj̃",
    "você": "vosˈe", "vocês": "vosˈes", "ele": "ˈeli", "ela": "ˈɛlɐ", "eles": "ˈelis", "elas": "ˈɛlɐs",
    "este": "ˈesʧi", "esta": "ˈɛstɐ", "isto": "ˈistu", "esse": "ˈesi", "essa": "ˈɛsɐ", "isso": "ˈisu",
    "noite": "nˈojʧi", "tarde": "tˈaʁʤi", "hoje": "ˈoʒi", "onde": "ˈõʤi", "pode": "pˈɔʤi",
    "não": "nˈɐ̃w̃", "são": "sˈɐ̃w̃", "estão": "estˈɐ̃w̃", "um": "ˈũ", "uma": "ˈumɐ", "muito": "mˈũj̃tu",
    "sequestro": "sekwˈɛstɾu", "frequente": "fɾekwˈẽʧi", "cinquenta": "sĩkwˈẽtɐ", "tranquilo": "tɾɐ̃kwˈilu",
    "consequência": "kõsekwˈẽsjɐ", "linguiça": "lĩɡwˈisɐ", "aguenta": "aɡwˈẽtɐ",
    "brasil": "bɾazˈiw", "português": "poʁtuɡˈes", "voz": "vˈɔs", "luz": "lˈus", "paz": "pˈas", "vez": "vˈes",
    "puretts": "pˈuɾi tˈe tˈe ˈɛsi", "tts": "tˈe tˈe ˈɛsi", "ia": "ˈi ˈa", "ai": "ˈaj"
  };
  if (brLexicon[w]) return brLexicon[w];

  let ptIpa = phonemizePortugueseWord(w, true);
  // Convert remaining European IPA conventions into natural Brazilian Portuguese IPA:
  // 1. Word-final unstressed ɨ or ɨʃ -> i / is
  ptIpa = ptIpa.replace(/ɨʃ$/g, "is").replace(/ɨ$/g, "i");
  // 2. Internal unstressed ɨ -> e
  ptIpa = ptIpa.replace(/ɨ/g, "e");
  // 3. European -ɐj- diphthong -> -ej- and -ɐ̃j̃ -> -ẽj̃
  ptIpa = ptIpa.replace(/ɐj/g, "ej").replace(/ɐ̃j̃/g, "ẽj̃");
  // 4. Coda 'l' (at word end or before consonant) -> 'w'
  ptIpa = ptIpa.replace(/l(?=$|[pbtdkɡfvszʃʒmnɲʎɾʁ])/g, "w");
  // 5. Coda 'ʃ' (where source word had 's' or 'z', not 'ch'/'x') -> 's'
  if (!w.includes("ch") && !w.includes("x")) {
    ptIpa = ptIpa.replace(/ʃ$/g, "s").replace(/ʃ(?=[ptkf])/g, "s").replace(/ʒ(?=[bdɡvmnlr])/g, "z");
  }
  // 6. Smooth Brazilian coda 'r' (word-final infinitives/nouns & pre-consonantal coda) -> 'ʁ'
  ptIpa = ptIpa.replace(/ɾ(?=$|[pbtdkɡfvszʃʒmnɲʎ])/g, "ʁ");
  // 7. Palatalize /t/ and /d/ before /i/, /ˈi/, /ĩ/, /ˈĩ/, /j/ -> /ʧ/ and /ʤ/
  ptIpa = ptIpa
    .replace(/t(?=ˈ?[iĩj])/g, "ʧ")
    .replace(/d(?=ˈ?[iĩj])/g, "ʤ");

  return ptIpa;
}

const ES_UNITS = ["θˈeɾo", "ˈuno", "dˈos", "tɾˈes", "kwˈatɾo", "θˈinko", "sˈejs", "sjˈete", "ˈoʧo", "nwˈeβe"];
const ES_TEENS = ["djˈeθ", "ˈonθe", "dˈoθe", "tɾˈeθe", "katˈoɾθe", "kˈinθe", "djeθisˈejs", "djeθisjˈete", "djeθjˈoʧo", "djeθinwˈeβe"];
const ES_TENS = ["", "", "bˈejnte", "tɾˈejnta", "kwaɾˈenta", "θinkwˈenta", "sesˈenta", "setˈenta", "oʧˈenta", "nobˈenta"];

function numberToSpanishIPA(n, isSpain = true) {
  const fixSeseo = (s) => (isSpain ? s : s.replace(/θ/g, "s"));
  if (!Number.isFinite(n) || n < 0) return "";
  if (n < 10) return fixSeseo(ES_UNITS[n]);
  if (n < 20) return fixSeseo(ES_TEENS[n - 10]);
  if (n === 20) return fixSeseo("bˈejnte");
  if (n < 30) return fixSeseo(`bejnti${ES_UNITS[n - 20]}`);
  if (n < 100) {
    const t = Math.floor(n / 10);
    const u = n % 10;
    return fixSeseo(u === 0 ? ES_TENS[t] : `${ES_TENS[t]} i ${ES_UNITS[u]}`);
  }
  if (n === 100) return fixSeseo("θjˈen");
  if (n < 1000) {
    const h = Math.floor(n / 100);
    const rem = n % 100;
    const hMap = ["", "θjˈento", "dosθjˈentos", "tɾesθjˈentos", "kwatɾoθjˈentos", "kinjˈentos", "sejsθjˈentos", "seteθjˈentos", "oʧoθjˈentos", "nwebeθjˈentos"];
    return fixSeseo(rem === 0 ? hMap[h] : `${hMap[h]} ${numberToSpanishIPA(rem, true)}`);
  }
  return String(n);
}

/**
 * Rule-based Spanish (es-ES Castilian & es-419 Latin America) word-to-IPA converter.
 */
function phonemizeSpanishWord(rawWord, isSpain = true) {
  const w = rawWord.toLowerCase().trim();
  if (!w) return "";
  if (/^\d+$/.test(w)) return numberToSpanishIPA(parseInt(w, 10), isSpain);
  if (w.includes("-")) {
    return w.split("-").filter(Boolean).map(p => phonemizeSpanishWord(p, isSpain)).join(" ");
  }

  const esLexicon = {
    "y": "i", "o": "o", "u": "u", "el": "el", "la": "la", "los": "los", "las": "las",
    "un": "ˈun", "una": "ˈuna", "de": "de", "del": "del", "al": "al", "en": "en",
    "con": "kon", "por": "poɾ", "para": "pˈaɾa", "sin": "sin", "que": "ke", "se": "se",
    "no": "nˈo", "sí": "sˈi", "más": "mˈas", "muy": "mˈuj", "todo": "tˈoðo", "todos": "tˈoðos",
    "puretts": "pˈuɾe tˈe tˈe ˈese", "tts": "tˈe tˈe ˈese", "ia": "ˈi ˈa", "ai": "ˈaj"
  };
  if (esLexicon[w]) return esLexicon[w];

  const chars = Array.from(w);
  const len = chars.length;
  const isVowel = (c) => Boolean(c) && "aáeéiíoóuúü".includes(c);
  const hasAccent = (c) => Boolean(c) && "áéíóú".includes(c);
  const isStrongVowel = (c) => Boolean(c) && "aáeéoóíú".includes(c);
  const sibilantC = isSpain ? "θ" : "s";

  // Find syllable nuclei for Spanish stress placement
  const vowelIndices = [];
  for (let i = 0; i < len; i++) {
    const c = chars[i];
    const prev = i > 0 ? chars[i - 1] : "";
    const next = i + 1 < len ? chars[i + 1] : "";
    if (c === "u" && (prev === "q" || prev === "g") && (next === "e" || next === "é" || next === "i" || next === "í")) {
      continue;
    }
    if (isVowel(c) || (c === "y" && i === len - 1)) {
      vowelIndices.push(i);
    }
  }

  if (vowelIndices.length === 0) return w;

  const nuclei = [];
  let idx = 0;
  while (idx < vowelIndices.length) {
    const vIdx = vowelIndices[idx];
    const c = chars[vIdx];
    const nextVIdx = idx + 1 < vowelIndices.length ? vowelIndices[idx + 1] : -1;
    if (nextVIdx === vIdx + 1) {
      const nextC = chars[nextVIdx];
      // Two weak vowels (i/u) or one strong + one unaccented weak form a single syllable diphthong
      if (!(isStrongVowel(c) && isStrongVowel(nextC))) {
        nuclei.push({ start: vIdx, end: nextVIdx });
        idx += 2;
        continue;
      }
    }
    nuclei.push({ start: vIdx, end: vIdx });
    idx++;
  }

  let stressedNucleusIdx = -1;
  for (let n = 0; n < nuclei.length; n++) {
    const nuc = nuclei[n];
    if (hasAccent(chars[nuc.start]) || hasAccent(chars[nuc.end])) {
      stressedNucleusIdx = n;
      break;
    }
  }
  if (stressedNucleusIdx === -1) {
    if (nuclei.length === 1) {
      stressedNucleusIdx = 0;
    } else {
      const lastChar = chars[len - 1];
      if ("aeiouns".includes(lastChar)) {
        stressedNucleusIdx = nuclei.length - 2;
      } else {
        stressedNucleusIdx = nuclei.length - 1;
      }
    }
  }

  const stressedPos = nuclei[stressedNucleusIdx].start;
  let ipa = "";
  let i = 0;

  while (i < len) {
    const c = chars[i];
    const prev = i > 0 ? chars[i - 1] : "";
    const next = i + 1 < len ? chars[i + 1] : "";
    const next2 = i + 2 < len ? chars[i + 2] : "";
    const stress = i === stressedPos ? "ˈ" : "";

    if (c === "c" && next === "h") { ipa += "ʧ"; i += 2; continue; }
    if (c === "l" && next === "l") { ipa += "ʎ"; i += 2; continue; }
    if (c === "r" && next === "r") { ipa += "r"; i += 2; continue; }
    if (c === "q" && next === "u" && "eéíi".includes(next2)) { ipa += "k"; i += 2; continue; }
    if (c === "g" && next === "u" && "eéíi".includes(next2)) { ipa += "ɡ"; i += 2; continue; }
    if (c === "g" && next === "ü") { ipa += "ɡw"; i += 2; continue; }

    // Diphthongs with weak i/u + vowel
    if ((c === "i" || c === "u" || c === "ü") && !hasAccent(c) && isVowel(next)) {
      const glide = c === "i" ? "j" : "w";
      const nextStress = (i === stressedPos || i + 1 === stressedPos) ? "ˈ" : "";
      const vMap = { "a": "a", "á": "a", "e": "e", "é": "e", "i": "i", "í": "i", "o": "o", "ó": "o", "u": "u", "ú": "u" };
      ipa += `${nextStress}${glide}${vMap[next] || next}`;
      i += 2;
      continue;
    }

    // Falling diphthongs (strong vowel + unaccented i/u/y)
    if ("aáeéoó".includes(c) && (next === "i" || next === "u" || (next === "y" && i + 1 === len - 1))) {
      const vMap = { "a": "a", "á": "a", "e": "e", "é": "e", "o": "o", "ó": "o" };
      const glide = next === "u" ? "w" : "j";
      ipa += `${stress}${vMap[c]}${glide}`;
      i += 2;
      continue;
    }

    if (isVowel(c)) {
      const vMap = { "a": "a", "á": "a", "e": "e", "é": "e", "i": "i", "í": "i", "o": "o", "ó": "o", "u": "u", "ú": "u", "ü": "w" };
      ipa += `${stress}${vMap[c]}`;
      i++;
      continue;
    }

    switch (c) {
      case "b":
      case "v":
        ipa += (i === 0 || prev === "m" || prev === "n") ? "b" : "β";
        break;
      case "c":
        ipa += "eéíi".includes(next) ? sibilantC : "k";
        break;
      case "d":
        ipa += (i === 0 || prev === "n" || prev === "l") ? "d" : "ð";
        break;
      case "f":
      case "k":
      case "l":
      case "m":
      case "p":
      case "s":
      case "t":
      case "w":
        ipa += c;
        break;
      case "g":
        ipa += "eéíi".includes(next) ? "x" : "ɡ";
        break;
      case "h":
        break;
      case "j":
        ipa += "x";
        break;
      case "n":
        ipa += (next && "kgx".includes(next)) ? "ŋ" : "n";
        break;
      case "ñ":
        ipa += "ɲ";
        break;
      case "r":
        ipa += (i === 0 || prev === "n" || prev === "l" || prev === "s") ? "r" : "ɾ";
        break;
      case "x":
        ipa += "ks";
        break;
      case "y":
        ipa += (i === len - 1) ? `${stress}i` : "ʝ";
        break;
      case "z":
        ipa += sibilantC;
        break;
      default:
        break;
    }
    i++;
  }
  return ipa;
}

/**
 * Rule-based Italian (it-IT) word-to-IPA converter.
 */
function phonemizeItalianWord(rawWord) {
  const w = rawWord.toLowerCase().trim();
  if (!w) return "";
  if (w.includes("-")) {
    return w.split("-").filter(Boolean).map(p => phonemizeItalianWord(p)).join(" ");
  }

  const itLexicon = {
    "il": "il", "lo": "lo", "la": "la", "i": "i", "gli": "ʎi", "le": "le",
    "un": "un", "uno": "ˈuno", "una": "ˈuna", "di": "di", "a": "a", "da": "da",
    "in": "in", "con": "kon", "su": "su", "per": "peɾ", "tra": "tɾa", "fra": "fɾa",
    "e": "e", "ed": "ed", "o": "o", "ma": "ma", "che": "ke", "chi": "ki", "non": "non",
    "è": "ˈɛ", "sono": "sˈono", "ha": "ˈa", "hanno": "ˈanno", "più": "pjˈu", "già": "ʤˈa",
    "può": "pwˈɔ", "ciò": "ʧˈɔ", "perché": "peɾkˈe", "così": "kozˈi", "città": "ʧittˈa",
    "tutto": "tˈutto", "tutti": "tˈutti", "nel": "nel", "nella": "nˈella", "sul": "sul", "del": "del",
    "suo": "sˈuo", "sua": "sˈua", "suoi": "swˈɔj", "mio": "mˈio", "mia": "mˈia",
    "studio": "stˈudjo", "voce": "vˈoʧe", "intelligenza": "intelliʤˈɛntsa", "artificiale": "aɾtifiʧˈale",
    "direttamente": "diɾettamˈente", "browser": "bɾˈawzeɾ", "elaborazione": "elaboɾatsjˈone",
    "avviene": "avvjˈɛne", "localmente": "lokalmˈente", "dispositivo": "dispozitˈivo",
    "veloce": "velˈoʧe", "privato": "pɾivˈato", "gratuito": "ɡɾatˈuito", "cento": "ʧˈɛnto",
    "puretts": "pˈuɾe tˈi tˈi ˈɛsse", "tts": "tˈi tˈi ˈɛsse", "ia": "ˈi ˈa", "ai": "ˈaj"
  };
  if (itLexicon[w]) return itLexicon[w];
  if (w === "100") return "ʧˈɛnto";

  const chars = Array.from(w);
  const len = chars.length;
  const isVowel = (c) => Boolean(c) && "aàeèéiìoòóuù".includes(c);
  const hasAccent = (c) => Boolean(c) && "àèéìòóù".includes(c);

  const vowelPositions = [];
  for (let i = 0; i < len; i++) {
    const c = chars[i];
    const prev = i > 0 ? chars[i - 1] : "";
    const next = i + 1 < len ? chars[i + 1] : "";
    // Skip orthographic 'i' in ci/gi/sci + a/o/u/e
    if (c === "i" && (prev === "c" || prev === "g" || prev === "l") && isVowel(next)) {
      continue;
    }
    if (isVowel(c)) vowelPositions.push(i);
  }
  if (vowelPositions.length === 0) return w;

  let stressedPos = vowelPositions[Math.max(0, vowelPositions.length - 2)];
  for (const pos of vowelPositions) {
    if (hasAccent(chars[pos])) {
      stressedPos = pos;
      break;
    }
  }

  let ipa = "";
  let i = 0;
  while (i < len) {
    const c = chars[i];
    const prev = i > 0 ? chars[i - 1] : "";
    const next = i + 1 < len ? chars[i + 1] : "";
    const next2 = i + 2 < len ? chars[i + 2] : "";
    const stress = i === stressedPos ? "ˈ" : "";

    if (c === "g" && next === "l" && next2 === "i") {
      if (i + 3 < len && isVowel(chars[i + 3])) {
        ipa += "ʎ";
        i += 3;
      } else {
        ipa += `ʎ${i + 2 === stressedPos ? "ˈ" : ""}i`;
        i += 3;
      }
      continue;
    }
    if (c === "g" && next === "n") { ipa += "ɲ"; i += 2; continue; }
    if (c === "s" && next === "c" && "eèéiì".includes(next2)) {
      if (next2 === "i" && i + 3 < len && isVowel(chars[i + 3])) {
        ipa += "ʃ";
        i += 3;
      } else {
        ipa += "ʃ";
        i += 2;
      }
      continue;
    }
    if (c === "c" && next === "h") { ipa += "k"; i += 2; continue; }
    if (c === "g" && next === "h") { ipa += "ɡ"; i += 2; continue; }
    if (c === "q" && next === "u") { ipa += "kw"; i += 2; continue; }
    if (c === "c" && next === "i" && isVowel(next2)) { ipa += "ʧ"; i += 2; continue; }
    if (c === "g" && next === "i" && isVowel(next2)) { ipa += "ʤ"; i += 2; continue; }

    if ((c === "i" || c === "u") && !hasAccent(c) && isVowel(next) && i !== stressedPos) {
      ipa += c === "i" ? "j" : "w";
      i++;
      continue;
    }

    if (isVowel(c)) {
      const vMap = { "a": "a", "à": "a", "e": "e", "é": "e", "è": "ɛ", "i": "i", "ì": "i", "o": "o", "ó": "o", "ò": "ɔ", "u": "u", "ù": "u" };
      ipa += `${stress}${vMap[c]}`;
      i++;
      continue;
    }

    switch (c) {
      case "c":
        ipa += "eèéiì".includes(next) ? "ʧ" : "k";
        break;
      case "g":
        ipa += "eèéiì".includes(next) ? "ʤ" : "ɡ";
        break;
      case "h":
        break;
      case "r":
        ipa += "ɾ";
        break;
      case "s":
        ipa += (isVowel(prev) && isVowel(next)) ? "z" : "s";
        break;
      case "z":
        ipa += "ts";
        break;
      default:
        ipa += c;
        break;
    }
    i++;
  }
  return ipa;
}

/**
 * Rule-based & lexicon French (fr-FR) word-to-IPA converter.
 */
function phonemizeFrenchWord(rawWord) {
  const w = rawWord.toLowerCase().trim().replace(/’/g, "'");
  if (!w) return "";
  if (w.includes("'")) {
    const parts = w.split("'");
    const prefixMap = { "l": "l", "d": "d", "j": "ʒ", "m": "m", "t": "t", "s": "s", "c": "s", "n": "n", "qu": "k" };
    const pref = prefixMap[parts[0]] || phonemizeFrenchWord(parts[0]);
    const rest = phonemizeFrenchWord(parts.slice(1).join(""));
    return `${pref}${rest}`;
  }
  if (w.includes("-")) {
    return w.split("-").filter(Boolean).map(p => phonemizeFrenchWord(p)).join(" ");
  }

  const frLexicon = {
    "bonjour": "bɔ̃ʒˈuʁ", "bienvenue": "bjɛ̃vənˈy", "sur": "syʁ", "votre": "vˈɔtʁ",
    "studio": "stydjˈo", "de": "də", "voix": "vwˈa", "avec": "avˈɛk",
    "intelligence": "ɛ̃tɛliʒˈɑ̃s", "artificielle": "aʁtifisjˈɛl", "entièrement": "ɑ̃tjɛʁmˈɑ̃",
    "dans": "dɑ̃", "le": "lə", "la": "la", "les": "le", "un": "ɛ̃", "une": "ˈyn", "des": "de",
    "du": "dy", "au": "o", "aux": "o", "en": "ɑ̃", "et": "e", "ou": "u", "où": "u",
    "est": "ˈɛ", "sont": "sˈɔ̃", "a": "a", "ont": "ˈɔ̃", "pour": "puʁ", "par": "paʁ",
    "sans": "sɑ̃", "plus": "ply", "tout": "tˈu", "tous": "tˈus", "toute": "tˈut",
    "navigateur": "naviɡatˈœʁ", "traitement": "tʁɛtmˈɑ̃", "s'effectue": "sefɛktˈy",
    "effectue": "efɛktˈy", "localement": "lokalmˈɑ̃", "appareil": "apaʁˈɛj",
    "rapide": "ʁapˈid", "privé": "pʁivˈe", "gratuit": "ɡʁatɥˈi", "cent": "sˈɑ̃", "100": "sˈɑ̃",
    "puretts": "pˈyʁ tˈe tˈe ˈɛs", "tts": "tˈe tˈe ˈɛs", "ia": "ˈi ˈa", "ai": "ˈɛj"
  };
  if (frLexicon[w]) return frLexicon[w];

  let s = w;
  // Strip silent final consonants (-e, -es, -s, -t, -d, -p, -x, -z) in polysyllabic words
  s = s
    .replace(/tion$/g, "sjˈɔ̃")
    .replace(/ment$/g, "mˈɑ̃")
    .replace(/eux$/g, "ˈø")
    .replace(/euse$/g, "ˈøz")
    .replace(/eur$/g, "ˈœʁ")
    .replace(/er$/g, "ˈe")
    .replace(/ez$/g, "ˈe")
    .replace(/es?$/g, "")
    .replace(/[stdpxz]$/g, "");

  s = s
    .replace(/eau/g, "o")
    .replace(/au/g, "o")
    .replace(/ou|où|oû/g, "u")
    .replace(/oi/g, "wa")
    .replace(/eu|œu/g, "ø")
    .replace(/ai|ei|è|ê|ë/g, "ɛ")
    .replace(/é/g, "e")
    .replace(/(?:an|am|en|em)(?![aàâeéèêiîoôuûy]|n|m)/g, "ɑ̃")
    .replace(/(?:in|im|ain|aim|ein)(?![aàâeéèêiîoôuûy]|n|m)/g, "ɛ̃")
    .replace(/(?:on|om)(?![aàâeéèêiîoôuûy]|n|m)/g, "ɔ̃")
    .replace(/ch/g, "ʃ")
    .replace(/gn/g, "ɲ")
    .replace(/ph/g, "f")
    .replace(/qu/g, "k")
    .replace(/gu(?=[eéèêiîy])/g, "ɡ")
    .replace(/c(?=[eéèêiîy])/g, "s")
    .replace(/ç/g, "s")
    .replace(/c/g, "k")
    .replace(/g(?=[eéèêiîy])/g, "ʒ")
    .replace(/g/g, "ɡ")
    .replace(/j/g, "ʒ")
    .replace(/r+/g, "ʁ")
    .replace(/u/g, "y")
    .replace(/h/g, "");

  if (!s.includes("ˈ")) {
    // Place French primary stress on final vowel
    s = s.replace(/([aɑeɛøœioɔuy])([^aɑeɛøœioɔuy]*)$/, "ˈ$1$2");
  }
  return s;
}

/**
 * Hindi (hi-IN) Devanagari & Hinglish to IPA G2P engine.
 * Implements Devanagari abugida consonant + matra + virama + nukta rules and word-final schwa deletion.
 */
/**
 * High-frequency Hindi (Devanagari & Romanized Hinglish / Indian English) lexicon
 * with authentic word-medial & word-final schwa deletion, retroflexion, and stress.
 */
const HI_LEXICON = {
  // Common Romanized Hinglish & Indian English words
  "puretts": "pjˈʊəɾ tˈiː tˈiː ˈɛs", "tts": "tˈiː tˈiː ˈɛs", "ai": "ˈeː ˈaːiː",
  "100": "sˈɔː", "१००": "sˈɔː",
  "namaste": "nəmˈəsteː", "namaskar": "nəməskˈaːɾ", "bharat": "bʱˈaːɾət", "india": "ˈɪɳɖɪjaː", "indian": "ˈɪɳɖɪjən",
  "hindi": "ɦˈɪndiː", "hinglish": "ɦˈɪŋɡlɪʃ", "dost": "dˈoːst", "dosto": "dˈoːstoː", "doston": "dˈoːstõː",
  "bhai": "bʱˈaːiː", "yaar": "jˈaːɾ", "kya": "kjˈaː", "kaise": "kˈɛːseː", "kaisa": "kˈɛːsaː", "kaisi": "kˈɛːsiː",
  "kyun": "kjˈũː", "kyunki": "kjˈũːkɪ", "kahan": "kəɦˈaː̃", "kab": "kˈəb", "kaun": "kˈɔːn", "kitna": "kˈɪtnaː",
  "hai": "ɦˈɛː", "hain": "ɦˈɛ̃ː", "ho": "ɦˈoː", "hoon": "ɦˈũː", "hun": "ɦˈũː", "tha": "tʰˈaː", "thi": "tʰˈiː", "the": "tʰˈeː",
  "aur": "ˈɔːɾ", "ya": "jˈaː", "lekin": "lˈeːkɪn", "magar": "mˈəɡəɾ", "par": "pˈəɾ", "phir": "pʰˈɪɾ", "fir": "fˈɪɾ",
  "bhi": "bʱˈiː", "hi": "ɦˈiː", "toh": "tˈoː", "to": "tˈoː", "na": "nˈaː", "nahi": "nəɦˈĩː", "nahin": "nəɦˈĩː", "mat": "mˈət",
  "haan": "ɦˈaː̃", "han": "ɦˈaː̃", "ji": "ʤˈiː", "achha": "ˈəʧʧʰaː", "acha": "ˈəʧʧʰaː", "theek": "ʈʰˈiːk", "thik": "ʈʰˈiːk",
  "bahut": "bəɦˈʊt", "bohot": "bˈoːɦoːt", "zyada": "zjˈaːdaː", "jyada": "ʤjˈaːdaː", "kam": "kˈəm", "sab": "sˈəb", "sabhi": "səbʱˈiː",
  "kuch": "kˈʊʧʰ", "kuchh": "kˈʊʧʰ", "koi": "kˈoːiː", "har": "ɦˈəɾ", "ek": "ˈeːk", "do": "dˈoː", "teen": "tˈiːn", "char": "ʧˈaːɾ",
  "main": "mˈɛ̃ː", "mai": "mˈɛ̃ː", "hum": "ɦˈəm", "tum": "tˈʊm", "aap": "ˈaːp", "aapka": "ˈaːpkaː", "aapki": "ˈaːpkiː", "aapke": "ˈaːpkeː",
  "mera": "mˈeːɾaː", "meri": "mˈeːɾiː", "mere": "mˈeːɾeː", "hamara": "ɦəmˈaːɾaː", "hamari": "ɦəmˈaːɾiː", "hamare": "ɦəmˈaːɾeː",
  "tumhara": "tʊmɦˈaːɾaː", "tumhari": "tʊmɦˈaːɾiː", "uska": "ˈʊskaː", "uski": "ˈʊskiː", "uske": "ˈʊskeː", "unka": "ˈʊnkaː", "unki": "ˈʊnkiː",
  "yeh": "jˈeː", "ye": "jˈeː", "woh": "ʋˈoː", "wo": "ʋˈoː", "is": "ˈɪs", "us": "ˈʊs", "in": "ˈɪn", "un": "ˈʊn",
  "mein": "mˈẽː", "me": "mˈẽː", "se": "sˈeː", "ko": "kˈoː", "ka": "kˈaː", "ki": "kˈiː", "ke": "kˈeː", "ne": "nˈeː",
  "pe": "pˈeː", "तक": "tˈək", "tak": "tˈək", "saath": "sˈaːtʰ", "sath": "sˈaːtʰ", "liye": "lˈɪjeː", "baad": "bˈaːd", "pehle": "pˈɛɦleː",
  "aaj": "ˈaːʤ", "kal": "kˈəl", "ab": "ˈəb", "abhi": "əbʱˈiː", "yahan": "jəɦˈaː̃", "wahan": "ʋəɦˈaː̃", "jahan": "ʤəɦˈaː̃",
  "kar": "kˈəɾ", "karna": "kˈəɾnaː", "karte": "kˈəɾteː", "karta": "kˈəɾtaː", "karti": "kˈəɾtiː", "kiya": "kɪjˈaː", "karein": "kəɾˈẽː", "karo": "kˈəɾoː",
  "hona": "ɦˈoːnaː", "hota": "ɦˈoːtaː", "hoti": "ɦˈoːtiː", "hote": "ɦˈoːteː", "hua": "ɦʊˈaː", "hui": "ɦʊˈiː", "hue": "ɦʊˈeː",
  "ja": "ʤˈaː", "jana": "ʤˈaːnaː", "jata": "ʤˈaːtaː", "jati": "ʤˈaːtiː", "jate": "ʤˈaːteː", "gaya": "ɡəjˈaː", "gayi": "ɡəjˈiː", "gaye": "ɡəjˈeː",
  "aa": "ˈaː", "aana": "ˈaːnaː", "aata": "ˈaːtaː", "aati": "ˈaːtiː", "aate": "ˈaːteː", "aaya": "ˈaːjaː", "aayi": "ˈaːjiː", "aaye": "ˈaːjeː",
  "de": "dˈeː", "dena": "dˈeːnaː", "deta": "dˈeːtaː", "deti": "dˈeːtiː", "dete": "dˈeːteː", "diya": "dɪjˈaː", "le": "lˈeː", "lena": "lˈeːnaː", "liya": "lɪjˈaː",
  "raha": "ɾəɦˈaː", "rahi": "ɾəɦˈiː", "rahe": "ɾəɦˈeː", "sakta": "sˈəktaː", "sakti": "sˈəktiː", "sakte": "sˈəkteː", "chahiye": "ʧˈaːɦɪjeː",
  "baat": "bˈaːt", "log": "lˈoːɡ", "logo": "lˈoːɡoː", "logon": "lˈoːɡõː", "time": "ʈˈaːɪm", "video": "ʋˈiːɖɪjoː", "channel": "ʧˈɛːnəl",
  "subscribe": "səbskɾˈaːɪb", "like": "lˈaːɪk", "share": "ʃˈeːəɾ", "comment": "kˈəmeɳʈ", "story": "sʈˈoːɾiː", "kahani": "kəɦˈaːniː",
  "zindagi": "zˈɪndəɡiː", "duniya": "dˈʊnɪjaː", "dil": "dˈɪl", "pyaar": "pjˈaːɾ", "pyar": "pjˈaːɾ", "paisa": "pˈɛːsaː", "kaam": "kˈaːm",
  "ghar": "ɡʱˈəɾ", "desh": "dˈeːʃ", "samay": "sˈəməj", "waqt": "ʋˈəkt", "tarah": "tˈəɾəɦ", "matlab": "mˈətləb", "zaroor": "zəɾˈuːɾ",
  "bilkul": "bˈɪlkʊl", "shayad": "ʃˈaːjəd", "अच्छा": "ˈəʧʧʰaː", "बहुत": "bəɦˈʊt", "नहीं": "nəɦˈĩː", "में": "mˈẽː", "मैं": "mˈɛ̃ː",
  "हैं": "ɦˈɛ̃ː", "है": "ɦˈɛː", "था": "tʰˈaː", "थी": "tʰˈiː", "थे": "tʰˈeː", "और": "ˈɔːɾ", "कि": "kˈɪ", "की": "kˈiː", "का": "kˈaː", "के": "kˈeː",
  "को": "kˈoː", "से": "sˈeː", "पर": "pˈəɾ", "यह": "jˈeː", "वह": "ʋˈoː", "इस": "ˈɪs", "उस": "ˈʊs", "एक": "ˈeːk", "हम": "ɦˈəm", "आप": "ˈaːp",
  "क्या": "kjˈaː", "कैसे": "kˈɛːseː", "क्यों": "kjˈõː", "कहाँ": "kəɦˈaː̃", "लेकिन": "lˈeːkɪn", "अगर": "ˈəɡəɾ", "तो": "tˈoː", "भी": "bʱˈiː", "ही": "ɦˈiː"
};

function phonemizeHindiWord(rawWord) {
  const w = rawWord.trim();
  if (!w) return "";
  const lower = w.toLowerCase();
  if (HI_LEXICON[lower]) return HI_LEXICON[lower];
  if (HI_LEXICON[w]) return HI_LEXICON[w];

  // If word is Latin/Romanized Hinglish or English inside Hindi script:
  // Apply Indian English / Hinglish phonological rules (retroflex t/d -> ʈ/ɖ, dental th/dh, vowel mapping)
  if (/^[a-z0-9'-]+$/i.test(lower)) {
    if (/^\d+$/.test(lower)) return lower;
    let rom = lower
      // Multi-char vowel & consonant clusters first
      .replace(/tion\b/g, "ʃən")
      .replace(/sion\b/g, "ʒən")
      .replace(/ture\b/g, "ʧəɾ")
      .replace(/ough/g, "oː")
      .replace(/igh/g, "aːɪ")
      .replace(/sh/g, "ʃ")
      .replace(/chh/g, "ʧʰ")
      .replace(/ch/g, "ʧ")
      .replace(/kh/g, "kʰ")
      .replace(/gh/g, "ɡʱ")
      .replace(/th/g, "tʰ")
      .replace(/dh/g, "dʱ")
      .replace(/ph/g, "pʰ")
      .replace(/bh/g, "bʱ")
      .replace(/zh/g, "ʒ")
      .replace(/ng/g, "ŋɡ")
      .replace(/nk/g, "ŋk")
      .replace(/aa/g, "aː")
      .replace(/ee/g, "iː")
      .replace(/oo/g, "uː")
      .replace(/ai/g, "ɛː")
      .replace(/au|ou/g, "ɔː")
      .replace(/ei|ey|ay/g, "eː")
      .replace(/oi|oy/g, "ɔɪ")
      // Word-final vowels in Hinglish (e.g., "karna" -> aː, "karke" -> eː, "kaho" -> oː, "rani" -> iː)
      .replace(/a\b/g, "aː")
      .replace(/e\b/g, "eː")
      .replace(/i\b/g, "iː")
      .replace(/o\b/g, "oː")
      .replace(/u\b/g, "uː")
      .replace(/y\b/g, "iː")
      // Medial short vowels in Hinglish
      .replace(/a/g, "ə")
      .replace(/e/g, "eː")
      .replace(/i/g, "ɪ")
      .replace(/o/g, "oː")
      .replace(/u/g, "ʊ")
      // Indian accent retroflex stops for bare 't' and 'd', tapped 'r', labiodental approximant 'ʋ'
      .replace(/t/g, "ʈ")
      .replace(/d/g, "ɖ")
      .replace(/c/g, "k")
      .replace(/q/g, "k")
      .replace(/x/g, "ks")
      .replace(/j/g, "ʤ")
      .replace(/v|w/g, "ʋ")
      .replace(/r/g, "ɾ")
      .replace(/h/g, "ɦ")
      .replace(/g/g, "ɡ")
      .replace(/y/g, "j");

    // Add primary stress marker on first long vowel or first syllable
    if (rom && !rom.includes("ˈ")) {
      if (/[aɪiʊueɛoɔ]ː/.test(rom)) {
        rom = rom.replace(/([aɪiʊueɛoɔ]ː)/, "ˈ$1");
      } else {
        rom = rom.replace(/([əaɪiʊueɛoɔ])/, "ˈ$1");
      }
    }
    return rom;
  }

  // Devanagari abugida parser with authentic right-to-left Hindi Schwa Deletion (हलन्त / श्वा लोप)
  // and weight-sensitive Hindi stress placement.
  const indepVowels = {
    "अ": "ə", "आ": "aː", "इ": "ɪ", "ई": "iː", "उ": "ʊ", "ऊ": "uː",
    "ऋ": "ɾɪ", "ए": "eː", "ऐ": "ɛː", "ओ": "oː", "औ": "ɔː", "ऑ": "ɔ", "ॲ": "ɛ"
  };
  const matras = {
    "ा": "aː", "ि": "ɪ", "ी": "iː", "ु": "ʊ", "ू": "uː",
    "ृ": "ɾɪ", "े": "eː", "ै": "ɛː", "ो": "oː", "ौ": "ɔː", "ॉ": "ɔ", "ॅ": "ɛ"
  };
  const consonants = {
    "क": "k", "ख": "kʰ", "ग": "ɡ", "घ": "ɡʱ", "ङ": "ŋ",
    "च": "ʧ", "छ": "ʧʰ", "ज": "ʤ", "झ": "ʤʱ", "ञ": "ɲ",
    "ट": "ʈ", "ठ": "ʈʰ", "ड": "ɖ", "ढ": "ɖʱ", "ण": "ɳ",
    "त": "t", "थ": "tʰ", "द": "d", "ध": "dʱ", "न": "n",
    "प": "p", "फ": "pʰ", "ब": "b", "भ": "bʱ", "म": "m",
    "य": "j", "र": "ɾ", "ल": "l", "व": "ʋ",
    "श": "ʃ", "ष": "ʂ", "स": "s", "ह": "ɦ",
    "क़": "k", "ख़": "x", "ग़": "ɣ", "ज़": "z", "ड़": "ɽ", "ढ़": "ɽʱ", "फ़": "f"
  };
  const nuktaMap = {
    "क": "k", "ख": "x", "ग": "ɣ", "ज": "z", "ड": "ɽ", "ढ": "ɽʱ", "फ": "f"
  };

  // Homorganic nasal resolver for Devanagari anusvara (ं) before a following stop consonant
  function resolveAnusvara(mark, nextCons) {
    if (mark === "ँ") return "\u0303";
    if (nextCons && "कखगघ".includes(nextCons)) return "ŋ";
    if (nextCons && "चछजझ".includes(nextCons)) return "ɲ";
    if (nextCons && "टठडढण".includes(nextCons)) return "ɳ";
    if (nextCons && "तथदधन".includes(nextCons)) return "n";
    if (nextCons && "पफबभम".includes(nextCons)) return "m";
    return "\u0303";
  }

  // 1. Parse Devanagari characters into linguistic syllable units (aksharas)
  const chars = Array.from(w);
  const len = chars.length;
  const units = [];
  let i = 0;

  while (i < len) {
    const c = chars[i];
    const next = i + 1 < len ? chars[i + 1] : "";
    const next2 = i + 2 < len ? chars[i + 2] : "";

    if (indepVowels[c]) {
      let vIpa = indepVowels[c];
      let nasalSuffix = "";
      let step = 1;
      // Handle decomposed ऑ (आ + ॅ)
      if (c === "आ" && next === "ॅ") {
        vIpa = "ɔ";
        step = 2;
      } else if (next === "ं" || next === "ँ") {
        nasalSuffix = resolveAnusvara(next, next2);
        step = 2;
      } else if (next === "ः") {
        nasalSuffix = "h";
        step = 2;
      }
      units.push({ type: "V", vowel: vIpa, nasal: nasalSuffix, inherent: false });
      i += step;
      continue;
    }

    if (consonants[c]) {
      // Special Hindi conjunct: ज्ञ (ज + ् + ञ) is pronounced /ɡj/ (ज्ञान -> ɡjaːn, विज्ञान -> ʋɪɡjaːn)
      if (c === "ज" && next === "्" && next2 === "ञ") {
        units.push({ type: "C", cons: "ɡ", vowel: "", nasal: "", inherent: false });
        // Advance past ज + ् so ञ is parsed as य (/j/) with its following matra/schwa
        chars[i + 2] = "य";
        i += 2;
        continue;
      }

      let consIpa = consonants[c];
      if (next === "़" && nuktaMap[c]) {
        consIpa = nuktaMap[c];
        i++;
      }

      const afterCons = i + 1 < len ? chars[i + 1] : "";
      if (afterCons === "्") {
        // Explicit virama (halant): consonant cluster with no vowel
        units.push({ type: "C", cons: consIpa, vowel: "", nasal: "", inherent: false });
        i += 2;
        continue;
      } else if (matras[afterCons]) {
        let vIpa = matras[afterCons];
        let nasalSuffix = "";
        let step = 2;
        const afterMatra = i + 2 < len ? chars[i + 2] : "";
        const afterMatra2 = i + 3 < len ? chars[i + 3] : "";
        if (afterMatra === "ं" || afterMatra === "ँ") {
          nasalSuffix = resolveAnusvara(afterMatra, afterMatra2);
          step++;
        } else if (afterMatra === "ः") {
          nasalSuffix = "h";
          step++;
        }
        units.push({ type: "CV", cons: consIpa, vowel: vIpa, nasal: nasalSuffix, inherent: false });
        i += step;
        continue;
      } else {
        // Consonant with inherent schwa (ə)
        let nasalSuffix = "";
        let step = 1;
        if (afterCons === "ं" || afterCons === "ँ") {
          const nextCons = i + 2 < len ? chars[i + 2] : "";
          nasalSuffix = resolveAnusvara(afterCons, nextCons);
          step++;
        } else if (afterCons === "ः") {
          nasalSuffix = "h";
          step++;
        }
        units.push({
          type: "CV",
          cons: consIpa,
          vowel: "ə",
          nasal: nasalSuffix,
          inherent: nasalSuffix === ""
        });
        i += step;
        continue;
      }
    }

    i++;
  }

  // 2. Apply Authentic Hindi Phonological Schwa Deletion Rules:
  // Rule A (Word-Final Schwa Deletion): Delete inherent word-final schwa in multi-akshara words.
  // Modern spoken Hindi deletes final schwa after clusters too (दर्द, दोस्त, वक्त, शब्द, शांत, शर्म),
  // keeping a light release vowel ONLY when final consonant is a glide/liquid (य/र/ल/व) after an obstruent (मित्र, पुत्र, सत्य).
  if (units.length > 1) {
    const lastIdx = units.length - 1;
    const lastU = units[lastIdx];
    const prevU = units[lastIdx - 1];
    const keepClusterRelease =
      prevU.type === "C" &&
      "jɾlʋ".includes(lastU.cons || "") &&
      prevU.cons !== lastU.cons &&
      !"ɾlʋjmnŋɲɳ".includes(prevU.cons || "");
    if (lastU.inherent && !keepClusterRelease) {
      lastU.vowel = "";
      lastU.inherent = false;
    }
  }

  // Rule B (Right-to-Left Word-Medial Schwa Deletion — Ohala 1983 VCəCV Rule):
  // Scanning right-to-left preserves correct root vowels in 4+ syllable words:
  // समझना -> səməʤʰnaː (NOT smajhna), बदलना -> bədəlnaː, निकलना -> nɪkəlnaː, ख़तरनाक -> xətəɾnaːk.
  for (let u = units.length - 2; u >= 1; u--) {
    const prevU = units[u - 1];
    const currU = units[u];
    const nextU = units[u + 1];
    const prevHasConsonantNasal = Boolean(prevU.nasal) && prevU.nasal !== "\u0303";
    if (
      currU.inherent &&
      Boolean(prevU.vowel) &&
      !prevHasConsonantNasal &&
      nextU.type !== "C" &&
      Boolean(nextU.vowel)
    ) {
      currU.vowel = "";
      currU.inherent = false;
    }
  }

  // Rule C (Spoken Hindi /əh/ vowel fronting):
  // When /ə/ precedes /h/ followed by a consonant or coda schwa (शहर, बहन, कहना, रहना, पहला, महल, ज़हर, लहर),
  // spoken Hindi fronts /ə/ -> /ɛ/ (ʃɛhəɾ, bɛhən, kɛhnaː, ɾɛhnaː, pɛhlaː).
  for (let u = 0; u < units.length - 1; u++) {
    const currU = units[u];
    const nextU = units[u + 1];
    if (currU.vowel === "ə" && !currU.nasal && nextU.cons === "ɦ" && (!nextU.vowel || nextU.vowel === "ə")) {
      currU.vowel = "ɛ";
    }
  }

  // 3. Weight-Sensitive Hindi Stress Placement (with final-consonant extrametricality, matching eSpeak-NG -v hi):
  // - Collect actual syllables (units that still have a vowel) and compute their phonological weight:
  //   superheavy (3): long vowel + coda consonant(s) OR short vowel + 2 coda consonants
  //   heavy (2): long vowel OR non-final closed syllable
  //   light (1): open short vowel OR word-final short CVC (extrametrical single coda: अमन ˈəmən, शहर ʃˈɛhəɾ, बहन bˈɛhən)
  const vowelUnitIndices = [];
  for (let u = 0; u < units.length; u++) {
    if (units[u].vowel) vowelUnitIndices.push(u);
  }
  const syls = [];
  for (let sIdx = 0; sIdx < vowelUnitIndices.length; sIdx++) {
    const u = vowelUnitIndices[sIdx];
    const isLastSyl = sIdx === vowelUnitIndices.length - 1;
    const hasLong = units[u].vowel.includes("ː");
    const hasConsNasal = Boolean(units[u].nasal) && units[u].nasal !== "\u0303";
    const nextVowelU = isLastSyl ? units.length : vowelUnitIndices[sIdx + 1];
    const codaCount = (hasConsNasal ? 1 : 0) + (nextVowelU - u - 1);
    let weight = 1;
    if (hasLong && codaCount >= 1) {
      weight = 3;
    } else if (!hasLong && codaCount >= 2) {
      weight = 3;
    } else if (hasLong) {
      weight = 2;
    } else if (codaCount >= 1 && !isLastSyl) {
      weight = 2;
    }
    syls.push({ u, weight });
  }

  let stressedIdx = -1;
  if (syls.length === 1) {
    stressedIdx = syls[0].u;
  } else if (syls.length >= 2) {
    const lastSyl = syls[syls.length - 1];
    const nonFinal = syls.slice(0, -1);
    const maxNonFinalWeight = Math.max(...nonFinal.map(s => s.weight));
    // A final superheavy syllable (e.g. आवाज़ aː.ʋaːz, ख़तरनाक xə.təɾ.naːk, इंतज़ार ɪn.tə.zaːɾ) takes stress;
    // or a heavy final when all preceding syllables are light (e.g. सुनी sʊ.niː, अभी ə.bʰiː, वही ʋə.hiː).
    // Otherwise, stress the rightmost heaviest NON-FINAL syllable (पीछे pˈiːʧʰeː, देखना dˈeːkʰnaː, कमरे kˈəmɾeː, सन्नाटा sənnˈaːʈaː)!
    if (lastSyl.weight >= 3 || (lastSyl.weight > maxNonFinalWeight)) {
      stressedIdx = lastSyl.u;
    } else {
      for (let s = nonFinal.length - 1; s >= 0; s--) {
        if (nonFinal[s].weight === maxNonFinalWeight) {
          stressedIdx = nonFinal[s].u;
          break;
        }
      }
    }
  }

  let ipa = "";
  for (let u = 0; u < units.length; u++) {
    const unit = units[u];
    const stressMark = u === stressedIdx ? "ˈ" : "";
    ipa += (unit.cons || "") + stressMark + (unit.vowel || "") + (unit.nasal || "");
  }

  return ipa;
}

/**
 * Japanese (ja-JP) Kanji/Hiragana/Katakana/Romaji to IPA G2P engine for Kokoro-82M.
 */
const JA_KANJI_MAP = [
  ["こんにちは", "こんにちわ"], ["こんばんは", "こんばんわ"], ["これは", "これわ"], ["へようこそ", "えよーこそ"],
  ["人工知能", "じんこーちのー"], ["音声合成", "おんせいごーせい"], ["音声", "おんせい"],
  ["変換", "へんかん"], ["処理", "しょり"], ["完全", "かんぜん"], ["無料", "むりょー"],
  ["高速", "こーそく"], ["安全", "あんぜん"], ["直接", "ちょくせつ"], ["動作", "どーさ"],
  ["無制限", "むせいげん"], ["登録", "とーろく"], ["不要", "ふよー"], ["日本語", "にほんご"],
  ["日本", "にほん"], ["東京", "とーきょー"], ["世界", "せかい"], ["今日", "きょー"],
  ["明日", "あした"], ["昨日", "きのー"], ["私", "わたし"], ["僕", "ぼく"],
  ["彼", "かれ"], ["彼女", "かのじょ"], ["先生", "せんせい"], ["学生", "がくせい"],
  ["言葉", "ことば"], ["文章", "ぶんしょー"], ["文字", "もじ"], ["読", "よ"],
  ["聞", "き"], ["話", "はな"], ["声", "こえ"], ["音", "おと"], ["新", "あたら"],
  ["時間", "じかん"], ["今", "いま"], ["人", "ひと"], ["方", "かた"], ["本", "ほん"],
  ["一", "いち"], ["二", "に"], ["三", "さん"], ["四", "よん"], ["五", "ご"],
  ["六", "ろく"], ["七", "なな"], ["八", "はち"], ["九", "きゅー"], ["十", "じゅー"],
  ["百", "ひゃく"], ["千", "せん"], ["万", "まん"], ["100%", "ひゃくパーセント"],
  ["PureTTS", "ピュアティーティーエス"], ["TTS", "ティーティーエス"], ["AI", "エーアイ"]
];

const JA_DIGRAPHS = {
  "きゃ": "kʲa", "きゅ": "kʲɯ", "きょ": "kʲo",
  "しゃ": "ɕa", "しゅ": "ɕɯ", "しょ": "ɕo",
  "ちゃ": "ʧa", "ちゅ": "ʧɯ", "ちょ": "ʧo",
  "にゃ": "ɲa", "にゅ": "ɲɯ", "にょ": "ɲo",
  "ひゃ": "ça", "ひゅ": "çɯ", "ひょ": "ço",
  "みゃ": "mʲa", "みゅ": "mʲɯ", "みょ": "mʲo",
  "りゃ": "ɾʲa", "りゅ": "ɾʲɯ", "りょ": "ɾʲo",
  "ぎゃ": "ɡʲa", "ぎゅ": "ɡʲɯ", "ぎょ": "ɡʲo",
  "じゃ": "ʤa", "じゅ": "ʤɯ", "じょ": "ʤo",
  "びゃ": "bʲa", "びゅ": "bʲɯ", "びょ": "bʲo",
  "ぴゃ": "pʲa", "ぴゅ": "pʲɯ", "ぴょ": "pʲo",
  "ふぁ": "ɸa", "ふぃ": "ɸi", "ふぇ": "ɸe", "ふぉ": "ɸo",
  "てぃ": "ti", "でぃ": "di", "うぃ": "wi", "うぇ": "we", "うぉ": "wo"
};

const JA_MONOGRAPHS = {
  "あ": "a", "い": "i", "う": "ɯ", "え": "e", "お": "o",
  "ぁ": "a", "ぃ": "i", "ぅ": "ɯ", "ぇ": "e", "ぉ": "o",
  "か": "ka", "き": "kʲi", "く": "kɯ", "け": "ke", "こ": "ko",
  "さ": "sa", "し": "ɕi", "す": "sɯ", "せ": "se", "そ": "so",
  "た": "ta", "ち": "ʧi", "つ": "tsɯ", "て": "te", "と": "to",
  "な": "na", "に": "ɲi", "ぬ": "nɯ", "ね": "ne", "の": "no",
  "は": "ha", "ひ": "çi", "ふ": "ɸɯ", "へ": "he", "ほ": "ho",
  "ま": "ma", "み": "mʲi", "む": "mɯ", "め": "me", "も": "mo",
  "や": "ja", "ゆ": "jɯ", "よ": "jo", "ゃ": "ja", "ゅ": "jɯ", "ょ": "jo",
  "ら": "ɾa", "り": "ɾʲi", "る": "ɾɯ", "れ": "ɾe", "ろ": "ɾo",
  "わ": "wa", "を": "o", "ん": "ɴ",
  "が": "ɡa", "ぎ": "ɡʲi", "ぐ": "ɡɯ", "げ": "ɡe", "ご": "ɡo",
  "ざ": "dza", "じ": "ʤi", "ず": "dzɯ", "ぜ": "dze", "ぞ": "dzo",
  "だ": "da", "ぢ": "ʤi", "づ": "dzɯ", "で": "de", "ど": "do",
  "ば": "ba", "び": "bʲi", "ぶ": "bɯ", "べ": "be", "ぼ": "bo",
  "ぱ": "pa", "ぴ": "pʲi", "ぷ": "pɯ", "ぺ": "pe", "ぽ": "po",
  "ゔ": "vɯ", "ー": "ː"
};

function phonemizeJapaneseText(text) {
  let s = text
    .replace(/。/g, ". ")
    .replace(/、/g, ", ")
    .replace(/！/g, "! ")
    .replace(/？/g, "? ")
    .replace(/「|」|『|』/g, " ");

  for (const [kanji, reading] of JA_KANJI_MAP) {
    s = s.split(kanji).join(reading);
  }

  // Convert Katakana (ァ-ヶ) to Hiragana (ぁ-ゖ)
  let hira = "";
  for (const ch of s) {
    const code = ch.charCodeAt(0);
    if (code >= 0x30A1 && code <= 0x30F6) {
      hira += String.fromCharCode(code - 0x60);
    } else {
      hira += ch;
    }
  }

  const chars = Array.from(hira);
  let out = "";
  let i = 0;
  while (i < chars.length) {
    const c = chars[i];
    const next = i + 1 < chars.length ? chars[i + 1] : "";
    const pair = c + next;

    if (JA_DIGRAPHS[pair]) {
      out += JA_DIGRAPHS[pair];
      i += 2;
      continue;
    }
    if (c === "っ") {
      // Geminate next consonant
      const nextPh = JA_DIGRAPHS[next + (chars[i + 2] || "")] || JA_MONOGRAPHS[next] || "";
      if (nextPh) {
        out += nextPh[0];
      }
      i++;
      continue;
    }
    if (JA_MONOGRAPHS[c]) {
      // Particle は before space/punctuation or after noun phrases is often /wa/, keep natural
      out += JA_MONOGRAPHS[c];
      i++;
      continue;
    }
    if (/[,;:.!?—…\s]/.test(c)) {
      out += c;
      i++;
      continue;
    }
    if (/[A-Za-z]/.test(c)) {
      out += c.toLowerCase();
      i++;
      continue;
    }
    i++;
  }

  return out.replace(/\s+/g, " ").trim().normalize("NFD");
}

/**
 * Mandarin Chinese (zh-CN) Hanzi & Pinyin to IPA G2P engine for Kokoro-82M.
 * Lazily imports `pinyin-pro` in the worker when a Chinese voice is selected, with built-in fallback.
 */
let pinyinProModule = null;
async function getPinyinArray(text) {
  if (!pinyinProModule) {
    const cdnUrls = [
      "https://cdn.jsdelivr.net/npm/pinyin-pro@3.26.0/+esm",
      "https://esm.sh/pinyin-pro@3.18.2"
    ];
    for (const url of cdnUrls) {
      try {
        const mod = await import(url);
        if (mod && typeof mod.pinyin === "function") {
          pinyinProModule = mod;
          break;
        }
      } catch (e) {
        console.warn(`Could not load pinyin-pro from ${url}:`, e);
      }
    }
  }
  if (pinyinProModule && typeof pinyinProModule.pinyin === "function") {
    return pinyinProModule.pinyin(text, { toneType: "num", type: "array", nonZh: "consecutive" });
  }
  return [text];
}

const ZH_FALLBACK_CHAR_MAP = {
  "你": "ni3", "好": "hao3", "欢": "huan1", "迎": "ying2", "使": "shi3", "用": "yong4",
  "这": "zhe4", "是": "shi4", "一": "yi1", "个": "ge4", "完": "wan2", "全": "quan2",
  "免": "mian3", "费": "fei4", "的": "de0", "人": "ren2", "工": "gong1", "智": "zhi4",
  "能": "neng2", "语": "yu3", "音": "yin1", "合": "he2", "成": "cheng2", "工": "gong1",
  "具": "ju4", "所": "suo3", "有": "you3", "处": "chu3", "理": "li3", "都": "dou1",
  "在": "zai4", "您": "nin2", "浏": "liu2", "览": "lan3", "器": "qi4", "中": "zhong1",
  "本": "ben3", "地": "di4", "运": "yun4", "行": "xing2", "快": "kuai4", "速": "su4",
  "私": "si1", "密": "mi4", "且": "qie3", "百": "bai3", "分": "fen1", "之": "zhi1"
};

const ZH_TONE_ARROWS = { "1": "→", "2": "↗", "3": "↓", "4": "↘", "5": "", "0": "" };

function pinyinSyllableToIPA(rawSyl) {
  const s = rawSyl.toLowerCase().trim();
  if (!s) return "";
  const m = s.match(/^([a-züv]+)([0-5])?$/);
  if (!m) return s;

  let base = m[1].replace(/v/g, "ü");
  const tone = m[2] || "0";
  const arrow = ZH_TONE_ARROWS[tone] || "";

  // Handle zero-initial w- and y- spellings in Pinyin
  if (base.startsWith("yu")) base = "ü" + base.slice(2);
  else if (base.startsWith("yi")) base = "i" + base.slice(2);
  else if (base.startsWith("y")) base = "i" + base.slice(1);
  else if (base.startsWith("wu")) base = "u" + base.slice(2);
  else if (base.startsWith("w")) base = "u" + base.slice(1);

  // Native Kokoro-82M Mandarin affricate tokens (ʨ, ʨʰ, ʦ, ʦʰ, ʈʂ, ʈʂʰ)
  const initials = [
    ["zh", "ʈʂ"], ["ch", "ʈʂʰ"], ["sh", "ʂ"],
    ["b", "p"], ["p", "pʰ"], ["m", "m"], ["f", "f"],
    ["d", "t"], ["t", "tʰ"], ["n", "n"], ["l", "l"],
    ["g", "k"], ["k", "kʰ"], ["h", "x"],
    ["j", "ʨ"], ["q", "ʨʰ"], ["x", "ɕ"],
    ["r", "ɻ"], ["z", "ʦ"], ["c", "ʦʰ"], ["s", "s"]
  ];

  let initIpa = "";
  let initRaw = "";
  for (const [k, v] of initials) {
    if (base.startsWith(k)) {
      initIpa = v;
      initRaw = k;
      base = base.slice(k.length);
      break;
    }
  }

  // After j, q, x, 'u' is always /y/ (ü)
  if ((initRaw === "j" || initRaw === "q" || initRaw === "x") && base.startsWith("u")) {
    base = "ü" + base.slice(1);
  }

  const finals = {
    "i": ["zh", "ch", "sh", "r", "z", "c", "s"].includes(initRaw) ? "ɨ" : "i",
    "u": "u", "ü": "y",
    "a": "a", "ia": "ja", "ua": "wa",
    "o": "wo", "uo": "wo",
    "e": "ɤ", "ie": "jɛ", "üe": "ɥɛ", "ue": "ɥɛ",
    "er": "ɚ",
    "ai": "aj", "uai": "waj",
    "ei": "ej", "ui": "wej", "uei": "wej",
    "ao": "aw", "iao": "jaw",
    "ou": "ow", "iu": "jow", "iou": "jow",
    "an": "an", "ian": "jɛn", "uan": "wan", "üan": "ɥɛn",
    "en": "ən", "in": "in", "un": "wən", "uen": "wən", "ün": "yn",
    "ang": "ɑŋ", "iang": "jɑŋ", "uang": "wɑŋ",
    "eng": "əŋ", "ing": "iŋ", "ueng": "wəŋ", "ong": "ʊŋ", "iong": "jʊŋ"
  };

  const finalIpa = finals[base] || base;
  return `${initIpa}${finalIpa}${arrow}`;
}

async function phonemizeChineseText(text) {
  const normalized = text
    .replace(/100%/g, "百分之百")
    .replace(/PureTTS/gi, " pˈjʊɹ tˈiː tˈiː ˈɛs ")
    .replace(/。/g, ". ")
    .replace(/，|、/g, ", ")
    .replace(/！/g, "! ")
    .replace(/？/g, "? ")
    .replace(/；/g, "; ")
    .replace(/：/g, ": ")
    .replace(/——/g, "— ")
    .replace(/[《》「」『』【】〈〉]/g, " ")
    .replace(/[“”‘’]/g, "");

  // Replace known characters if pinyin-pro fails to load offline
  const arr = await getPinyinArray(normalized);

  // Apply Mandarin Tone 3 Sandhi: consecutive Tone 3 syllables (3 + 3 -> 2 + 3)
  const sandhiArr = arr.slice();
  for (let i = 0; i < sandhiArr.length - 1; i++) {
    const cur = (sandhiArr[i] || "").trim();
    const nxt = (sandhiArr[i + 1] || "").trim();
    if (/^[a-züv]+3$/i.test(cur) && /^[a-züv]+3$/i.test(nxt)) {
      sandhiArr[i] = cur.slice(0, -1) + "2";
    }
  }

  const out = [];
  for (const item of sandhiArr) {
    const trimmed = item.trim();
    if (!trimmed) continue;
    if (/^[,;:.!?—…]+$/.test(trimmed)) {
      if (out.length > 0) out[out.length - 1] += trimmed;
      continue;
    }
    if (/^[a-züv]+[0-5]$/i.test(trimmed)) {
      out.push(pinyinSyllableToIPA(trimmed));
    } else if (/[\u4e00-\u9fff]/.test(trimmed)) {
      for (const ch of trimmed) {
        if (ZH_FALLBACK_CHAR_MAP[ch]) {
          out.push(pinyinSyllableToIPA(ZH_FALLBACK_CHAR_MAP[ch]));
        }
      }
    } else {
      const cleaned = trimmed.replace(/[^a-zA-Zɑɐɒæβɔɕçɖðʤəɚɛɜɟɡɥɨɪʝɯɰŋɳɲɴøɸθœɹɾɻʁɽʂʃʈʧʊʋʌɣɤχʎʒʔˈˌː↓→↗↘,.;:!?—…\s]/g, "").trim();
      if (cleaned) out.push(cleaned);
    }
  }
  return out.join(" ").replace(/\s+/g, " ").trim().normalize("NFD");
}

/**
 * Standard Hochdeutsch German (de-DE) G2P engine for Kokoro-82M (114-token IPA vocabulary).
 * Features:
 *  - Full German number-to-IPA (0–9999), hyphenated compound splitting, and 180+ word high-frequency lexicon
 *  - Uses strictly valid Kokoro IPA tokens: ɡ (never ASCII g!), ɔɪ (never ʏ!), ç, x, ʃ, ʧ, ʁ, ɐ, ə, ɛ, ɪ, ɔ, ʊ, œ, ø, y, ŋ
 *  - Proper consonant cluster rules (tsch, sch, chs, ck, tz, dt, qu, ph, sp/st after prefixes), lax vs. tense vowels,
 *    double-consonant simplification, intervocalic s -> z, vocalized coda -r -> ɐ, word-final -ig -> -ɪç,
 *    true end-of-word Auslautverhärtung (never broken by Unicode \b), and German prefix/suffix stress placement.
 */
const DE_LEXICON = {
  // Articles, pronouns, prepositions, conjunctions
  "der": "deːɐ", "die": "diː", "das": "das", "den": "deːn", "dem": "deːm", "des": "dɛs",
  "ein": "aɪn", "eine": "ˈaɪnə", "einer": "ˈaɪnɐ", "einem": "ˈaɪnəm", "einen": "ˈaɪnən", "eines": "ˈaɪnəs",
  "kein": "kˈaɪn", "keine": "kˈaɪnə", "keiner": "kˈaɪnɐ", "keinem": "kˈaɪnəm", "keinen": "kˈaɪnən",
  "und": "ʊnt", "oder": "ˈoːdɐ", "aber": "ˈaːbɐ", "denn": "dɛn", "sondern": "zˈɔndɐn", "doch": "dɔx",
  "nicht": "nˈɪçt", "nichts": "nˈɪçts", "nie": "nˈiː", "niemals": "nˈiːmaːls", "ja": "jˈaː", "nein": "nˈaɪn",
  "mit": "mɪt", "von": "fɔn", "vom": "fɔm", "für": "fyːɐ", "auf": "aʊf", "aus": "aʊs", "bei": "baɪ", "beim": "baɪm",
  "nach": "naːx", "vor": "foːɐ", "über": "ˈyːbɐ", "unter": "ˈʊntɐ", "zwischen": "tsvˈɪʃən", "durch": "dˈʊʁç",
  "gegen": "ɡˈeːɡən", "ohne": "ˈoːnə", "um": "ʊm", "zu": "tsuː", "zum": "tsʊm", "zur": "tsuːɐ", "in": "ɪn", "im": "ɪm",
  "ins": "ɪns", "an": "an", "am": "am", "ans": "ans", "bis": "bɪs", "seit": "zaɪt", "während": "vˈɛːʁənt", "wegen": "vˈeːɡən",
  "ich": "ɪç", "mich": "mɪç", "mir": "miːɐ", "du": "duː", "dich": "dɪç", "dir": "diːɐ",
  "er": "eːɐ", "ihn": "iːn", "ihm": "iːm", "sie": "ziː", "ihnen": "ˈiːnən", "es": "ɛs",
  "wir": "viːɐ", "uns": "ʊns", "ihr": "iːɐ", "euch": "ɔɪç", "sich": "zɪç", "man": "man",
  "mein": "mˈaɪn", "meine": "mˈaɪnə", "meinem": "mˈaɪnəm", "meinen": "mˈaɪnən", "meiner": "mˈaɪnɐ",
  "dein": "dˈaɪn", "deine": "dˈaɪnə", "sein": "zˈaɪn", "seine": "zˈaɪnə", "seinem": "zˈaɪnəm", "seinen": "zˈaɪnən",
  "ihre": "ˈiːʁə", "ihrem": "ˈiːʁəm", "ihren": "ˈiːʁən", "ihrer": "ˈiːʁɐ", "ihres": "ˈiːʁəs",
  "unser": "ˈʊnzɐ", "unsere": "ˈʊnzəʁə", "unserem": "ˈʊnzəʁəm", "unseren": "ˈʊnzəʁən",
  "dies": "dˈiːs", "diese": "dˈiːzə", "dieser": "dˈiːzɐ", "dieses": "dˈiːzəs", "diesem": "dˈiːzəm", "diesen": "dˈiːzən",
  "alle": "ˈalə", "alles": "ˈaləs", "allem": "ˈaləm", "allen": "ˈalən", "jeder": "jˈeːdɐ", "jede": "jˈeːdə", "jedes": "jˈeːdəs",
  "wie": "viː", "was": "vas", "wer": "veːɐ", "wo": "voː", "wann": "van", "warum": "vaʁˈʊm", "weil": "vaɪl",
  "dass": "das", "wenn": "vɛn", "als": "als", "ob": "ɔp", "so": "zoː", "auch": "ˈaʊx", "noch": "nɔx", "schon": "ʃoːn",
  "nur": "nuːɐ", "sehr": "zˈeːɐ", "mehr": "mˈeːɐ", "viel": "fˈiːl", "viele": "fˈiːlə", "vielen": "fˈiːlən",
  "immer": "ˈɪmɐ", "wieder": "vˈiːdɐ", "jetzt": "jˈɛtst", "heute": "hˈɔɪtə", "morgen": "mˈɔʁɡən", "gestern": "ɡˈɛstɐn",
  "hier": "hˈiːɐ", "dort": "dˈɔʁt", "da": "daː", "dann": "dan", "also": "ˈalzoː", "ganz": "ɡˈants", "gerne": "ɡˈɛʁnə", "gern": "ɡˈɛʁn",
  // Core verbs & modals
  "ist": "ɪst", "sind": "zɪnt", "bin": "bɪn", "bist": "bɪst", "seid": "zaɪt", "war": "vaːɐ", "waren": "vˈaːʁən", "gewesen": "ɡəvˈeːzən",
  "hat": "hat", "habe": "hˈaːbə", "haben": "hˈaːbən", "hast": "hast", "hatte": "hˈatə", "hatten": "hˈatən",
  "wird": "vɪʁt", "werde": "vˈeːɐdə", "werden": "vˈeːɐdən", "wurde": "vˈʊʁdə", "wurden": "vˈʊʁdən", "würde": "vˈyʁdə",
  "kann": "kan", "kannst": "kanst", "können": "kˈœnən", "könnte": "kˈœntə", "konnte": "kˈɔntə",
  "muss": "mʊs", "müssen": "mˈysən", "musste": "mˈʊstə", "soll": "zɔl", "sollen": "zˈɔlən", "sollte": "zˈɔltə",
  "will": "vɪl", "wollen": "vˈɔlən", "wollte": "vˈɔltə", "darf": "daʁf", "dürfen": "dˈyʁfən", "mag": "maːk", "möchte": "mˈœçtə",
  "macht": "mˈaxt", "machen": "mˈaxən", "geht": "ɡˈeːt", "gehen": "ɡˈeːən", "kommt": "kˈɔmt", "kommen": "kˈɔmən",
  "gibt": "ɡˈiːpt", "geben": "ɡˈeːbən", "sagt": "zˈaːkt", "sagen": "zˈaːɡən", "sieht": "zˈiːt", "sehen": "zˈeːən",
  "weiß": "vˈaɪs", "wissen": "vˈɪsən", "läuft": "lˈɔɪft", "laufen": "lˈaʊfən", "spricht": "ʃpʁˈɪçt", "sprechen": "ʃpʁˈɛçən",
  "liest": "lˈiːst", "lesen": "lˈeːzən", "schreiben": "ʃʁˈaɪbən", "hören": "hˈøːʁən", "arbeiten": "ˈaʁbaɪtən",
  "verstehen": "fɛɐʃtˈeːən", "funktioniert": "fʊŋktsjonˈiːɐt", "funktionieren": "fʊŋktsjonˈiːʁən",
  // Common adjectives, nouns, greetings & tech/PureTTS terms
  "hallo": "hˈaloː", "guten": "ɡˈuːtən", "tag": "tˈaːk", "abend": "ˈaːbənt", "nacht": "nˈaxt", "danke": "dˈaŋkə", "bitte": "bˈɪtə",
  "willkommen": "vɪlkˈɔmən", "herzlich": "hˈɛʁtslɪç", "puretts": "pjˈuːɐ tˈeː tˈeː ˈɛs", "tts": "tˈeː tˈeː ˈɛs", "ki": "kˈaː ˈiː",
  "deutsch": "dˈɔɪʧ", "deutsche": "dˈɔɪʧə", "deutschen": "dˈɔɪʧən", "deutschland": "dˈɔɪʧlant", "österreich": "ˈøːstəʁaɪç", "schweiz": "ʃvˈaɪts",
  "sprache": "ʃpʁˈaːxə", "stimme": "ʃtˈɪmə", "stimmen": "ʃtˈɪmən", "text": "tˈɛkst", "texte": "tˈɛkstə", "wort": "vˈɔʁt", "wörter": "vˈœʁtɐ",
  "studio": "ʃtˈuːdjoː", "audio": "ˈaʊdjoː", "video": "vˈiːdeoː", "browser": "bʁˈaʊzɐ", "computer": "kɔmpjˈuːtɐ", "internet": "ˈɪntɐnɛt",
  "komplett": "kɔmplˈɛt", "kostenlos": "kˈɔstənloːs", "kostenloses": "kˈɔstənloːzəs", "kostenlose": "kˈɔstənloːzə",
  "künstlich": "kˈynstlɪç", "künstliche": "kˈynstlɪçə", "künstlicher": "kˈynstlɪçɐ", "künstlichen": "kˈynstlɪçən",
  "intelligenz": "ɪntɛliɡˈɛnts", "direkt": "diʁˈɛkt", "privat": "pʁivˈaːt", "schnell": "ʃnˈɛl", "schneller": "ʃnˈɛlɐ",
  "zeichen": "tsˈaɪçən", "zeichenlimits": "tsˈaɪçənlɪmɪts", "limit": "lˈɪmɪt", "limits": "lˈɪmɪts",
  "prozent": "pʁotsˈɛnt", "euro": "ˈɔɪʁoː", "qualität": "kvalitˈɛːt", "natürlich": "natˈyːɐlɪç", "einfach": "ˈaɪnfax",
  "vielleicht": "filˈaɪçt", "eigentlich": "ˈaɪɡəntlɪç", "wirklich": "vˈɪʁklɪç", "wichtig": "vˈɪçtɪç", "richtig": "ʁˈɪçtɪç",
  "fertig": "fˈɛʁtɪç", "möglich": "mˈøːklɪç", "gut": "ɡˈuːt", "gute": "ɡˈuːtə", "groß": "ɡʁˈoːs", "große": "ɡʁˈoːsə",
  "klein": "klˈaɪn", "neu": "nˈɔɪ", "neue": "nˈɔɪə", "neuen": "nˈɔɪən", "alt": "ˈalt", "schön": "ʃˈøːn",
  "mensch": "mˈɛnʃ", "menschen": "mˈɛnʃən", "welt": "vˈɛlt", "zeit": "tsˈaɪt", "jahr": "jˈaːɐ", "jahre": "jˈaːʁə", "jahren": "jˈaːʁən",
  "leben": "lˈeːbən", "arbeit": "ˈaʁbaɪt", "land": "lˈant", "stadt": "ʃtˈat", "haus": "hˈaʊs", "häuser": "hˈɔɪzɐ",
  "frage": "fʁˈaːɡə", "antwort": "ˈantvɔʁt", "beispiel": "bˈaɪʃpiːl", "problem": "pʁoblˈeːm", "system": "zʏstˈeːm".replace("ʏ", "y"),
  "gerät": "ɡəʁˈɛːt", "datei": "datˈaɪ", "daten": "dˈaːtən", "datenschutz": "dˈaːtənʃʊts", "sicherheit": "zˈɪçɐhaɪt",
  "geschichte": "ɡəʃˈɪçtə", "zukunft": "tsˈuːkʊnft", "musik": "muzˈiːk", "buch": "bˈuːx", "bücher": "bˈyːçɐ"
};

function numberToGermanIPA(n) {
  if (!Number.isFinite(n) || n < 0) return "";
  const units = ["nˈʊl", "ˈaɪns", "tsvˈaɪ", "dʁˈaɪ", "fˈiːɐ", "fˈynf", "zˈɛks", "zˈiːbən", "ˈaxt", "nˈɔɪn"];
  const teens = ["tsˈeːn", "ˈɛlf", "tsvˈœlf", "dʁˈaɪtseːn", "fˈɪʁtseːn", "fˈynftseːn", "zˈɛçtseːn", "zˈiːptseːn", "ˈaxttseːn", "nˈɔɪntseːn"];
  const tens = ["", "", "tsvˈantsɪç", "dʁˈaɪsɪç", "fˈɪʁtsɪç", "fˈynftsɪç", "zˈɛçtsɪç", "zˈiːptsɪç", "ˈaxtsɪç", "nˈɔɪntsɪç"];
  if (n < 10) return units[n];
  if (n < 20) return teens[n - 10];
  if (n < 100) {
    const t = Math.floor(n / 10);
    const u = n % 10;
    if (u === 0) return tens[t];
    const uStr = u === 1 ? "ˈaɪn" : units[u];
    return `${uStr}ʊnt${tens[t].replace("ˈ", "")}`;
  }
  if (n < 1000) {
    const h = Math.floor(n / 100);
    const rem = n % 100;
    const hStr = h === 1 ? "ˈaɪnhʊndɐt" : `${units[h]}hʊndɐt`;
    return rem === 0 ? hStr : `${hStr} ${numberToGermanIPA(rem)}`;
  }
  if (n < 10000) {
    const th = Math.floor(n / 1000);
    const rem = n % 1000;
    const thStr = th === 1 ? "ˈaɪntaʊzənt" : `${units[th]}taʊzənt`;
    return rem === 0 ? thStr : `${thStr} ${numberToGermanIPA(rem)}`;
  }
  return String(n);
}

function phonemizeGermanWord(rawWord) {
  const w = rawWord.toLowerCase().trim();
  if (!w) return "";
  if (/^\d+$/.test(w)) return numberToGermanIPA(parseInt(w, 10));
  if (w.includes("-")) {
    return w.split("-").filter(Boolean).map(part => phonemizeGermanWord(part)).join(" ");
  }
  if (DE_LEXICON[w]) return DE_LEXICON[w];

  // Detect unstressed inseparable prefixes so stress lands on the root syllable
  let prefixIpa = "";
  let stem = w;
  if (w.length >= 5) {
    const insep = [
      ["ver", "fɛɐ"], ["zer", "tsɛɐ"], ["ent", "ɛnt"], ["emp", "ɛmp"],
      ["be", "bə"], ["ge", "ɡə"], ["er", "ɛɐ"]
    ];
    for (const [pref, pIpa] of insep) {
      if (w.startsWith(pref) && !/^[aeiouäöü]/.test(w.slice(pref.length))) {
        prefixIpa = pIpa;
        stem = w.slice(pref.length);
        break;
      }
    }
  }

  let s = stem
    // 1. Multi-letter consonant clusters FIRST (order is critical!)
    .replace(/tzsch|tsch/g, "ʧ")
    .replace(/sch/g, "ʃ")
    .replace(/^sp/, "ʃp")
    .replace(/^st/, "ʃt")
    .replace(/chs/g, "ks")
    .replace(/ck/g, "k")
    .replace(/tz/g, "ts")
    .replace(/dt/g, "t")
    .replace(/ph/g, "f")
    .replace(/th/g, "t")
    .replace(/qu/g, "k𝒱")
    // 2. Diphthongs & long vowels with lengthening 'h' (strictly Kokoro-valid: ɔɪ, NOT ɔʏ!)
    .replace(/äu|eu/g, "ɔɪ")
    .replace(/ei|ai|ey|ay/g, "aɪ")
    .replace(/au/g, "aʊ")
    .replace(/ie/g, "iː")
    .replace(/aa/g, "aː")
    .replace(/ee/g, "eː")
    .replace(/oo/g, "oː")
    .replace(/äh/g, "ɛː")
    .replace(/öh/g, "øː")
    .replace(/üh/g, "yː")
    .replace(/ah/g, "aː")
    .replace(/eh/g, "eː")
    .replace(/ih/g, "iː")
    .replace(/oh/g, "oː")
    .replace(/uh/g, "uː")
    // 3. ch (ach-Laut after back vowels a/o/u/aʊ, ich-Laut elsewhere)
    .replace(/(aʊ|[aou]ː?)ch/g, "$1x")
    .replace(/ch/g, "ç")
    // 4. Nasals & suffixes (use $ end-of-string, NEVER \b!)
    .replace(/ng/g, "ŋ")
    .replace(/nk/g, "ŋk")
    .replace(/ieren$/g, "ˈiːʁən")
    .replace(/iert$/g, "ˈiːɐt")
    .replace(/tion$/g, "tsiˈoːn")
    .replace(/tät$/g, "tˈɛːt")
    .replace(/ung$/g, "ʊŋ")
    .replace(/lich$/g, "lɪç")
    .replace(/ig$/g, "ɪç")
    .replace(/er$/g, "ɐ")
    .replace(/en$/g, "ən")
    .replace(/el$/g, "əl")
    .replace(/em$/g, "əm")
    .replace(/es$/g, "əs")
    .replace(/e$/g, "ə")
    // 5. Umlauts & consonant mappings
    .replace(/ä/g, "ɛ")
    .replace(/ö/g, "ø")
    .replace(/ü/g, "y")
    .replace(/ß/g, "s")
    .replace(/x/g, "ks")
    .replace(/z/g, "ts")
    .replace(/c(?=[eiɛø])/g, "ts")
    .replace(/c/g, "k")
    .replace(/v/g, "f")
    .replace(/w/g, "v")
    .replace(/𝒱/g, "v")
    // 6. Prevocalic single 's' -> voiced 'z' (sagen, lesen, reisen, kostenloses)
    .replace(/^s(?=[aeiouɛøyɔɪʊa])/, "z")
    .replace(/([aeiouɛøyɔɪʊː])s([aeiouɛøyəɐ])/g, "$1z$2")
    // 7. Lax vowels before double consonants & simplify geminates (schnell -> ʃnɛl, komplett -> kɔmplɛt)
    .replace(/i([bcdfgklmnprst])\1/g, "ɪ$1")
    .replace(/e([bcdfgklmnprst])\1/g, "ɛ$1")
    .replace(/o([bcdfgklmnprst])\1/g, "ɔ$1")
    .replace(/u([bcdfgklmnprst])\1/g, "ʊ$1")
    .replace(/ø([bcdfgklmnprst])\1/g, "œ$1")
    .replace(/([bcdfgklmnprst])\1/g, "$1")
    // 8. Lax vowels before 2+ consonant clusters (Welt -> vɛlt, Kind -> kɪnt, direkt -> diʁɛkt)
    .replace(/i(?=[bcdfgklmnprstʃçxŋ]{2})/g, "ɪ")
    .replace(/e(?=[bcdfgklmnprstʃçxŋ]{2})/g, "ɛ")
    .replace(/o(?=[bcdfgklmnprstʃçxŋ]{2})/g, "ɔ")
    .replace(/u(?=[bcdfgklmnprstʃçxŋ]{2})/g, "ʊ")
    .replace(/ø(?=[bcdfgklmnprstʃçxŋ]{2})/g, "œ")
    // 9. Vocalize coda 'r' after long vowels (e.g., mehr -> meːɐ, Uhr -> uːɐ), keep onset 'r' as uvular ʁ
    .replace(/([aeiouɛøy]ː)r(?=$|[bcdfgklmnpstʃçx])/g, "$1ɐ")
    .replace(/r/g, "ʁ")
    // 10. CRITICAL: Convert ASCII 'g' to IPA 'ɡ' (U+0261) — Kokoro drops ASCII 'g'!
    .replace(/g/g, "ɡ")
    // 11. True end-of-word Auslautverhärtung (final devoicing using $, NEVER \b!)
    .replace(/b$/g, "p")
    .replace(/d$/g, "t")
    .replace(/ɡ$/g, "k");

  // Place primary stress on the first vowel of the root stem (skipping unstressed prefix)
  if (s && !s.includes("ˈ")) {
    s = s.replace(/([aeiouɛøyœɔɪʊ])/, "ˈ$1");
  }
  const combined = prefixIpa + s;
  // Filter strictly to valid Kokoro-82M tokens
  return combined.replace(/[^a-zɑɐɒæβɔɕçɖðʤəɚɛɜɟɡɥɨɪʝɯɰŋɳɲɴøɸθœɹɾɻʁɽʂʃʈʧʊʋʌɣɤχʎʒʔˈˌː]/g, "");
}

/**
 * Indonesian & Malay (id-ID / ms-MY) word-to-IPA G2P engine.
 * Models c -> ʧ, j -> ʤ, sy -> ʃ, ny -> ɲ, ng -> ŋ, kh -> x, and penultimate syllable stress.
 */
function phonemizeIndonesianWord(rawWord) {
  const w = rawWord.toLowerCase().trim();
  if (!w) return "";
  if (w === "puretts") return "pjˈuɾ tˈiː tˈiː ˈɛs";
  if (w === "dan") return "dˈan";
  if (w === "yang") return "jˈaŋ";

  let s = w
    .replace(/sy/g, "ʃ")
    .replace(/ny/g, "ɲ")
    .replace(/ngg/g, "ŋɡ")
    .replace(/ng/g, "ŋ")
    .replace(/nk/g, "ŋk")
    .replace(/kh/g, "x")
    .replace(/dj/g, "ʤ")
    .replace(/tj/g, "ʧ")
    .replace(/c/g, "ʧ")
    .replace(/j/g, "ʤ")
    .replace(/y/g, "j")
    .replace(/r/g, "ɾ")
    .replace(/g/g, "ɡ")
    .replace(/k\b/g, "ʔ");

  // Place stress on penultimate vowel (or first vowel if monosyllabic)
  const vowels = [...s.matchAll(/[aeiouə]/g)];
  if (vowels.length >= 2) {
    const targetIdx = vowels[vowels.length - 2].index;
    s = s.slice(0, targetIdx) + "ˈ" + s.slice(targetIdx);
  } else if (vowels.length === 1) {
    const targetIdx = vowels[0].index;
    s = s.slice(0, targetIdx) + "ˈ" + s.slice(targetIdx);
  }
  return s;
}

/**
 * Turkish (tr-TR) word-to-IPA G2P engine.
 * Models ç -> ʧ, ş -> ʃ, c -> ʤ, ğ -> ː (soft g vowel lengthening), ı -> ɯ, ö -> ø, ü -> y, y -> j.
 */
function phonemizeTurkishWord(rawWord) {
  const w = rawWord.replace(/['’]/g, "").toLocaleLowerCase("tr-TR").trim();
  if (!w) return "";
  if (w === "puretts" || w.startsWith("puretts")) return "pjˈuɾ tˈeː tˈeː ˈes" + (w.length > 7 ? w.slice(7) : "");

  let s = w
    .replace(/([aıoueiöü])ğ([aıoueiöü])/g, "$1ː$2")
    .replace(/([aıoueiöü])ğ/g, "$1ː")
    .replace(/ğ/g, "ː")
    .replace(/ç/g, "ʧ")
    .replace(/ş/g, "ʃ")
    .replace(/c/g, "ʤ")
    .replace(/j/g, "ʒ")
    .replace(/ı/g, "ɯ")
    .replace(/ö/g, "ø")
    .replace(/ü/g, "y")
    .replace(/y/g, "j")
    .replace(/r/g, "ɾ")
    .replace(/g/g, "ɡ");

  // Turkish default stress is oxytone (final syllable)
  const vowels = [...s.matchAll(/[aɯoueiøy]/g)];
  if (vowels.length > 0) {
    const targetIdx = vowels[vowels.length - 1].index;
    s = s.slice(0, targetIdx) + "ˈ" + s.slice(targetIdx);
  }
  return s;
}

/**
 * Urdu (ur-PK — Perso-Arabic script & Roman Urdu) word-to-IPA G2P engine.
 * Converts Urdu Nastaliq characters into IPA with uvular/velar fricatives (/x, ɣ, q, z, f/)
 * and shares the Roman Urdu / Hindustani lexicon with Hindi.
 */
const UR_CHAR_MAP = {
  "آ": "ˈaː", "ا": "aː", "ب": "b", "پ": "p", "ت": "t", "ٹ": "ʈ", "ث": "s",
  "ج": "ʤ", "چ": "ʧ", "ح": "ɦ", "خ": "x", "د": "d", "ڈ": "ɖ", "ذ": "z",
  "ر": "ɾ", "ڑ": "ɽ", "ز": "z", "ژ": "ʒ", "س": "s", "ش": "ʃ", "ص": "s",
  "ض": "z", "ط": "t", "ظ": "z", "ع": "ə", "غ": "ɣ", "ف": "f", "ق": "k",
  "ک": "k", "ك": "k", "گ": "ɡ", "ل": "l", "م": "m", "ن": "n", "ں": "\u0303",
  "و": "oː", "ہ": "ɦ", "ھ": "ʰ", "ء": "", "ی": "iː", "ے": "eː", "ئ": "j", "ؤ": "oː",
  "َ": "ə", "ِ": "ɪ", "ُ": "ʊ", "ّ": "", "ْ": ""
};

const UR_LEXICON = {
  "السلام": "əssəlˈaːm", "علیکم": "əlˈɛːkʊm", "خوش": "xˈʊʃ", "آمدید": "aːmdˈiːd",
  "اردو": "ˈʊɾduː", "پاکستان": "pˈaːkɪstaːn", "آپ": "ˈaːp", "کا": "kˈaː", "کی": "kˈiː",
  "کے": "kˈeː", "ہے": "ɦˈɛː", "ہیں": "ɦˈɛ̃ː", "اور": "ˈɔːɾ", "میں": "mˈẽː", "یہ": "jˈeː",
  "ایک": "ˈeːk", "مکمل": "mʊkˈəmməl", "مفت": "mˈʊft", "شکریہ": "ʃʊkɾˈɪjaː",
  "assalam": "əssəlˈaːm", "alaikum": "əlˈɛːkʊm", "shukriya": "ʃʊkɾˈɪjaː", "pakistan": "pˈaːkɪstaːn",
  "urdu": "ˈʊɾduː"
};

function phonemizeUrduWord(rawWord) {
  const w = rawWord.trim();
  if (!w) return "";
  const lower = w.toLowerCase();
  if (UR_LEXICON[w]) return UR_LEXICON[w];
  if (UR_LEXICON[lower]) return UR_LEXICON[lower];
  if (HI_LEXICON[lower]) return HI_LEXICON[lower];

  // Roman Urdu / English inside Urdu voice delegates to our Indian/Hindustani accent transducer
  if (/^[a-z0-9'-]+$/i.test(lower)) {
    return phonemizeHindiWord(lower);
  }

  // Perso-Arabic Urdu script parser
  const chars = Array.from(w);
  let ipa = "";
  for (let i = 0; i < chars.length; i++) {
    const c = chars[i];
    const next = i + 1 < chars.length ? chars[i + 1] : "";
    const mapped = UR_CHAR_MAP[c];
    if (mapped !== undefined) {
      ipa += mapped;
      // Insert short schwa between consecutive consonants unless followed by long vowel/do-chashmi-he
      const isCons = /^[bptʈsʤʧɦxdɖzɾɽʒɣfklɡmn]$/.test(mapped);
      const nextMapped = UR_CHAR_MAP[next] || "";
      const nextIsCons = /^[bptʈsʤʧɦxdɖzɾɽʒɣfklɡmn]$/.test(nextMapped);
      if (isCons && nextIsCons && i < chars.length - 1) {
        ipa += "ə";
      }
    }
  }
  if (ipa && !ipa.includes("ˈ")) {
    ipa = ipa.replace(/([aɪiʊueɛoɔə])/, "ˈ$1");
  }
  return ipa;
}

/**
 * Modern Standard Arabic (ar-SA) G2P engine for Kokoro-82M (114-token IPA vocabulary).
 * Features:
 *  - Definite article (الـ) + proclitics (والـ، فالـ، بالـ، كالـ، للـ) with full Sun Letter assimilation (الشمسية)
 *  - Context-aware glide vs. long-vowel disambiguation for و (w / aw / uː) and ي (j / aj / iː)
 *  - 12 MSA morphological pattern vocalizers (musta-, ista-, muta-, mafʕuːl, tafʕiːl, mafʕal, ʔifʕaːl, ʔafʕaːl, faʕiːl, faːʕil, faʕaːl, faʕl)
 *  - Full Tashkeel diacritic support (َ ِ ُ ْ ّ ً ٍ ٌ) + emphatic vowel backing (a -> ɑ near ص ض ط ظ ق)
 *  - Uses native Kokoro IPA tokens: q, x, ʁ, r, ʔ, θ, ð, ʃ, ʤ, ɑ, ɪ, ʊ, ː, ˈ
 */
const AR_SUN_LETTERS = new Set(["ت", "ث", "د", "ذ", "ر", "ز", "س", "ش", "ص", "ض", "ط", "ظ", "ل", "ن"]);
const AR_EMPHATIC_LETTERS = new Set(["ص", "ض", "ط", "ظ", "ق"]);
const AR_DIACRITICS_RE = /[\u064B-\u065F\u0670]/g;
const AR_IS_DIACRITIC = (c) => Boolean(c) && /[\u064B-\u065F\u0670]/.test(c);

const AR_CONS_IPA = {
  "ب": "b", "ت": "t", "ث": "θ", "ج": "ʤ", "ح": "h", "خ": "x",
  "د": "d", "ذ": "ð", "ر": "r", "ز": "z", "س": "s", "ش": "ʃ",
  "ص": "s", "ض": "d", "ط": "t", "ظ": "ð", "ع": "ʔ", "غ": "ʁ",
  "ف": "f", "ق": "q", "ك": "k", "ل": "l", "م": "m", "ن": "n",
  "ه": "h", "ء": "ʔ", "أ": "ʔ", "إ": "ʔ", "ؤ": "ʔ", "ئ": "ʔ",
  "و": "w", "ي": "j"
};

const AR_LEXICON = {
  // Core function words, pronouns, prepositions, particles
  "في": "fiː", "من": "mɪn", "إلى": "ʔɪlaː", "الى": "ʔɪlaː", "على": "ʔalaː", "عن": "ʔan",
  "مع": "maʔa", "هذا": "haːðaː", "هذه": "haːðɪhi", "ذلك": "ðaːlɪka", "تلك": "tɪlka",
  "هؤلاء": "haːʔʊlaːʔ", "الذي": "allaðiː", "التي": "allatiː", "الذين": "allaðiːna",
  "هو": "hʊwa", "هي": "hɪja", "هم": "hʊm", "نحن": "nahnʊ", "أنت": "ʔanta", "انا": "ʔanaː", "أنا": "ʔanaː",
  "كان": "kaːna", "كانت": "kaːnat", "يكون": "jakuːn", "تكون": "takuːn", "ليس": "lajsa", "ليست": "lajsat",
  "كل": "kʊll", "بعض": "baʔd", "غير": "ʁajr", "بين": "bajna", "تحت": "tahta", "تحته": "tahtah", "تحتها": "tahtahaː",
  "فوق": "fawqa", "حول": "hawla", "قبل": "qɑbla", "بعد": "baʔda", "منذ": "mʊnðu", "حتى": "hattaː",
  "ثم": "θʊmma", "أو": "ʔaw", "او": "ʔaw", "أم": "ʔam", "لكن": "laːkɪn", "لأن": "lɪʔanna", "أن": "ʔan", "إن": "ʔɪnna",
  "إذا": "ʔɪðaː", "اذا": "ʔɪðaː", "عندما": "ʔɪndamaː", "عند": "ʔɪnda", "كيف": "kajfa", "لماذا": "lɪmaːðaː",
  "متى": "mataː", "أين": "ʔajna", "ماذا": "maːðaː", "ما": "maː", "لا": "laː", "لم": "lam", "لن": "lan",
  "قد": "qɑd", "سوف": "sawfa", "هنا": "hʊnaː", "هناك": "hʊnaːk", "الآن": "alʔaːn", "الان": "alʔaːn",
  "فيه": "fiːh", "فيها": "fiːhaː", "منه": "mɪnhʊ", "منها": "mɪnhaː", "به": "bɪhi", "بها": "bɪhaː", "له": "lahʊ", "لها": "lahaː",
  "بكم": "bɪkʊm", "بك": "bɪka", "لك": "laka", "لكم": "lakʊm", "معك": "maʔaka", "عليكم": "ʔalajkʊm",
  // Greetings & PureTTS / studio terms
  "مرحبا": "marhaban", "أهلا": "ʔahlan", "اهلا": "ʔahlan", "وسهلا": "wasahlan", "شكرا": "ʃʊkran",
  "السلام": "assalaːm", "السلامة": "assalaːma", "استوديو": "ʔʊstuːdjoː", "تحويل": "tahwiːl",
  "النص": "annɑss", "كلام": "kalaːm", "مجاني": "maʤʤaːniː", "بالكامل": "bɪlkaːmɪl",
  "يعمل": "jaʔmal", "مباشرة": "mʊbaːʃaratan", "داخل": "daːxɪl", "المتصفح": "almʊtasɑffɪh",
  "الخاص": "alxɑːss", "بخصوصية": "bɪxʊsʊːsɪjja", "تامة": "taːmma", "صوت": "sɑwt", "أصوات": "ʔaswɑːt",
  // High-frequency everyday, educational, & technical MSA words
  "شيء": "ʃajʔ", "أشياء": "ʔaʃjaːʔ", "يوم": "jawm", "اليوم": "aljawm", "غد": "ʁad", "الغد": "alʁad", "أمس": "ʔams",
  "وقت": "waqt", "سنة": "sana", "عالم": "ʔaːlam", "إنسان": "ʔɪnsaːn", "شخص": "ʃaxs", "حياة": "hajaːh", "الحياة": "alhajaːh",
  "ماء": "maːʔ", "مياه": "mɪjaːh", "المياه": "almɪjaːh", "هواء": "hawaːʔ", "هوائي": "hawaːʔiː",
  "طعام": "tɑʔaːm", "الطعام": "attɑʔaːm", "طاقة": "tɑːqɑ", "نوم": "nawm", "النوم": "annawm",
  "عيش": "ʔajʃ", "معيشة": "maʔiːʃa", "المعيشة": "almaʔiːʃa", "بناء": "bɪnaːʔ", "تبني": "tabniː", "يبني": "jabniː",
  "منزل": "manzɪl", "بيت": "bajt", "ملجأ": "malʤaʔ", "ملاجئ": "malaːʤɪʔ", "الملاجئ": "almalaːʤɪʔ",
  "نووي": "nawawiː", "عادي": "ʔaːdiː", "فراغ": "farɑːʁ", "موجود": "mawʤuːd",
  "تصور": "tasɑwwʊr", "تعليم": "taʔliːm", "تعليمي": "taʔliːmiː", "مخطط": "mʊxɑttɑt", "تخطيط": "tɑxtiːt",
  "قطع": "qɑtʔ", "مقطع": "maqtɑʔ", "مقطعي": "maqtɑʔiː", "حجم": "haʤm", "مستقبل": "mʊstaqbal", "مستقبلي": "mʊstaqbaliː",
  "يبدأ": "jabdaʔ", "تبدأ": "tabdaʔ", "حفر": "hafr", "أساس": "ʔasaːs", "اساس": "ʔasaːs",
  "مسلح": "mʊsallah", "مسلحة": "mʊsallaha", "مفاهيم": "mafaːhiːm", "مفاهيمي": "mafaːhiːmiː", "مفهوم": "mafhuːm",
  "متحكم": "mʊtahakkam", "إزالة": "ʔɪzaːla", "تربة": "tʊrba", "التربة": "attʊrba",
  "جدار": "ʤɪdaːr", "جدران": "ʤʊdraːn", "خرسانة": "xarasɑːna", "خرسانية": "xarasɑːnɪjja",
  "متطبقة": "mʊtatɑbbɪqɑ", "مدخل": "madxal", "ثقيل": "θaqiːl", "باب": "baːb", "أبواب": "ʔabwaːb",
  "محكم": "mʊhkam", "محكمة": "mʊhkama", "تشكل": "tʊʃakkɪl", "غلاف": "ʁɪlaːf", "واقي": "wɑːqiː", "واقية": "wɑːqɪja",
  "بنية": "bɪnja", "لوح": "lawh", "سقف": "saqf", "دعم": "daʔm", "مفلتر": "mʊfaltar", "مستقل": "mʊstaqɪll", "مستقلة": "mʊstaqɪlla",
  "إضاءة": "ʔɪdɑːʔa", "أضواء": "ʔadwɑːʔ", "الأضواء": "alʔadwɑːʔ", "مساحة": "mɪsaːha", "ترشيح": "tarʃiːh", "تهوية": "tahwɪja",
  "تخزين": "taxziːn", "طوارئ": "tɑwaːrɪʔ", "منطقة": "mɪntɑqɑ", "مناطق": "manaːtɪq",
  "مشتعل": "mʊʃtaʔɪl", "مشتعلة": "mʊʃtaʔɪla", "جاهز": "ʤaːhɪz", "ناحية": "naːhɪja", "قفل": "qʊfl",
  "استعد": "ʔɪstaʔɪdd", "احم": "ʔɪhmɪ", "ذكي": "ðakiː", "الذكي": "aððakiː",
  "حقيقي": "haqiːqiː", "حقيقية": "haqiːqɪjja", "تتطلب": "tatatɑllab", "يتطلب": "jatatɑllab",
  "مهندس": "mʊhandɪs", "مهندسين": "mʊhandɪsiːn", "مهندسون": "mʊhandɪsuːn",
  "إنشائي": "ʔɪnʃaːʔiː", "إنشائيين": "ʔɪnʃaːʔɪjjiːn", "مرخص": "mʊrɑxxɑs", "مرخصين": "mʊrɑxxɑsiːn",
  "متخصص": "mʊtaxɑssɪs", "متخصصين": "mʊtaxɑssɪsiːn", "حماية": "hɪmaːja", "إشعاع": "ʔɪʃʔaːʔ", "الإشعاع": "alʔɪʃʔaːʔ",
  "ترخيص": "tarxiːs", "تراخيص": "taraːxiːs", "تصميم": "tɑsmiːm", "احترافي": "ʔɪhtɪraːfiː",
  "جديد": "ʤadiːd", "قديم": "qadiːm", "كبير": "kabiːr", "صغير": "sɑʁiːr", "سريع": "sariːʔ",
  "كثير": "kaθiːr", "قليل": "qaliːl", "جيد": "ʤajjɪd", "ممتاز": "mʊmtaːz", "مهم": "mʊhɪmm", "ضروري": "dɑruːriː",
  "معلومات": "maʔluːmaːt", "تكنولوجيا": "tɪknuːluːʤjaː", "ذكاء": "ðakaːʔ", "اصطناعي": "ʔɪstɪnaːʔiː",
  "نسبة": "nɪsba", "بالمئة": "bɪlmɪʔa", "مئة": "mɪʔa", "أوسط": "ʔawsɑt", "شرق": "ʃarq", "غرب": "ʁarb"
};

function numberToArabicIPA(n) {
  if (!Number.isFinite(n) || n < 0) return "";
  const units = ["sɪfr", "waːhɪd", "ʔɪθnaːn", "θalaːθa", "ʔarbaʔa", "xamsa", "sɪtta", "sabʔa", "θamaːnɪja", "tɪsʔa"];
  const teens = ["ʔaʃara", "ʔahada ʔaʃar", "ʔɪθnaː ʔaʃar", "θalaːθata ʔaʃar", "ʔarbaʔata ʔaʃar", "xamsata ʔaʃar", "sɪttata ʔaʃar", "sabʔata ʔaʃar", "θamaːnɪjata ʔaʃar", "tɪsʔata ʔaʃar"];
  const tens = ["", "", "ʔɪʃruːn", "θalaːθuːn", "ʔarbaʔuːn", "xamsuːn", "sɪttuːn", "sabʔuːn", "θamaːnuːn", "tɪsʔuːn"];
  if (n < 10) return units[n];
  if (n < 20) return teens[n - 10];
  if (n < 100) {
    const t = Math.floor(n / 10);
    const u = n % 10;
    return u === 0 ? tens[t] : `${units[u]} wa ${tens[t]}`;
  }
  if (n === 100) return "mɪʔa";
  if (n === 200) return "mɪʔataːn";
  if (n < 1000) {
    const h = Math.floor(n / 100);
    const rem = n % 100;
    const hStr = h === 1 ? "mɪʔa" : (h === 2 ? "mɪʔataːn" : `${units[h]} mɪʔa`);
    return rem === 0 ? hStr : `${hStr} wa ${numberToArabicIPA(rem)}`;
  }
  if (n === 1000) return "ʔalf";
  if (n < 10000) {
    const th = Math.floor(n / 1000);
    const rem = n % 1000;
    const thStr = th === 1 ? "ʔalf" : (th === 2 ? "ʔalfaːn" : `${units[th]} ʔaːlaːf`);
    return rem === 0 ? thStr : `${thStr} wa ${numberToArabicIPA(rem)}`;
  }
  return String(n);
}

/**
 * Places a single primary Arabic stress marker (ˈ) following MSA syllable weight rules:
 *  - Heavy final syllable (VːC or VCC) takes stress
 *  - Otherwise penultimate vowel takes stress (or first vowel for 1–2 syllable words)
 */
function applyArabicStress(ipa, minStressIndex = 0) {
  if (!ipa) return "";
  const clean = ipa.replace(/ˈ/g, "");
  // Find all vowel nucleus positions (aː, ɑː, iː, uː, a, ɑ, ɪ, ʊ, i, u)
  const nuclei = [];
  const vRe = /(?:[aɑiu]ː|[aɑɪʊiu])/g;
  let m;
  while ((m = vRe.exec(clean)) !== null) {
    nuclei.push({ index: m.index, len: m[0].length, isLong: m[0].includes("ː") });
  }
  if (nuclei.length === 0) return clean;
  const stemNuclei = nuclei.filter(n => n.index >= minStressIndex);
  const pool = stemNuclei.length > 0 ? stemNuclei : nuclei;
  let targetIdx = 0;
  if (pool.length === 1) {
    targetIdx = 0;
  } else {
    const last = pool[pool.length - 1];
    const afterLast = clean.slice(last.index + last.len);
    // Heavy final (long vowel + consonant, or short vowel + 2 consonants)
    if ((last.isLong && afterLast.length >= 1) || afterLast.length >= 2) {
      targetIdx = pool.length - 1;
    } else {
      targetIdx = pool.length - 2;
    }
  }
  const pos = pool[targetIdx].index;
  return clean.slice(0, pos) + "ˈ" + clean.slice(pos);
}

/**
 * Phonemizes an Arabic stem (already stripped of proclitics/الـ) with Tashkeel awareness,
 * morphological pattern matching, و/ي disambiguation, and emphatic vowel backing.
 */
function phonemizeArabicStem(stemWithDiacritics) {
  const bare = stemWithDiacritics.replace(AR_DIACRITICS_RE, "");
  if (!bare) return "";

  const hasExplicitVowels = /[ًٌٍَُِْ]/.test(stemWithDiacritics);
  if (!hasExplicitVowels && AR_LEXICON[bare]) {
    return AR_LEXICON[bare];
  }

  // Helper: map single Arabic consonant letter to Kokoro IPA
  const mapC = (ch) => AR_CONS_IPA[ch] || "";
  const shortA = (c1, c2) => (AR_EMPHATIC_LETTERS.has(c1) || AR_EMPHATIC_LETTERS.has(c2)) ? "ɑ" : "a";

  // Morphological pattern matcher for unvocalized MSA words
  if (!hasExplicitVowels) {
    // 1. Suffix handling for regular feminine -ية (-ɪjja / -ɪja) and sound plurals (-يـن, -ون, -ات)
    if (bare.length >= 5 && bare.endsWith("ية")) {
      const rootPart = bare.slice(0, -2);
      if (AR_LEXICON[rootPart]) {
        return AR_LEXICON[rootPart].replace(/[aɑɪʊi]$/, "") + "ɪjja";
      }
    }
    if (bare.length >= 5 && bare.endsWith("ين")) {
      const rootPart = bare.slice(0, -2);
      if (AR_LEXICON[rootPart]) return AR_LEXICON[rootPart] + "iːn";
    }
    if (bare.length >= 5 && bare.endsWith("ون")) {
      const rootPart = bare.slice(0, -2);
      if (AR_LEXICON[rootPart]) return AR_LEXICON[rootPart] + "uːn";
    }
    if (bare.length >= 5 && bare.endsWith("ات")) {
      const rootPart = bare.slice(0, -2);
      if (AR_LEXICON[rootPart]) return AR_LEXICON[rootPart].replace(/[aɑ]$/, "") + "aːt";
    }

    // 2. Form X participle: مستـ (musta- + rest)
    if (bare.length >= 5 && bare.startsWith("مست")) {
      return "mʊsta" + phonemizeArabicStem(bare.slice(3));
    }
    // 3. Form X verb/noun: استـ (ʔɪsta- + rest)
    if (bare.length >= 5 && bare.startsWith("است")) {
      return "ʔɪsta" + phonemizeArabicStem(bare.slice(3));
    }
    // 4. Form V/VI participle: متـ (muta- + rest)
    if (bare.length >= 5 && bare.startsWith("مت")) {
      return "mʊta" + phonemizeArabicStem(bare.slice(2));
    }
    // 5. Passive participle mafʕuːl: م + C1 + C2 + و + C3 (+ optional ة/ي)
    if (bare.length === 5 && bare[0] === "م" && bare[3] === "و" && bare[1] !== "ا" && bare[2] !== "ا") {
      return `m${shortA("م", bare[1])}${mapC(bare[1])}${mapC(bare[2])}uː${mapC(bare[4])}`;
    }
    // 6. Form II verbal noun tafʕiːl: ت + C1 + C2 + ي + C3 (+ optional ة/ي)
    if (bare.length === 5 && bare[0] === "ت" && bare[3] === "ي" && bare[1] !== "ا" && bare[2] !== "ا") {
      return `t${shortA("ت", bare[1])}${mapC(bare[1])}${mapC(bare[2])}iː${mapC(bare[4])}`;
    }
    // 7. Form IV verbal noun ʔifʕaːl: إ + C1 + C2 + ا + C3
    if (bare.length === 5 && bare[0] === "إ" && bare[3] === "ا") {
      return `ʔɪ${mapC(bare[1])}${mapC(bare[2])}${shortA(bare[2], bare[4])}ː${mapC(bare[4])}`;
    }
    // 8. Broken plural ʔafʕaːl: أ + C1 + C2 + ا + C3
    if (bare.length === 5 && bare[0] === "أ" && bare[3] === "ا") {
      return `ʔ${shortA("أ", bare[1])}${mapC(bare[1])}${mapC(bare[2])}${shortA(bare[2], bare[4])}ː${mapC(bare[4])}`;
    }
    // 9. 4-letter mafʕal / mufʕal noun: م + C1 + C2 + C3 (no long vowels)
    if (bare.length === 4 && bare[0] === "م" && !/[اويىة]/.test(bare.slice(1))) {
      return `m${shortA("م", bare[1])}${mapC(bare[1])}${mapC(bare[2])}${shortA(bare[2], bare[3])}${mapC(bare[3])}`;
    }
    // 10. 4-letter faʕiːl adjective: C1 + C2 + ي + C3
    if (bare.length === 4 && bare[2] === "ي" && !/[اويى]/.test(bare[0] + bare[1])) {
      return `${mapC(bare[0])}${shortA(bare[0], bare[1])}${mapC(bare[1])}iː${mapC(bare[3])}`;
    }
    // 11. 4-letter faːʕil participle: C1 + ا + C2 + C3
    if (bare.length === 4 && bare[1] === "ا" && !/[اويىة]/.test(bare[2] + bare[3])) {
      return `${mapC(bare[0])}${shortA(bare[0], bare[2])}ː${mapC(bare[2])}ɪ${mapC(bare[3])}`;
    }
    // 12. 4-letter faʕaːl noun: C1 + C2 + ا + C3
    if (bare.length === 4 && bare[2] === "ا" && !/[اويى]/.test(bare[0] + bare[1])) {
      return `${mapC(bare[0])}${shortA(bare[0], bare[1])}${mapC(bare[1])}${shortA(bare[1], bare[3])}ː${mapC(bare[3])}`;
    }
    // 13. 3-letter root faʕl / fawʕ / fajʕ (e.g. حفر، حجم، سقف، دعم، لوح، نوم، يوم، بيت)
    if (bare.length === 3 && !/[اأإآىة]/.test(bare)) {
      const c0 = bare[0], c1 = bare[1], c2 = bare[2];
      return `${mapC(c0)}${shortA(c0, c1)}${mapC(c1)}${mapC(c2)}`;
    }
  }

  // Context-aware letter-by-letter G2P engine (handles both vocalized & unvocalized stems)
  // First group each base letter with its attached diacritics
  const units = [];
  for (const ch of Array.from(stemWithDiacritics)) {
    if (AR_IS_DIACRITIC(ch)) {
      if (units.length > 0) units[units.length - 1].diac += ch;
    } else {
      units.push({ ch, diac: "" });
    }
  }

  let ipa = "";
  let consSinceVowel = 0;

  for (let i = 0; i < units.length; i++) {
    const { ch, diac } = units[i];
    const prevCh = i > 0 ? units[i - 1].ch : "";
    const prevDiac = i > 0 ? units[i - 1].diac : "";
    const nextCh = i + 1 < units.length ? units[i + 1].ch : "";
    const nextDiac = i + 1 < units.length ? units[i + 1].diac : "";
    const hasShadda = diac.includes("ّ");
    const hasSukun = diac.includes("ْ");
    const isEmph = AR_EMPHATIC_LETTERS.has(ch) || AR_EMPHATIC_LETTERS.has(prevCh);
    const aVow = isEmph ? "ɑ" : "a";

    // Explicit short vowel from Tashkeel diacritics
    let explicitVow = "";
    if (diac.includes("َ")) explicitVow = aVow;
    else if (diac.includes("ِ")) explicitVow = "ɪ";
    else if (diac.includes("ُ")) explicitVow = "ʊ";
    else if (diac.includes("ً")) explicitVow = "an";
    else if (diac.includes("ٍ")) explicitVow = "ɪn";
    else if (diac.includes("ٌ")) explicitVow = "ʊn";

    // Alif forms
    if (ch === "ا" || ch === "ى") {
      if (i === 0) {
        ipa += explicitVow ? `ʔ${explicitVow}` : "ʔɪ";
      } else {
        ipa += `${aVow}ː`;
      }
      consSinceVowel = 0;
      continue;
    }
    if (ch === "آ") {
      ipa += "ʔaː";
      consSinceVowel = 0;
      continue;
    }
    if (ch === "أ") {
      if (i === 0) {
        ipa += explicitVow ? `ʔ${explicitVow}` : "ʔa";
        consSinceVowel = 0;
      } else {
        ipa += "ʔ" + explicitVow;
        consSinceVowel = explicitVow ? 0 : consSinceVowel + 1;
      }
      continue;
    }
    if (ch === "إ") {
      ipa += explicitVow ? `ʔ${explicitVow}` : "ʔɪ";
      consSinceVowel = 0;
      continue;
    }
    if (ch === "ة") {
      // Taa Marbuta: silent/a at pause (or "h" after long alif as in حياة -> hajaːh)
      if (prevCh === "ا") {
        ipa += "h";
      } else if (i === units.length - 1) {
        ipa += isEmph ? "ɑ" : "a";
      } else {
        ipa += "t" + (explicitVow || "");
      }
      consSinceVowel = 0;
      continue;
    }
    if (ch === "ئ" || ch === "ؤ" || ch === "ء") {
      ipa += "ʔ";
      if (explicitVow) {
        ipa += explicitVow;
        consSinceVowel = 0;
      } else if (ch === "ئ" && i < units.length - 1 && nextCh !== "ي" && nextCh !== "ا") {
        ipa += "ɪ";
        consSinceVowel = 0;
      } else {
        consSinceVowel++;
      }
      continue;
    }

    // Context-sensitive و (consonant w vs. long vowel uː)
    if (ch === "و") {
      const nextIsLongVowel = nextCh === "ا" || nextCh === "ي" || nextCh === "و" || nextCh === "ى" || nextCh === "ة";
      const prevWasLongOrInit = i === 0 || prevCh === "ا" || prevCh === "أ" || prevCh === "إ" || prevDiac.includes("َ");
      const actAsConsonant = hasShadda || Boolean(explicitVow) || prevWasLongOrInit || nextIsLongVowel || hasSukun;
      if (actAsConsonant) {
        ipa += hasShadda ? "ww" : "w";
        if (explicitVow) {
          ipa += explicitVow;
          consSinceVowel = 0;
        } else if (!hasSukun && i < units.length - 1 && !nextIsLongVowel && nextCh !== "ء") {
          ipa += aVow;
          consSinceVowel = 0;
        } else {
          consSinceVowel++;
        }
      } else {
        // Long vowel uː
        if (ipa.endsWith("ʊ")) ipa = ipa.slice(0, -1);
        ipa += "uː";
        consSinceVowel = 0;
      }
      continue;
    }

    // Context-sensitive ي (consonant j vs. long vowel iː)
    if (ch === "ي") {
      const nextIsVowelLike = nextCh === "ا" || nextCh === "و" || nextCh === "ة" || nextCh === "ى";
      const prevWasLongOrInit = i === 0 || prevCh === "ا" || prevCh === "أ" || prevCh === "إ" || prevDiac.includes("َ");
      const actAsConsonant = hasShadda || Boolean(explicitVow) || prevWasLongOrInit || nextIsVowelLike || hasSukun;
      if (actAsConsonant) {
        if (nextCh === "ة" && i > 0 && !prevWasLongOrInit && !hasShadda) {
          // -ية feminine ending -> -ɪja
          ipa += "ɪj";
          consSinceVowel = 1;
        } else {
          ipa += hasShadda ? "jj" : "j";
          if (explicitVow) {
            ipa += explicitVow;
            consSinceVowel = 0;
          } else if (!hasSukun && i === 0 && !nextIsVowelLike) {
            ipa += aVow;
            consSinceVowel = 0;
          } else if (!hasSukun && i < units.length - 1 && !nextIsVowelLike && nextCh !== "ء" && consSinceVowel >= 1) {
            ipa += aVow;
            consSinceVowel = 0;
          } else {
            consSinceVowel++;
          }
        }
      } else {
        // Long vowel iː
        if (ipa.endsWith("ɪ")) ipa = ipa.slice(0, -1);
        ipa += "iː";
        consSinceVowel = 0;
      }
      continue;
    }

    // Regular Arabic consonants
    const cIpa = AR_CONS_IPA[ch];
    if (!cIpa) continue;
    ipa += hasShadda ? (cIpa + cIpa) : cIpa;
    consSinceVowel++;

    if (explicitVow) {
      ipa += explicitVow;
      consSinceVowel = 0;
    } else if (!hasSukun && i < units.length - 1) {
      // Determine if next unit is already a vowel carrier (ا, ى, ة, or vowel و/ي)
      const nextIsAlifOrTa = nextCh === "ا" || nextCh === "ى" || nextCh === "ة";
      const nextIsLongWY = (nextCh === "و" || nextCh === "ي") && !nextDiac && (i + 2 >= units.length || !/[اوىةي]/.test(units[i + 2].ch));
      if (!nextIsAlifOrTa && !nextIsLongWY) {
        // Arabic syllable structure: always insert a vowel after word-initial C (CV...)
        // or to break a 2-consonant cluster before another consonant (never Ca-Ca-Ca-Ca!)
        const isLastBeforeFinal = i === units.length - 2;
        if (i === 0) {
          ipa += aVow;
          consSinceVowel = 0;
        } else if (consSinceVowel >= 2 && !isLastBeforeFinal) {
          ipa += aVow;
          consSinceVowel = 0;
        } else if (consSinceVowel >= 2 && isLastBeforeFinal && units.length >= 4) {
          ipa += aVow;
          consSinceVowel = 0;
        }
      }
    }
  }

  return ipa;
}

function phonemizeArabicWord(rawWord) {
  const w = rawWord
    .replace(/\u0640/g, "") // strip Tatweel/Kashida
    .replace(/[\u200E\u200F\u202A-\u202E\u2066-\u2069]/g, "")
    .replace(/ٱ/g, "ا")
    .replace(/ک/g, "ك")
    .replace(/ی/g, "ي")
    .trim();
  if (!w) return "";
  if (/^\d+$/.test(w)) return numberToArabicIPA(parseInt(w, 10));
  if (/^[a-z0-9']+$/i.test(w)) {
    const low = w.toLowerCase();
    if (low === "puretts") return "pjˈʊr tiː tiː ˈes";
    if (low === "tts") return "tiː tiː ˈes";
    if (low === "ai") return "ˈej ˈaj";
    return low;
  }
  if (/^-+$/.test(w)) return "";

  const bare = w.replace(AR_DIACRITICS_RE, "");
  const hasExplicitVowels = /[ًٌٍَُِْ]/.test(w);

  // 1. Direct full-word lexicon hit
  if (!hasExplicitVowels && AR_LEXICON[bare]) {
    const lexVal = AR_LEXICON[bare];
    const minIdx = /^(?:al|wal|bɪl|lɪl|ass|att|ann|aðð|aʃʃ|arr)/.test(lexVal) ? 2 : 0;
    return applyArabicStress(lexVal, minIdx);
  }

  // 2. Proclitic + Definite article (الـ) parser with Sun Letter assimilation
  let prefixIpa = "";
  let stem = w;

  const tryDefiniteArticle = (procliticIpa, afterAl) => {
    const afterBare = afterAl.replace(AR_DIACRITICS_RE, "");
    if (afterBare.length < 2) return false;
    const firstLetter = afterBare[0];
    if (AR_SUN_LETTERS.has(firstLetter)) {
      const sunIpa = AR_CONS_IPA[firstLetter] || "";
      // Assimilate ل into sun letter (e.g., التربة -> attʊrba, بالتخطيط -> bɪttɑxtiːt)
      prefixIpa = procliticIpa + sunIpa;
    } else {
      prefixIpa = procliticIpa + "l";
    }
    stem = afterAl;
    return true;
  };

  if (bare.startsWith("وال") && bare.length >= 5) {
    tryDefiniteArticle("wa", w.replace(/^و[\u064B-\u065F\u0670]*ا[\u064B-\u065F\u0670]*ل[\u064B-\u065F\u0670]*/, ""));
  } else if (bare.startsWith("فال") && bare.length >= 5) {
    tryDefiniteArticle("fa", w.replace(/^ف[\u064B-\u065F\u0670]*ا[\u064B-\u065F\u0670]*ل[\u064B-\u065F\u0670]*/, ""));
  } else if (bare.startsWith("بال") && bare.length >= 5) {
    tryDefiniteArticle("bɪ", w.replace(/^ب[\u064B-\u065F\u0670]*ا[\u064B-\u065F\u0670]*ل[\u064B-\u065F\u0670]*/, ""));
  } else if (bare.startsWith("كال") && bare.length >= 5) {
    tryDefiniteArticle("ka", w.replace(/^ك[\u064B-\u065F\u0670]*ا[\u064B-\u065F\u0670]*ل[\u064B-\u065F\u0670]*/, ""));
  } else if (bare.startsWith("لل") && bare.length >= 4 && bare !== "لله") {
    tryDefiniteArticle("lɪ", w.replace(/^ل[\u064B-\u065F\u0670]*ل[\u064B-\u065F\u0670]*/, ""));
  } else if (bare.startsWith("ال") && bare.length >= 4) {
    tryDefiniteArticle("a", w.replace(/^ا[\u064B-\u065F\u0670]*ل[\u064B-\u065F\u0670]*/, ""));
  } else if (bare.startsWith("و") && bare.length >= 4) {
    // Check if leading و is the conjunction "and" (wa-) before a known word or prefix
    const restW = w.replace(/^و[\u064B-\u065F\u0670]*/, "");
    const restBare = restW.replace(AR_DIACRITICS_RE, "");
    if (AR_LEXICON[restBare] || /^[أإآمتينلبسد]/.test(restBare)) {
      prefixIpa = "wa";
      stem = restW;
    }
  } else if ((bare.startsWith("ب") || bare.startsWith("ل") || bare.startsWith("ف")) && bare.length >= 4) {
    const restW = w.slice(1).replace(/^[\u064B-\u065F\u0670]+/, "");
    const restBare = restW.replace(AR_DIACRITICS_RE, "");
    const isTafIil = restBare.length === 5 && restBare[0] === "ت" && restBare[3] === "ي";
    if (AR_LEXICON[restBare] || isTafIil) {
      prefixIpa = bare[0] === "ب" ? "bɪ" : (bare[0] === "ل" ? "lɪ" : "fa");
      stem = restW;
    }
  }

  let stemIpa = phonemizeArabicStem(stem);
  // Avoid triple identical consonant when sun-letter assimilation meets an already geminated onset
  if (prefixIpa && stemIpa && prefixIpa.slice(-1) === stemIpa[0] && stemIpa[1] === stemIpa[0]) {
    stemIpa = stemIpa.slice(1);
  }
  const combined = prefixIpa + stemIpa;
  // Filter strictly to Kokoro-82M valid phoneme characters
  const safeIpa = combined.replace(/[^a-zɑɐɒæβɔɕçɖðʤəɚɛɜɟɡɥɨɪʝɯɰŋɳɲɴøɸθœɹɾɻʁɽʂʃʈʧʊʋʌɣɤχʎʒʔˈˌː]/g, "");
  return applyArabicStress(safeIpa, prefixIpa.length);
}

/**
 * Russian (ru-RU) Cyrillic word-to-IPA G2P engine.
 * Models palatalization before soft vowels (я, е, ё, ю, и, ь), akanje (unstressed о -> ɐ), and final devoicing.
 */
const RU_CHAR_MAP = {
  "а": "a", "б": "b", "в": "v", "г": "ɡ", "д": "d", "е": "je", "ё": "ˈjo",
  "ж": "ʒ", "з": "z", "и": "i", "й": "j", "к": "k", "л": "l", "м": "m",
  "н": "n", "о": "o", "п": "p", "р": "ɾ", "с": "s", "т": "t", "у": "u",
  "ф": "f", "х": "x", "ц": "ts", "ч": "ʨ", "ш": "ʂ", "щ": "ɕː", "ъ": "",
  "ы": "ɨ", "ь": "ʲ", "э": "ɛ", "ю": "ju", "я": "ja"
};

function phonemizeRussianWord(rawWord) {
  const w = rawWord.toLowerCase().trim();
  if (!w) return "";
  if (w === "привет") return "pɾʲɪvˈet";
  if (w === "здравствуйте") return "zdɾˈastvʊjtʲe";
  if (w === "добро") return "dɐbɾˈo";
  if (w === "пожаловать") return "pɐʒˈaləvətʲ";

  let ipa = "";
  for (const ch of w) {
    if (RU_CHAR_MAP[ch] !== undefined) {
      ipa += RU_CHAR_MAP[ch];
    } else if (/[a-z0-9]/.test(ch)) {
      ipa += ch;
    }
  }
  if (ipa && !ipa.includes("ˈ")) {
    ipa = ipa.replace(/([aeiouɨɛ])/, "ˈ$1");
  }
  return ipa;
}

/**
 * Phonemizes text into target language IPA phonemes
 * while preserving punctuation so Kokoro-82M maintains natural prosody and clause pauses.
 */
async function phonemizePortugueseKeepPunctuation(text, lang = "pt-PT") {
  if (lang === "ja-JP") {
    return phonemizeJapaneseText(text);
  }
  if (lang === "zh-CN") {
    return await phonemizeChineseText(text);
  }
  if (lang === "hi-IN") {
    const hiNorm = text
      .replace(/।/g, ".")
      .replace(/(\d+)\s*%/g, "$1 प्रतिशत")
      .replace(/[०-९]/g, d => String("०१२३४५६७८९".indexOf(d)));
    const hiTokens = hiNorm.match(/[\u0900-\u097FA-Za-z0-9-]+|[,;:.!?—…"«»“”]+/g) || [];
    const hiOut = [];
    for (const tok of hiTokens) {
      if (/^[,;:.!?—…"«»“”]+$/.test(tok)) {
        if (hiOut.length > 0) hiOut[hiOut.length - 1] += tok;
      } else {
        const ph = phonemizeHindiWord(tok);
        if (ph) hiOut.push(ph);
      }
    }
    return hiOut.join(" ").replace(/\s+/g, " ").trim().normalize("NFD");
  }
  if (lang === "ur-PK") {
    const urNorm = text.replace(/۔/g, ".").replace(/،/g, ",").replace(/؟/g, "?");
    const urTokens = urNorm.match(/[\u0600-\u06FFA-Za-z0-9'-]+|[,;:.!?—…"«»“”]+/g) || [];
    const urOut = [];
    for (const tok of urTokens) {
      if (/^[,;:.!?—…"«»“”]+$/.test(tok)) {
        if (urOut.length > 0) urOut[urOut.length - 1] += tok;
      } else {
        const ph = phonemizeUrduWord(tok);
        if (ph) urOut.push(ph);
      }
    }
    return urOut.join(" ").replace(/\s+/g, " ").trim().normalize("NFD");
  }
  if (lang === "ar-SA") {
    const arNorm = text
      .replace(/۔/g, ".")
      .replace(/،/g, ",")
      .replace(/؛/g, ";")
      .replace(/؟/g, "?")
      .replace(/[٠-٩]/g, d => String("٠١٢٣٤٥٦٧٨٩".indexOf(d)))
      .replace(/[۰-۹]/g, d => String("۰۱۲۳۴۵۶۷۸۹".indexOf(d)))
      .replace(/(\d+)\s*[%٪]/g, "$1 بالمئة")
      .replace(/\(([^)]+)\)/g, ", $1,");
    const arTokens = arNorm.match(/[\u0600-\u06FFA-Za-z0-9']+|[,;:.!?—…"«»“”]+/g) || [];
    const arOut = [];
    for (const tok of arTokens) {
      if (/^[,;:.!?—…"«»“”]+$/.test(tok)) {
        if (arOut.length > 0) arOut[arOut.length - 1] += tok;
      } else {
        const ph = phonemizeArabicWord(tok);
        if (ph) arOut.push(ph);
      }
    }
    let finalAr = arOut.join(" ").replace(/\s+/g, " ").replace(/,\s*([.!?])$/, "$1").replace(/,\s*$/, "").trim();
    if (finalAr && !/[.!?—…]$/.test(finalAr)) {
      finalAr += ".";
    }
    return finalAr;
  }
  if (lang === "ru-RU") {
    const ruTokens = text.match(/[\u0400-\u04FFA-Za-z0-9'-]+|[,;:.!?—…"«»“”]+/g) || [];
    const ruOut = [];
    for (const tok of ruTokens) {
      if (/^[,;:.!?—…"«»“”]+$/.test(tok)) {
        if (ruOut.length > 0) ruOut[ruOut.length - 1] += tok;
      } else {
        const ph = phonemizeRussianWord(tok);
        if (ph) ruOut.push(ph);
      }
    }
    return ruOut.join(" ").replace(/\s+/g, " ").trim().normalize("NFD");
  }

  let normalized = text;
  if (lang.startsWith("es")) {
    normalized = normalized
      .replace(/(\d+)\s*%/g, "$1 por ciento")
      .replace(/%/g, " por ciento ")
      .replace(/€\s*(\d+)/g, "$1 euros")
      .replace(/(\d+)\s*€/g, "$1 euros");
  } else if (lang.startsWith("fr")) {
    normalized = normalized
      .replace(/(\d+)\s*%/g, "$1 pour cent")
      .replace(/%/g, " pour cent ")
      .replace(/€\s*(\d+)/g, "$1 euros")
      .replace(/(\d+)\s*€/g, "$1 euros");
  } else if (lang.startsWith("de")) {
    normalized = normalized
      .replace(/(\d+)\s*%/g, "$1 Prozent")
      .replace(/%/g, " Prozent ")
      .replace(/€\s*(\d+)/g, "$1 Euro")
      .replace(/(\d+)\s*€/g, "$1 Euro");
  } else if (lang.startsWith("it")) {
    normalized = normalized
      .replace(/(\d+)\s*%/g, "$1 per cento")
      .replace(/%/g, " per cento ")
      .replace(/€\s*(\d+)/g, "$1 euro")
      .replace(/(\d+)\s*€/g, "$1 euro");
  } else {
    normalized = normalized
      .replace(/(\d+)\s*%/g, "$1 por cento")
      .replace(/%/g, " por cento ")
      .replace(/€\s*(\d+)/g, "$1 euros")
      .replace(/(\d+)\s*€/g, "$1 euros");
  }

  // Tokenize into words and punctuation clusters
  const tokens = normalized.match(/[A-Za-zÀ-ÖØ-öø-ÿŒœĂăÂâÎîȘșȚțĞğİıŞşÇçÖöÜüß0-9'-]+|[,;:.!?¡¿—…"«»“”]+/g) || [];
  const out = [];

  for (let t = 0; t < tokens.length; t++) {
    const tok = tokens[t];
    if (/^[,;:.!?¡¿—…"«»“”]+$/.test(tok)) {
      if (out.length > 0) {
        out[out.length - 1] += tok;
      }
    } else {
      let ph = "";
      if (lang === "pt-BR") {
        ph = phonemizePortugueseBrazilWord(tok);
      } else if (lang === "es-ES") {
        ph = phonemizeSpanishWord(tok, true);
      } else if (lang === "es-419") {
        ph = phonemizeSpanishWord(tok, false);
      } else if (lang === "fr-FR") {
        ph = phonemizeFrenchWord(tok);
      } else if (lang === "it-IT") {
        ph = phonemizeItalianWord(tok);
      } else if (lang === "de-DE") {
        ph = phonemizeGermanWord(tok);
      } else if (lang === "id-ID") {
        ph = phonemizeIndonesianWord(tok);
      } else if (lang === "tr-TR") {
        ph = phonemizeTurkishWord(tok);
      } else {
        ph = phonemizePortugueseWord(tok);
      }

      if (ph) {
        // Apply European Portuguese cross-word sibilant sandhi (liaison) when lang === "pt-PT"
        if (lang === "pt-PT" && out.length > 0 && out[out.length - 1].endsWith("ʃ")) {
          const nextFirst = ph.startsWith("ˈ") ? ph.slice(1, 2) : ph.slice(0, 1);
          if ("aɐeɛɨioɔujw".includes(nextFirst)) {
            out[out.length - 1] = out[out.length - 1].slice(0, -1) + "z";
          } else if ("bdɡvzʒmnɲlʎɾʁ".includes(nextFirst)) {
            out[out.length - 1] = out[out.length - 1].slice(0, -1) + "ʒ";
          }
        }
        out.push(ph);
      }
    }
  }

  return out.join(" ").replace(/\s+/g, " ").trim().normalize("NFD");
}

/**
 * Ensures every IPA character sent to Kokoro-82M is valid in Kokoro's 114-token vocabulary:
 * - Decomposes precomposed nasal vowels (ã/ẽ/ĩ/õ/ũ) into base vowel + U+0303 (preserving ç U+00E7!)
 * - Maps out-of-vocab IPA symbols (ɫ -> l, ɦ -> h, ʱ -> ʰ, ʏ -> ɪ) so nothing is silently dropped.
 */
function sanitizeKokoroPhonemes(ipa) {
  if (!ipa) return "";
  return ipa
    .replace(/ã/g, "a\u0303")
    .replace(/ẽ/g, "e\u0303")
    .replace(/ĩ/g, "i\u0303")
    .replace(/õ/g, "o\u0303")
    .replace(/ũ/g, "u\u0303")
    .replace(/ɫ/g, "l")
    .replace(/ɦ/g, "h")
    .replace(/ʱ/g, "ʰ")
    .replace(/ʏ/g, "ɪ");
}

/**
 * Resolves any voice ID (standard English or multilingual) to its underlying Kokoro .bin embedding file name.
 */
function resolveVoiceBinName(voiceId) {
  if (PORTUGUESE_VOICE_MAP[voiceId]) {
    return PORTUGUESE_VOICE_MAP[voiceId].bin;
  }
  return voiceId || "af_heart";
}

/**
 * Returns true if the given Kokoro voice ID is a male voice (used for gender-matched emotion prosody transfer).
 */
function isMaleKokoroVoice(voiceId) {
  const v = String(voiceId || "").toLowerCase();
  if (/^[a-z]m_/.test(v)) return true;
  if (/(?:_alex|_santa|_mateo|_mateus|_duarte|_nicola|_kumo|_omega|_psi|_yunjian|_yunxi|_yunxia|_yunyang|_lukas|_markus|_hamza|_bilal|_omar|_tariq|_budi|_emre|_dmitri)$/.test(v)) {
    return true;
  }
  return false;
}

/**
 * Selects a gender-matched expressive Kokoro-82M prosody donor voice for Neural Prosody Transfer.
 * Kokoro-82M's 256-dim style vector splits cleanly into:
 *  - [0..127]: Speaker Timbre / Identity (kept mostly from the user's chosen voice)
 *  - [128..255]: Prosody / Pitch Contour (F0) / Energy / Rhythm (blended from the expressive donor)
 */
function getEmotionProsodyDonor(emotion, primaryVoiceId) {
  if (!emotion || emotion === "neutral") return null;
  const male = isMaleKokoroVoice(primaryVoiceId);
  switch (emotion) {
    case "excited":
      return male
        ? { bin: "am_puck", prosodyWeight: 0.72, timbreWeight: 0.14 }
        : { bin: "af_sky", prosodyWeight: 0.68, timbreWeight: 0.14 };
    case "angry":
      return male
        ? { bin: "am_fenrir", prosodyWeight: 0.75, timbreWeight: 0.22 }
        : { bin: "af_kore", prosodyWeight: 0.70, timbreWeight: 0.18 };
    case "whisper":
      return male
        ? { bin: "af_nicole", prosodyWeight: 0.58, timbreWeight: 0.08 }
        : { bin: "af_nicole", prosodyWeight: 0.72, timbreWeight: 0.24 };
    case "sad":
      return male
        ? { bin: "bm_fable", prosodyWeight: 0.65, timbreWeight: 0.12 }
        : { bin: "af_sarah", prosodyWeight: 0.65, timbreWeight: 0.15 };
    case "scared":
      return male
        ? { bin: "am_echo", prosodyWeight: 0.65, timbreWeight: 0.12 }
        : { bin: "af_nicole", prosodyWeight: 0.65, timbreWeight: 0.15 };
    case "storytelling":
      return male
        ? { bin: "bm_fable", prosodyWeight: 0.55, timbreWeight: 0.10 }
        : { bin: "af_heart", prosodyWeight: 0.55, timbreWeight: 0.10 };
    case "warm":
      return male
        ? { bin: "am_michael", prosodyWeight: 0.50, timbreWeight: 0.10 }
        : { bin: "af_heart", prosodyWeight: 0.55, timbreWeight: 0.10 };
    default:
      return null;
  }
}

/**
 * Phonemizes English (en-US / en-GB) text into Kokoro-compatible IPA phonemes while
 * preserving punctuation (!, ?, ,, ., ;, :, —, …, “, ”) so exclamation and question contours stay intact.
 */
async function phonemizeEnglishForKokoro(text, isBritish = false) {
  const lang = isBritish ? "en" : "en-us";
  // Normalize smart/straight quotes and split on punctuation so eSpeak never strips !, ?, or clause pauses
  let quoteOpen = true;
  const quoteNorm = String(text || "").replace(/"/g, () => {
    const q = quoteOpen ? "“" : "”";
    quoteOpen = !quoteOpen;
    return q;
  });
  const parts = quoteNorm.split(/([,;:.!?—…“”()]+)/g);
  const out = [];

  for (const part of parts) {
    if (!part) continue;
    if (/^[,;:.!?—…“”()]+$/.test(part)) {
      const cleanPunct = part.replace(/[()]/g, "");
      if (cleanPunct) {
        if (out.length > 0 && !/^[“]/.test(cleanPunct)) {
          out[out.length - 1] += cleanPunct;
        } else {
          out.push(cleanPunct);
        }
      }
    } else if (part.trim()) {
      const arr = await espeakPhonemize(part.trim(), lang);
      let ipa = (Array.isArray(arr) ? arr.join(" ") : String(arr || ""))
        .replace(/kəkˈoːɹoʊ/g, "kˈoʊkəɹoʊ")
        .replace(/kəkˈɔːɹəʊ/g, "kˈəʊkəɹəʊ")
        .replace(/tʃ/g, "ʧ")
        .replace(/dʒ/g, "ʤ")
        .replace(/ʲ/g, "j")
        .replace(/r/g, "ɹ")
        .replace(/x/g, "k")
        .replace(/ɬ/g, "l")
        .trim();
      if (!isBritish) {
        ipa = ipa.replace(/(?<=nˈaɪn)ti(?!ː)/g, "di");
      }
      if (ipa) {
        if (out.length > 0 && out[out.length - 1].endsWith("“")) {
          out[out.length - 1] += ipa;
        } else {
          out.push(ipa);
        }
      }
    }
  }
  return out.join(" ").replace(/\s+/g, " ").trim();
}

/**
 * Synthesizes a chunk of text with optional Voice Blending AND Neural Emotion Prosody Transfer
 * using Kokoro-82M's 256-dim style vector (indices 0..127 = timbre, indices 128..255 = prosody/emotion).
 */
async function generateChunkWithVoiceOrBlend(tts, chunkTextStr, primaryVoiceId, speedValue, blendVoiceId = null, blendWeight = 0, deliveryStyle = null) {
  // Apply subtle natural cadence calibration for slower baseline embeddings (am_adam, bm_george)
  // so 1.0x slider speed sounds energetic and well-paced rather than dragging.
  let effectiveSpeed = speedValue;
  if (primaryVoiceId === "am_adam") {
    effectiveSpeed = Math.min(2.0, +(speedValue * 1.08).toFixed(3));
  } else if (primaryVoiceId === "bm_george") {
    effectiveSpeed = Math.min(2.0, +(speedValue * 1.04).toFixed(3));
  }

  // If the user explicitly directed [Excited]/[Exciting]/[Angry]/[Shouting] on a flat declarative sentence,
  // reinforce trailing period/bare ending with '!' so Kokoro's prosody predictor generates an expressive pitch arc.
  let synthText = chunkTextStr;
  if (deliveryStyle && deliveryStyle.exclaimHint) {
    const trimmed = synthText.trim();
    if (trimmed && !/[!?！？]["'”’»)\]}]*$/.test(trimmed)) {
      if (/\.(["'”’»)\]}]*)$/.test(trimmed)) {
        synthText = trimmed.replace(/\.(["'”’»)\]}]*)$/, "!$1");
      } else if (!/[,;:—…]$/.test(trimmed)) {
        synthText = trimmed + "!";
      }
    }
  }

  const useBlend = Boolean(blendVoiceId && blendWeight > 0 && blendVoiceId !== primaryVoiceId);
  const isPrimaryMultilingual = Boolean(PORTUGUESE_VOICE_MAP[primaryVoiceId]);
  const binA = resolveVoiceBinName(primaryVoiceId);
  const emotionDonor = deliveryStyle && deliveryStyle.emotion && deliveryStyle.emotion !== "neutral"
    ? getEmotionProsodyDonor(deliveryStyle.emotion, primaryVoiceId)
    : null;
  const useEmotionProsody = Boolean(emotionDonor && emotionDonor.bin && emotionDonor.bin !== binA);

  if (!useBlend && !useEmotionProsody) {
    if (isPrimaryMultilingual) {
      return await generatePortugueseChunk(tts, synthText, primaryVoiceId, effectiveSpeed);
    }
    return await tts.generate(synthText, {
      voice: primaryVoiceId,
      speed: effectiveSpeed
    });
  }

  // Direct Kokoro Style-Vector path (supports Voice Blender + Neural Emotion Prosody Transfer)
  let phonemes = "";
  if (isPrimaryMultilingual) {
    const voiceCfg = PORTUGUESE_VOICE_MAP[primaryVoiceId];
    phonemes = await phonemizePortugueseKeepPunctuation(synthText, voiceCfg.lang);
  } else {
    const isBritish = primaryVoiceId.startsWith("b");
    phonemes = await phonemizeEnglishForKokoro(synthText, isBritish);
  }

  if (!phonemes) {
    return { audio: new Float32Array(0), sampling_rate: 24000 };
  }
  phonemes = sanitizeKokoroPhonemes(phonemes);

  const { input_ids } = tts.tokenizer(phonemes, { truncation: true });
  const seqLen = input_ids.dims ? input_ids.dims.at(-1) : input_ids.size;
  const numTokens = Math.min(Math.max(seqLen - 2, 0), 509);
  const offset = numTokens * STYLE_DIM;

  const voiceDataA = await getCustomVoiceData(binA);
  const mixedSlice = new Float32Array(STYLE_DIM);
  for (let k = 0; k < STYLE_DIM; k++) {
    mixedSlice[k] = voiceDataA[offset + k] || 0;
  }

  // 1. Optional user Voice Blender interpolation across full 256-dim vector
  if (useBlend) {
    const binB = resolveVoiceBinName(blendVoiceId);
    const voiceDataB = await getCustomVoiceData(binB);
    const wB = Math.max(0, Math.min(1, parseFloat(blendWeight) || 0));
    const wA = 1 - wB;
    for (let k = 0; k < STYLE_DIM; k++) {
      mixedSlice[k] = wA * mixedSlice[k] + wB * (voiceDataB[offset + k] || 0);
    }
  }

  // 2. Neural Emotion Prosody Transfer:
  // Preserve speaker timbre in [0..127] while injecting expressive pitch/energy prosody in [128..255]
  if (useEmotionProsody) {
    try {
      const donorData = await getCustomVoiceData(emotionDonor.bin);
      const tW = Math.max(0, Math.min(0.35, emotionDonor.timbreWeight || 0));
      const pW = Math.max(0, Math.min(0.85, emotionDonor.prosodyWeight || 0));
      for (let k = 0; k < 128; k++) {
        mixedSlice[k] = (1 - tW) * mixedSlice[k] + tW * (donorData[offset + k] || 0);
      }
      for (let k = 128; k < STYLE_DIM; k++) {
        mixedSlice[k] = (1 - pW) * mixedSlice[k] + pW * (donorData[offset + k] || 0);
      }
    } catch (donorErr) {
      console.warn("Emotion prosody donor load skipped, using base voice + acoustic shaping:", donorErr);
    }
  }

  const TensorCtor = input_ids.constructor;
  const inputs = {
    input_ids,
    style: new TensorCtor("float32", mixedSlice, [1, STYLE_DIM]),
    speed: new TensorCtor("float32", [effectiveSpeed], [1])
  };

  const { waveform } = await tts.model(inputs);
  return {
    audio: waveform.data,
    sampling_rate: 24000
  };
}

/**
 * Synthesizes a chunk of European Portuguese text using Kokoro-82M + eSpeak-NG pt-PT IPA phonemes.
 */
async function generatePortugueseChunk(tts, chunkTextStr, voiceId, speedValue) {
  const voiceCfg = PORTUGUESE_VOICE_MAP[voiceId];
  const rawPhonemes = await phonemizePortugueseKeepPunctuation(chunkTextStr, voiceCfg.lang);
  const phonemes = sanitizeKokoroPhonemes(rawPhonemes);
  if (!phonemes) {
    return { audio: new Float32Array(0), sampling_rate: 24000 };
  }

  const { input_ids } = tts.tokenizer(phonemes, { truncation: true });
  const seqLen = input_ids.dims ? input_ids.dims.at(-1) : input_ids.size;
  const numTokens = Math.min(Math.max(seqLen - 2, 0), 509);

  const voiceData = await getCustomVoiceData(voiceCfg.bin);
  const offset = numTokens * STYLE_DIM;
  const styleSlice = voiceData.slice(offset, offset + STYLE_DIM);

  const TensorCtor = input_ids.constructor;
  const inputs = {
    input_ids,
    style: new TensorCtor("float32", styleSlice, [1, STYLE_DIM]),
    speed: new TensorCtor("float32", [speedValue], [1])
  };

  const { waveform } = await tts.model(inputs);
  return {
    audio: waveform.data,
    sampling_rate: 24000
  };
}

/**
 * Initializes Kokoro TTS with the optimal precision for the target device:
 * - WebGPU: Enforces "fp32" on "onnx-community/Kokoro-82M-v1.0-ONNX".
 *   CRITICAL: ONNX Runtime WebGPU integer quantization (q8/q4) has known shader kernel bugs
 *   that cause garbled/robotic noise (q8) or accelerated/chipmunk speech (q4).
 *   Float32 runs natively on GPU tensor cores with 100% mathematical fidelity and crystal-clear human sound.
 * - WASM CPU: Uses "q8" (or "q4") which runs smoothly via CPU SIMD instructions with zero GPU driver bugs.
 */
let initPromise = null;
let initPromiseKey = null;

async function getOrInitTTS(requestedMode = "wasm-q4") {
  const wantsWasmQ4 = requestedMode === "wasm-q4" || requestedMode === "q4";
  const wantsWasm = wantsWasmQ4 || requestedMode === "wasm" || requestedMode === "wasm-mobile" || requestedMode === "q8";
  const isMobileWebGPU = requestedMode === "webgpu-mobile";

  // Check if WebGPU is available and backed by real hardware (not a Windows WARP/SwiftShader software fallback)
  let canUseWebGPU = false;
  if (!wantsWasm && typeof navigator !== "undefined" && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter({
        powerPreference: isMobileWebGPU ? "low-power" : "high-performance"
      });
      if (adapter && !adapter.isFallbackAdapter) {
        const info = adapter.info || (typeof adapter.requestAdapterInfo === "function" ? await adapter.requestAdapterInfo().catch(() => ({})) : {});
        const desc = `${info.vendor || ""} ${info.architecture || ""} ${info.description || ""} ${info.device || ""}`.toLowerCase();
        const isSoftwareRenderer = info.isFallbackAdapter || /basic render|swiftshader|llvmpipe|software|warp|microsoft basic/.test(desc);
        if (!isSoftwareRenderer) {
          canUseWebGPU = true;
        } else {
          console.warn("Rejected software/fallback WebGPU adapter in favor of fast WASM SIMD:", desc);
        }
      }
    } catch (e) {
      console.warn("Worker WebGPU requestAdapter failed:", e);
      canUseWebGPU = false;
    }
  }

  const targetDevice = canUseWebGPU ? "webgpu" : "wasm";
  const targetDtype = canUseWebGPU ? "fp32" : (wantsWasmQ4 ? "q4" : "q8");
  const cacheKey = `${targetDevice}-${targetDtype}`;

  if (ttsInstance && currentDtype === cacheKey) {
    self.postMessage({
      status: "device_ready",
      device: currentDevice,
      dtype: targetDtype,
      mobile: isMobileWebGPU || requestedMode === "wasm-mobile"
    });
    return ttsInstance;
  }

  // If an initialization for the exact same engine/dtype is already in-flight (e.g. from background preload), reuse it!
  if (initPromise && initPromiseKey === cacheKey) {
    return initPromise;
  }

  const progressCb = (p) => {
    if (p.status === "progress" && p.total > 0) {
      const pct = Math.round((p.loaded / p.total) * 100);
      self.postMessage({
        status: "progress",
        data: { percent: pct, file: p.file || "weights", message: `Downloading ${p.file || "weights"}: ${pct}%` }
      });
    } else if (p.status === "done") {
      self.postMessage({
        status: "progress",
        data: { percent: 100, file: "weights", message: "Weights cached locally! Ready to speak." }
      });
    }
  };

  initPromiseKey = cacheKey;
  initPromise = (async () => {
    try {
      // 1. Attempt WebGPU hardware acceleration (Desktop Studio or Mobile Low-VRAM WebGPU)
      if (canUseWebGPU) {
        try {
          const modeLabel = isMobileWebGPU ? "Mobile WebGPU (Low-VRAM Mode ⚡)" : "WebGPU (FP32 Hardware Accelerated 🚀)";
          self.postMessage({
            status: "progress",
            data: { percent: 0, file: "Connecting...", message: `Initializing Kokoro on ${modeLabel}...` }
          });

          ttsInstance = await KokoroTTS.from_pretrained("onnx-community/Kokoro-82M-v1.0-ONNX", {
            dtype: "fp32",
            device: "webgpu",
            progress_callback: progressCb
          });
          currentDevice = "webgpu";
          currentDtype = cacheKey;
          self.postMessage({ status: "device_ready", device: "webgpu", dtype: "fp32", mobile: isMobileWebGPU });
          return ttsInstance;
        } catch (gpuErr) {
          console.warn("WebGPU initialization failed, falling back to WASM CPU:", gpuErr);
          ttsInstance = null;
        }
      }

      // 2. WebAssembly CPU SIMD with q8 (~85 MB) or q4 (~45 MB) — 4x-8x faster download & zero GPU shader stalls
      const wasmDtype = wantsWasmQ4 ? "q4" : "q8";
      const wasmLabel = wantsWasmQ4 ? "Turbo Mode ⚡⚡ (~45 MB)" : (requestedMode === "wasm-mobile" ? "Mobile Fast Mode 📱" : "Fast Mode ⚡ (~85 MB)");
      self.postMessage({
        status: "progress",
        data: { percent: 0, file: "Connecting...", message: `Initializing Kokoro on ${wasmLabel}...` }
      });

      ttsInstance = await KokoroTTS.from_pretrained("onnx-community/Kokoro-82M-v1.0-ONNX", {
        dtype: wasmDtype,
        device: "wasm",
        progress_callback: progressCb
      });
      currentDevice = "wasm";
      currentDtype = `wasm-${wasmDtype}`;
      self.postMessage({ status: "device_ready", device: "wasm", dtype: wasmDtype, mobile: requestedMode === "wasm-mobile" });
      return ttsInstance;
    } finally {
      initPromise = null;
      initPromiseKey = null;
    }
  })();

  return initPromise;
}

/**
 * Sanitizes Markdown, ChatGPT/LLM formatting, asterisks, hashes, and unspoken decorative punctuation
 * so eSpeak-NG / G2P never reads "asterisk asterisk", "hash", "underscore", or "backtick" out loud,
 * while preserving natural prosody punctuation (. , ! ? ; : — ' ").
 */
function sanitizeTextForSpeech(rawText) {
  if (!rawText) return "";
  return String(rawText)
    // 1. Convert Markdown links [label](url) -> label (and strip bare image syntax ![alt](url))
    .replace(/!\[([^\]]*)\]\([^)]+\)/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    // 2. Strip fenced code block markers ```lang or ~~~
    .replace(/```[a-zA-Z0-9_-]*\n?/g, " ")
    .replace(/~~~[a-zA-Z0-9_-]*\n?/g, " ")
    // 3. Convert horizontal rules / section dividers (---, ***, ___, ===) on their own line to a period pause
    .replace(/^\s*(?:[-*_~=+]{3,})\s*$/gm, ".")
    // 4. Strip Markdown heading hashes at start of lines (e.g. "### 1. Intro" -> "1. Intro")
    .replace(/^\s*#{1,6}\s+/gm, "")
    // 5. Strip Markdown blockquote markers (>) and bullet symbols (*, -, +, •, ▪, ▸, ►) at line start
    .replace(/^\s*(?:>\s*)+/gm, "")
    .replace(/^\s*[*+•▪▸►◦‣⁃-]\s+/gm, "")
    // 6. Strip all remaining asterisks (*, **, ***), underscores used for emphasis (_word_, __word__), backticks (`), tildes (~), carets (^), and pipes (|)
    .replace(/\*+/g, "")
    .replace(/`+/g, "")
    .replace(/~+/g, "")
    .replace(/\^+/g, "")
    .replace(/\|+/g, " ")
    .replace(/(^|\s)_+([^_]+)_+(?=\s|[.,!?;:]|$)/g, "$1$2")
    .replace(/_{2,}/g, " ")
    // 7. Strip standalone hashes (#) not followed by a digit (keep "#1" as number 1, strip "#topic" -> "topic")
    .replace(/#(?=\d)/g, "number ")
    .replace(/#+/g, "")
    // 8. Strip citation numbers, bracketed stage/emotion directions ([whispering], [pause]), and HTML tags
    .replace(/\[\d+\]/g, "")
    .replace(/\[[^\]]{1,80}\]/g, " ")
    .replace(/<\/?[a-zA-Z][^>]*>/g, " ")
    .replace(/[\[\]{}<>\\]/g, " ")
    // 9. Normalize repeated punctuation & spaced hyphens (e.g. "...." -> ".", "??!" -> "?!", "--" / " - " -> " — ")
    .replace(/\s*--\s*/g, " — ")
    .replace(/(\S)\s+[-–]\s+(\S)/g, "$1 — $2")
    .replace(/\.{2,}/g, ".")
    .replace(/!{2,}/g, "!")
    .replace(/\?{2,}/g, "?")
    .replace(/,{2,}/g, ",")
    // 10. Remove isolated punctuation tokens sitting alone between spaces (e.g. " / ", " - - ")
    .replace(/(^|\s)[/\\-]+(?=\s|$)/g, " ")
    .replace(/[ \t]{2,}/g, " ")
    .trim();
}

/**
 * Maps friendly speaker labels (e.g. "[Adam]:", "[Heart]:", "[Emma]:", "[Dora]:")
 * in Multi-Speaker Dialogue scripts to their exact Kokoro voice ID.
 */
const SPEAKER_NAME_TO_VOICE = {
  "heart": "af_heart", "af_heart": "af_heart",
  "bella": "af_bella", "af_bella": "af_bella",
  "nicole": "af_nicole", "af_nicole": "af_nicole",
  "aoede": "af_aoede", "af_aoede": "af_aoede",
  "kore": "af_kore", "af_kore": "af_kore",
  "nova": "af_nova", "af_nova": "af_nova",
  "alloy": "af_alloy", "af_alloy": "af_alloy",
  "jessica": "af_jessica", "af_jessica": "af_jessica",
  "river": "af_river", "af_river": "af_river",
  "sky": "af_sky", "af_sky": "af_sky",
  "sarah": "af_sarah", "af_sarah": "af_sarah",
  "adam": "am_adam", "am_adam": "am_adam",
  "michael": "am_michael", "am_michael": "am_michael",
  "puck": "am_puck", "am_puck": "am_puck",
  "liam": "am_liam", "am_liam": "am_liam",
  "onyx": "am_onyx", "am_onyx": "am_onyx",
  "eric": "am_eric", "am_eric": "am_eric",
  "echo": "am_echo", "am_echo": "am_echo",
  "fenrir": "am_fenrir", "am_fenrir": "am_fenrir",
  "emma": "bf_emma", "bf_emma": "bf_emma",
  "alice": "bf_alice", "bf_alice": "bf_alice",
  "lily": "bf_lily", "bf_lily": "bf_lily",
  "isabella": "bf_isabella", "bf_isabella": "bf_isabella",
  "fable": "bm_fable", "bm_fable": "bm_fable",
  "daniel": "bm_daniel", "bm_daniel": "bm_daniel",
  "george": "bm_george", "bm_george": "bm_george",
  "lewis": "bm_lewis", "bm_lewis": "bm_lewis",
  "dora": "pt_dora", "pt_dora": "pt_dora", "ptbr_dora": "ptbr_dora", "es_dora": "es_dora", "esla_dora": "esla_dora",
  "alex": "pt_alex", "pt_alex": "pt_alex", "ptbr_alex": "ptbr_alex", "es_alex": "es_alex", "esla_alex": "esla_alex",
  "duarte": "pt_santa", "pt_santa": "pt_santa",
  "mateus": "ptbr_santa", "ptbr_santa": "ptbr_santa",
  "mateo": "es_santa", "es_santa": "es_santa", "esla_santa": "esla_santa",
  "siwis": "ff_siwis", "ff_siwis": "ff_siwis",
  "sara": "if_sara", "if_sara": "if_sara",
  "nicola": "im_nicola", "im_nicola": "im_nicola",
  "alpha": "hf_alpha", "hf_alpha": "hf_alpha", "jf_alpha": "jf_alpha",
  "beta": "hf_beta", "hf_beta": "hf_beta",
  "omega": "hm_omega", "hm_omega": "hm_omega",
  "psi": "hm_psi", "hm_psi": "hm_psi",
  "kumo": "jm_kumo", "jm_kumo": "jm_kumo",
  "gongitsune": "jf_gongitsune", "nezumi": "jf_nezumi", "tebukuro": "jf_tebukuro",
  "xiaobei": "zf_xiaobei", "xiaoni": "zf_xiaoni", "xiaoxiao": "zf_xiaoxiao", "xiaoyi": "zf_xiaoyi",
  "yunjian": "zm_yunjian", "yunxi": "zm_yunxi", "yunxia": "zm_yunxia", "yunyang": "zm_yunyang",
  // Native Piper ONNX voices (Arabic, German, Russian, Turkish, Indonesian)
  "kareem": "ar_kareem", "ar_kareem": "ar_kareem", "ar_layla": "ar_kareem", "ar_omar": "ar_kareem",
  "tariq": "ar_clartts", "ar_clartts": "ar_clartts", "ar_tariq": "ar_clartts",
  "kerstin": "de_kerstin", "de_kerstin": "de_kerstin", "hanna": "de_kerstin", "de_hanna": "de_kerstin",
  "thorsten": "de_thorsten", "de_thorsten": "de_thorsten", "lukas": "de_thorsten", "de_lukas": "de_thorsten",
  "de_thorsten_hd": "de_thorsten_hd", "markus": "de_thorsten_hd", "de_markus": "de_thorsten_hd",
  "irina": "ru_irina", "ru_irina": "ru_irina", "elena": "ru_irina", "ru_elena": "ru_irina",
  "dmitri": "ru_dmitri", "ru_dmitri": "ru_dmitri",
  "denis": "ru_denis", "ru_denis": "ru_denis",
  "ruslan": "ru_ruslan", "ru_ruslan": "ru_ruslan",
  "kerem": "tr_dfki", "tr_dfki": "tr_dfki", "elif": "tr_dfki", "tr_elif": "tr_dfki", "emre": "tr_dfki", "tr_emre": "tr_dfki",
  "putri": "id_news", "id_news": "id_news", "id_putri": "id_news", "budi": "id_news", "id_budi": "id_news",
  "miguel": "pt_tugao", "tugao": "pt_tugao", "pt_tugao": "pt_tugao",
  "host": "af_heart", "guest": "am_adam", "narrator": "bm_george", "speaker 1": "af_heart", "speaker 2": "am_adam"
};

const DEFAULT_DELIVERY_STYLE = Object.freeze({
  emotion: "neutral",
  speedMult: 1.0,
  gain: 1.0,
  whisper: false,
  eqMode: "none",
  exclaimHint: false,
  pauseAfterBonus: 0
});

/**
 * Parses a bracketed stage/emotion/pacing tag like "[Exciting]", "[Mysterious, whispering, slow]",
 * "[Angry]", "[Sad]", "[Curious, storytelling]", "[long pause]", or "[2s pause]" into neural + acoustic delivery parameters.
 */
function parseEmotionDirective(rawInner) {
  const inner = String(rawInner || "").trim().toLowerCase();
  if (!inner) return null;

  let pauseSec = 0;
  const timedMatch = inner.match(/(?:^|\b)(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b/);
  if (timedMatch && /(?:pause|silence|wait|beat|s|sec)/.test(inner)) {
    pauseSec = Math.max(0.2, Math.min(4.0, parseFloat(timedMatch[1])));
  } else if (/\b(?:long\s*pause|deep\s*breath|silence|extended\s*pause)\b/.test(inner)) {
    pauseSec = 1.25;
  } else if (/\b(?:short\s*pause|brief\s*pause|beat|hesitat\w*)\b/.test(inner)) {
    pauseSec = 0.45;
  } else if (/\b(?:pause|breath|breathe|sigh|sighs|sighing|exhale|exhales|inhale|inhales|gasp|gasps|gulp)\b/.test(inner)) {
    pauseSec = 0.75;
  }

  const hasEmotionCue = /\b(?:whisper|hush|quiet|soft|intimat|gentle|gently|tender|sooth|secret|slow|mysteri|eeri|creep|ominous|spook|haunt|suspens|dramat|solemn|somber|sombre|sad|cry|weep|sob|melanchol|heartbrok|depress|sorrow|grief|grave|serious|dark|reflect|thoughtful|cautious|tense|nerv|fear|scar|terrif|anxi|trembl|fast|quick|rapid|hurri|urgent|panic|frantic|excit|energ|enthusias|upbeat|eager|cheer|happ|joy|playful|thrill|surpris|amaz|shock|angr|anger|furi|mad|rag|shout|yell|scream|loud|command|intens|fierc|stern|emphat|firm|confiden|bold|curio|storytell|warm|friendl|conversational|calm|neutral|normal|reset)\w*\b/.test(inner);

  // Pure pause / SFX tags do not override the current emotional style
  const isPurePauseOrSfx =
    (pauseSec > 0 && !hasEmotionCue) ||
    /^(?:sfx|sound|music|audio|fx)\s*:/i.test(inner) ||
    /^(?:chuckles?|laughs?|giggles?|coughs?|clears?\s+throat|applause|footsteps|whistle|whistles)$/i.test(inner);

  if (isPurePauseOrSfx) {
    return { pauseSec, style: null };
  }

  // Explicit reset back to neutral delivery
  if (/^(?:neutral|normal|default|reset|plain|calm)$/.test(inner)) {
    return { pauseSec, style: { ...DEFAULT_DELIVERY_STYLE } };
  }

  let emotion = "neutral";
  let speedMult = 1.0;
  let gain = 1.0;
  let whisper = false;
  let eqMode = "none";
  let exclaimHint = false;
  let pauseAfterBonus = 0;

  // 1. Excited / Happy / Energetic / Enthusiastic / Thrilled / Surprised
  if (/\b(?:excit\w*|energ\w*|enthusias\w*|upbeat|eager\w*|cheer\w*|happ\w*|joy\w*|playful\w*|thrill\w*|surpris\w*|amaz\w*|elated|hyped)\b/.test(inner)) {
    emotion = "excited";
    speedMult *= 1.12;
    gain *= 1.09;
    eqMode = "bright";
    exclaimHint = true;
  }

  // 2. Angry / Furious / Shouting / Intense / Urgent / Commanding
  if (/\b(?:angr\w*|anger|furi\w*|mad|rag\w*|shout\w*|yell\w*|scream\w*|loud\w*|command\w*|intens\w*|fierc\w*|stern\w*|emphat\w*|firm\w*|bold\w*)\b/.test(inner)) {
    emotion = "angry";
    speedMult *= 1.06;
    gain *= 1.17;
    eqMode = "intense";
    exclaimHint = true;
  }

  // 3. Whispering / Hushed / Soft / Intimate / Secretive
  if (/\b(?:whisper\w*|hush\w*|quiet\w*|soft\w*|intimat\w*|secret\w*|gentle|gently|sooth\w*)\b/.test(inner)) {
    emotion = "whisper";
    whisper = true;
    eqMode = "whisper";
    speedMult *= 0.88;
    gain *= 0.76;
    pauseAfterBonus += 0.2;
    exclaimHint = false;
  }

  // 4. Sad / Somber / Melancholic / Heartbroken / Crying / Solemn
  if (/\b(?:sad\w*|cry\w*|weep\w*|sob\w*|melanchol\w*|heartbrok\w*|depress\w*|sorrow\w*|grief|somber|sombre|solemn|grave|tender\w*|reflect\w*|thoughtful\w*|sympath\w*|regret\w*)\b/.test(inner)) {
    if (emotion === "neutral") emotion = "sad";
    if (eqMode === "none") eqMode = "warm";
    speedMult *= 0.87;
    gain *= 0.91;
    pauseAfterBonus += 0.22;
  }

  // 5. Scared / Fearful / Terrified / Nervous / Anxious / Tense / Panic
  if (/\b(?:scar\w*|fear\w*|terrif\w*|anxi\w*|nerv\w*|trembl\w*|tense|suspens\w*|panic\w*|frantic\w*)\b/.test(inner)) {
    if (emotion === "neutral") emotion = "scared";
    speedMult *= /\b(?:panic|frantic|urgent)\w*\b/.test(inner) ? 1.14 : 0.94;
    pauseAfterBonus += 0.18;
  }

  // 6. Mysterious / Eerie / Creepy / Spooky / Dramatic / Curious / Storytelling / Warm
  if (/\b(?:mysteri\w*|eeri\w*|creep\w*|ominous|spook\w*|haunt\w*|dark\w*|dramat\w*|curio\w*|storytell\w*|cautious\w*)\b/.test(inner)) {
    if (emotion === "neutral") emotion = /\b(?:mysteri|eeri|creep|spook|haunt)\w*\b/.test(inner) ? "whisper" : "storytelling";
    speedMult *= 0.91;
    pauseAfterBonus += 0.2;
  } else if (/\b(?:warm\w*|friendl\w*|conversational|confiden\w*)\b/.test(inner)) {
    if (emotion === "neutral") emotion = "warm";
    gain *= 1.03;
  }

  // Explicit pacing modifiers stack cleanly on top of any emotion
  if (/\b(?:slow\w*)\b/.test(inner)) {
    speedMult *= 0.88;
    pauseAfterBonus += 0.18;
  } else if (/\b(?:fast|quick\w*|rapid\w*|hurri\w*|urgent\w*)\b/.test(inner)) {
    speedMult *= 1.12;
  }

  speedMult = Math.max(0.75, Math.min(1.26, +speedMult.toFixed(3)));
  gain = Math.max(0.58, Math.min(1.24, +gain.toFixed(3)));
  pauseAfterBonus = Math.min(0.45, +pauseAfterBonus.toFixed(2));

  return {
    pauseSec,
    style: { emotion, speedMult, gain, whisper, eqMode, exclaimHint, pauseAfterBonus }
  };
}

/**
 * Applies acoustic delivery shaping matched to the active emotion directive:
 * - "whisper": close-mic 220 Hz high-pass filter to thin chest resonance for hushed intimacy
 * - "bright" (excited/happy): subtle upper-presence air lift so energetic delivery pops cleanly
 * - "intense" (angry/bold): punchy presence emphasis + smooth tanh soft-limiting
 * - "warm" (sad/somber): gentle high-frequency roll-off (~3.2 kHz) for softer, subdued warmth
 */
function applyDeliveryStyleToAudio(pcm, sampleRate, style) {
  if (!pcm || pcm.length === 0 || !style) return pcm;
  const eqMode = style.eqMode || (style.whisper ? "whisper" : "none");
  const gain = typeof style.gain === "number" ? style.gain : 1.0;
  if (eqMode === "none" && Math.abs(gain - 1.0) < 0.01) {
    return pcm;
  }

  const sr = sampleRate || 24000;
  const dt = 1 / sr;
  const out = new Float32Array(pcm.length);

  if (eqMode === "whisper") {
    const rc = 1 / (2 * Math.PI * 220);
    const alpha = rc / (rc + dt);
    let prevIn = 0;
    let prevOut = 0;
    for (let i = 0; i < pcm.length; i++) {
      const x = pcm[i];
      const hp = alpha * (prevOut + x - prevIn);
      prevIn = x;
      prevOut = hp;
      const shaped = (hp * 0.72 + x * 0.28) * gain;
      out[i] = Math.max(-0.98, Math.min(0.98, shaped));
    }
    return out;
  }

  if (eqMode === "bright" || eqMode === "intense") {
    // 1st-order high-shelf presence lift (~2.4 kHz for excited sparkle, ~1.8 kHz for intense punch)
    const cutoffHz = eqMode === "intense" ? 1800 : 2400;
    const boost = eqMode === "intense" ? 0.34 : 0.26;
    const rc = 1 / (2 * Math.PI * cutoffHz);
    const alpha = rc / (rc + dt);
    let prevIn = 0;
    let prevHp = 0;
    for (let i = 0; i < pcm.length; i++) {
      const x = pcm[i];
      const hp = alpha * (prevHp + x - prevIn);
      prevIn = x;
      prevHp = hp;
      let v = (x + hp * boost) * gain;
      if (Math.abs(v) > 0.85) {
        v = Math.sign(v) * (0.85 + 0.13 * Math.tanh((Math.abs(v) - 0.85) / 0.13));
      }
      out[i] = Math.max(-0.98, Math.min(0.98, v));
    }
    return out;
  }

  if (eqMode === "warm") {
    // Gentle 1st-order low-pass softening (~3.2 kHz) for warm, subdued sad/melancholic delivery
    const rc = 1 / (2 * Math.PI * 3200);
    const alpha = dt / (rc + dt);
    let lp = 0;
    for (let i = 0; i < pcm.length; i++) {
      const x = pcm[i];
      lp = lp + alpha * (x - lp);
      const shaped = (lp * 0.65 + x * 0.35) * gain;
      out[i] = Math.max(-0.98, Math.min(0.98, shaped));
    }
    return out;
  }

  for (let i = 0; i < pcm.length; i++) {
    let v = pcm[i] * gain;
    if (Math.abs(v) > 0.85) {
      v = Math.sign(v) * (0.85 + 0.13 * Math.tanh((Math.abs(v) - 0.85) / 0.13));
    }
    out[i] = Math.max(-0.98, Math.min(0.98, v));
  }
  return out;
}

/**
 * Parses text into an array of { text, voice, style, pauseBeforeSec } chunk items, supporting:
 * - Multi-Speaker Dialogue tags like `[Adam]: Hello!` or `Heart: Welcome back!`
 * - Bracketed emotion/pacing stage directions like `[Mysterious, whispering, slow]`, `[Curious, storytelling]`, `[pause]`, `[2s pause]`
 * - Automatic hard-wrapped prose line unwrapping while preserving blank-line paragraph breaks, bullets, and headings.
 */
function buildChunksWithSpeakers(rawText, defaultVoice, maxChars, firstChunkMaxChars) {
  // Convert Markdown links [label](url) first so they are not mistaken for stage-direction brackets
  const preNormalized = String(rawText || "")
    .replace(/\r\n?/g, "\n")
    .replace(/!\[([^\]]*)\]\([^)]+\)/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1");

  // Split first by blank lines (true paragraph boundaries)
  const rawBlocks = preNormalized.split(/\n{2,}/);
  const rawSegments = [];
  let activeVoice = defaultVoice || "af_heart";

  const isBulletOrListLine = (s) => /^(?:[-*+•▪▸►◦‣⁃]|\d+[.)])\s+/.test(s);
  const isAllCapsHeading = (s) => s.length >= 4 && s.length <= 90 && /[A-Z]/.test(s) && s === s.toUpperCase();
  const endsSentence = (s) => /[.!?।。！？؟۔:]["'”’»)\]}]*$/.test(s);
  const isHorizontalRule = (s) => /^\s*(?:[-*_~=+]{3,})\s*$/.test(s);

  for (const block of rawBlocks) {
    const rawLines = block.split("\n").map(l => l.trim()).filter(Boolean);
    if (rawLines.length === 0) continue;
    if (rawLines.every(isHorizontalRule)) {
      rawSegments.push({ text: "[short pause]", voice: activeVoice, isBlockEnd: true });
      continue;
    }

    let currentPara = "";
    for (let i = 0; i < rawLines.length; i++) {
      let line = rawLines[i];
      if (isHorizontalRule(line)) {
        if (currentPara) {
          rawSegments.push({ text: currentPara, voice: activeVoice, isBlockEnd: true });
          currentPara = "";
        }
        rawSegments.push({ text: "[short pause]", voice: activeVoice, isBlockEnd: true });
        continue;
      }
      let switchedSpeaker = false;

      // Match "[Speaker]: text" or "Speaker: text" at start of line
      const tagMatch = line.match(/^(?:\[([A-Za-z0-9_ -]{2,20})\]|([A-Za-z0-9_]{2,15}))\s*:\s+(.+)$/);
      if (tagMatch) {
        const rawSpeaker = (tagMatch[1] || tagMatch[2] || "").trim().toLowerCase();
        if (SPEAKER_NAME_TO_VOICE[rawSpeaker]) {
          if (currentPara) {
            rawSegments.push({ text: currentPara, voice: activeVoice, isBlockEnd: true });
            currentPara = "";
          }
          activeVoice = SPEAKER_NAME_TO_VOICE[rawSpeaker];
          line = tagMatch[3].trim();
          switchedSpeaker = true;
        }
      }

      if (!currentPara) {
        currentPara = line;
      } else {
        // Decide whether this single \n is a hard-wrapped prose line (join with space)
        // or an intentional line break (bullet, heading, short title/byline, bracketed direction, or speaker switch)
        const prevLine = rawLines[i - 1] || "";
        const startsWithBracket = /^\[[^\]]{1,80}\]/.test(line);
        const shouldBreak =
          switchedSpeaker ||
          startsWithBracket ||
          isBulletOrListLine(line) ||
          isBulletOrListLine(prevLine) ||
          isAllCapsHeading(line) ||
          isAllCapsHeading(prevLine) ||
          (prevLine.length < 42 && !endsSentence(prevLine) && /^[A-Z]/.test(line) && !/^[a-z]/.test(line));

        if (shouldBreak) {
          rawSegments.push({ text: currentPara, voice: activeVoice, isBlockEnd: true });
          currentPara = line;
        } else {
          // Repair end-of-line hyphenation (e.g. "con-\nciliation" -> "conciliation") or join with space
          if (/[A-Za-z]-$/.test(currentPara) && /^[a-z]/.test(line)) {
            currentPara = currentPara.slice(0, -1) + line;
          } else {
            currentPara += " " + line;
          }
        }
      }
    }
    if (currentPara) {
      rawSegments.push({ text: currentPara, voice: activeVoice, isBlockEnd: true });
    }
  }

  // Split segments on inline/leading bracketed emotion & pause directives ([Mysterious, whispering, slow], [pause], etc.)
  const styledSegments = [];
  let activeStyle = { ...DEFAULT_DELIVERY_STYLE };
  let pendingPauseSec = 0;

  for (const seg of rawSegments) {
    const parts = seg.text.split(/(\[[^\]]{1,80}\])/g);
    const segStartLen = styledSegments.length;
    for (const part of parts) {
      if (!part) continue;
      const bracketMatch = part.match(/^\[([^\]]{1,80})\]$/);
      if (bracketMatch) {
        const inner = bracketMatch[1].trim();
        // Skip numeric citations like [1] without altering delivery style
        if (/^\d+$/.test(inner)) continue;
        const parsed = parseEmotionDirective(inner);
        if (parsed) {
          if (parsed.pauseSec > 0) {
            pendingPauseSec = Math.min(4.0, +(pendingPauseSec + parsed.pauseSec).toFixed(2));
          }
          if (parsed.style) {
            activeStyle = parsed.style;
          }
        }
      } else {
        // Strip leading colon left behind if user wrote "[Mysterious]: text"
        const cleanPart = part.replace(/^\s*:\s+/, "").trim();
        if (!cleanPart) continue;
        // If only punctuation remains after stripping an inline tag/citation (e.g. "[1].") in the SAME paragraph, attach it to previous segment;
        // otherwise drop standalone punctuation-only blocks so Kokoro never hallucinates on lone quotes/dots.
        if (/^[.,!?;:—…'"“”‘’«»()[\]{}]+$/.test(cleanPart)) {
          if (styledSegments.length > segStartLen) {
            styledSegments[styledSegments.length - 1].text += cleanPart;
          }
          continue;
        }
        styledSegments.push({
          text: cleanPart,
          voice: seg.voice,
          style: { ...activeStyle },
          pauseBeforeSec: pendingPauseSec,
          isBlockEnd: false
        });
        pendingPauseSec = 0;
      }
    }
    if (seg.isBlockEnd && styledSegments.length > segStartLen) {
      styledSegments[styledSegments.length - 1].isBlockEnd = true;
    }
  }

  const chunkItems = [];
  for (const seg of styledSegments) {
    const firstLim = chunkItems.length === 0 ? firstChunkMaxChars : maxChars;
    const subChunks = chunkText(seg.text, maxChars, firstLim);
    for (let s = 0; s < subChunks.length; s++) {
      chunkItems.push({
        text: subChunks[s],
        voice: seg.voice,
        style: seg.style,
        pauseBeforeSec: s === 0 ? seg.pauseBeforeSec : 0,
        isBlockEnd: seg.isBlockEnd && s === subChunks.length - 1
      });
    }
  }
  return chunkItems;
}

/**
 * Returns true if a string contains at least one speakable letter or digit in any script.
 * Prevents punctuation-only chunks (like `"` or `.`) from ever reaching Kokoro/Piper and causing hallucinations.
 */
function hasSpeakableContent(str) {
  if (!str) return false;
  return /[\p{L}\p{N}]/u.test(str);
}

/**
 * Losslessly splits a paragraph into sentences.
 * Unlike `.match(...)`, this scans sentence boundaries and slices the original string so it is
 * mathematically impossible to drop text containing periods inside quotes (`"Children."`),
 * URLs (`puretts.com`), decimals (`2.0`), or abbreviations (`Dr. Smith`, `1. Open`).
 */
function splitIntoSentences(para) {
  const sentences = [];
  const boundaryRe = /(?:[.!?؟۔]+["'”’»)\]}]*(?=\s+|$)|[।。！？]+["'”’»)」』】\]]*(?=\s*|$))/g;
  const nonBreakAbbrevRe = /(?:^|\s)(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|Inc|Ltd|Co|Fig|No|Vol|Dept|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|e\.g|i\.e|\d{1,3})\.$/i;

  let lastIdx = 0;
  let match;
  while ((match = boundaryRe.exec(para)) !== null) {
    const endIdx = match.index + match[0].length;
    const candidate = para.slice(lastIdx, endIdx).trim();
    if (endIdx < para.length && nonBreakAbbrevRe.test(candidate)) {
      continue;
    }
    // Keep dotted acronyms like "U.S.A." together when followed by a lowercase word
    if (endIdx < para.length && /(?:^|\s)(?:[A-Za-z]\.){2,}$/.test(candidate)) {
      const rest = para.slice(endIdx).trimStart();
      if (/^[a-z]/.test(rest)) {
        continue;
      }
    }
    if (candidate) {
      sentences.push(candidate);
    }
    lastIdx = endIdx;
    while (lastIdx < para.length && /\s/.test(para[lastIdx])) {
      lastIdx++;
    }
    boundaryRe.lastIndex = lastIdx;
  }

  if (lastIdx < para.length) {
    const tail = para.slice(lastIdx).trim();
    if (tail) sentences.push(tail);
  }
  return sentences.length > 0 ? sentences : [para];
}

/**
 * Losslessly splits a long sentence into natural clauses on commas/semicolons/colons/em-dashes,
 * preserving numbers like `1,000`, times like `10:30`, and quoted clauses like `"Save,"`.
 */
function splitIntoClauses(sentence) {
  const clauses = [];
  const boundaryRe = /(?:[,;:—]+["'”’»)\]}]*(?=\s+|$)|[、，；：،؛]+["'”’»)」』】\]]*(?=\s*|$))/g;

  let lastIdx = 0;
  let match;
  while ((match = boundaryRe.exec(sentence)) !== null) {
    const endIdx = match.index + match[0].length;
    const candidate = sentence.slice(lastIdx, endIdx).trim();
    if (candidate) {
      clauses.push(candidate);
    }
    lastIdx = endIdx;
    while (lastIdx < sentence.length && /\s/.test(sentence[lastIdx])) {
      lastIdx++;
    }
    boundaryRe.lastIndex = lastIdx;
  }

  if (lastIdx < sentence.length) {
    const tail = sentence.slice(lastIdx).trim();
    if (tail) clauses.push(tail);
  }
  return clauses.length > 0 ? clauses : [sentence];
}

/**
 * Splits text into natural sentence/clause chunks under maxChars to prevent model truncation.
 * Supports a smaller firstChunkMaxChars for Chunk 0 so real-time audio streaming starts playing
 * up to 3x-4x faster while subsequent chunks synthesize in the background.
 */
function chunkText(text, maxChars = 240, firstChunkMaxChars = maxChars) {
  const cleanedText = sanitizeTextForSpeech(text);
  const rawParagraphs = cleanedText.split(/\n+/).map(p => p.trim()).filter(Boolean);
  const chunks = [];

  function splitByWords(str, limit) {
    const words = str.trim().split(/\s+/);
    const parts = [];
    let cur = "";
    for (const w of words) {
      if (cur && (cur + " " + w).length <= limit) {
        cur += " " + w;
      } else if (!cur) {
        cur = w;
      } else {
        parts.push(cur);
        cur = w;
      }
    }
    if (cur) parts.push(cur);
    return parts;
  }

  for (const para of rawParagraphs) {
    const sentences = splitIntoSentences(para);
    let current = "";

    for (let sentence of sentences) {
      sentence = sentence.trim();
      if (!sentence) continue;

      const activeLimit = chunks.length === 0 ? firstChunkMaxChars : maxChars;

      // Prevent flushing a tiny 1-2 word greeting/heading (e.g. "Olá!", "Hello!") as a lonely Chunk 0
      if (chunks.length === 0 && current && current.length < 35) {
        const combinedFirst = (current + " " + sentence).trim();
        const expandedFirstLimit = Math.max(firstChunkMaxChars, 145);
        if (combinedFirst.length <= expandedFirstLimit) {
          current = combinedFirst;
          continue;
        } else {
          // Carry the short opener into clause splitting so Chunk 0 is a natural opening phrase
          sentence = combinedFirst;
          current = "";
        }
      }

      if (current && (current + " " + sentence).trim().length <= activeLimit) {
        current = current + " " + sentence;
      } else if (!current && sentence.length <= activeLimit) {
        current = sentence;
      } else {
        if (current) {
          chunks.push(current);
          current = "";
        }
        const limitAfterPush = chunks.length === 0 ? firstChunkMaxChars : maxChars;
        if (sentence.length > limitAfterPush) {
          const clauses = splitIntoClauses(sentence);
          let sub = "";
          for (let clause of clauses) {
            clause = clause.trim();
            if (!clause) continue;
            const subLimit = chunks.length === 0 ? firstChunkMaxChars : maxChars;
            if (chunks.length === 0 && sub && sub.length < 35 && (sub + " " + clause).trim().length <= Math.max(subLimit, 145)) {
              sub = sub + " " + clause;
            } else if (sub && (sub + " " + clause).trim().length <= subLimit) {
              sub = sub + " " + clause;
            } else if (!sub && clause.length <= subLimit) {
              sub = clause;
            } else {
              if (sub) {
                chunks.push(sub);
                sub = "";
              }
              const nextLimit = chunks.length === 0 ? firstChunkMaxChars : maxChars;
              if (clause.length > nextLimit) {
                const wordParts = splitByWords(clause, nextLimit);
                for (let wp = 0; wp < wordParts.length - 1; wp++) {
                  chunks.push(wordParts[wp]);
                }
                sub = wordParts[wordParts.length - 1] || "";
              } else {
                sub = clause;
              }
            }
          }
          if (sub) {
            chunks.push(sub);
          }
          current = "";
        } else {
          current = sentence;
        }
      }
    }
    if (current) chunks.push(current);
  }

  const finalChunks = chunks.filter(c => hasSpeakableContent(c));
  // Final guard: never leave an ultra-short (<30 char) first chunk stranded when chunk 1 fits cleanly
  if (finalChunks.length >= 2 && finalChunks[0].length < 30 && (finalChunks[0].length + 1 + finalChunks[1].length) <= Math.max(maxChars, 160)) {
    finalChunks[0] = finalChunks[0] + " " + finalChunks[1];
    finalChunks.splice(1, 1);
  }
  return finalChunks;
}

/**
 * Creates standard 16-bit PCM WAV Blob from raw Float32Array samples.
 */
function createWavBlob(float32Array, sampleRate = 24000) {
  const buffer = new ArrayBuffer(44 + float32Array.length * 2);
  const view = new DataView(buffer);

  function writeString(offset, string) {
    for (let i = 0; i < string.length; i++) {
      view.setUint8(offset + i, string.charCodeAt(i));
    }
  }

  writeString(0, "RIFF");
  view.setUint32(4, 36 + float32Array.length * 2, true);
  writeString(8, "WAVE");

  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);

  writeString(36, "data");
  view.setUint32(40, float32Array.length * 2, true);

  let offset = 44;
  for (let i = 0; i < float32Array.length; i++, offset += 2) {
    let s = Math.max(-1, Math.min(1, float32Array[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }

  return new Blob([buffer], { type: "audio/wav" });
}

/**
 * Formats seconds (e.g. 12.345) into SRT timestamp format "HH:MM:SS,mmm".
 */
function formatSrtTimestamp(sec) {
  const totalMs = Math.max(0, Math.round(sec * 1000));
  const hours = Math.floor(totalMs / 3600000);
  const minutes = Math.floor((totalMs % 3600000) / 60000);
  const seconds = Math.floor((totalMs % 60000) / 1000);
  const millis = totalMs % 1000;
  const pad2 = (n) => String(n).padStart(2, "0");
  const pad3 = (n) => String(n).padStart(3, "0");
  return `${pad2(hours)}:${pad2(minutes)}:${pad2(seconds)},${pad3(millis)}`;
}

let currentJobId = null;
let cancelRequested = false;

self.onmessage = async (e) => {
  const { type, text, voice, blendVoice, blendWeight, dtype, speed, id } = e.data;

  if (type === "cancel") {
    cancelRequested = true;
    return;
  }

  if (type === "preload") {
    try {
      if (isPiperVoiceId(voice)) {
        const piper = await getPiperEngine();
        await piper.preloadPiperVoice(voice, (prog) => {
          if (prog.status === "ready") {
            self.postMessage({ status: "device_ready", device: "piper-onnx", dtype: "native" });
          } else {
            self.postMessage({
              status: "progress",
              id,
              data: { percent: prog.percent ?? 0, message: prog.message || "Loading native voice..." }
            });
          }
        });
        self.postMessage({ status: "ready", id, engine: "piper-onnx" });
      } else {
        await getOrInitTTS(dtype || "wasm");
        self.postMessage({ status: "ready", id, engine: currentDevice || "wasm" });
      }
    } catch (err) {
      self.postMessage({ status: "error", id, message: err.message || String(err) });
    }
    return;
  }

  if (type === "generate") {
    currentJobId = id;
    cancelRequested = false;

    try {
      const startTime = performance.now();
      const speedValue = speed ? Math.max(0.5, Math.min(2.0, parseFloat(speed))) : 1.0;
      const selectedVoice = voice || "af_heart";
      const requestedDtype = dtype || "wasm";

      // Preliminary chunking using engine-aware limits:
      // - Native Piper VITS ONNX: 110-char first chunk for fast streaming start, then 280 chars
      // - Mobile WebGPU Kokoro: 130 chars keeps transient GPU activation tensors small
      // - Desktop WebGPU Kokoro: 300 chars keeps long sentences unbroken under Kokoro's 510-token cap
      // - WASM CPU Kokoro: 90-char first chunk, then 340 chars
      const primaryIsPiper = isPiperVoiceId(selectedVoice);
      const isMobileGpuReq = requestedDtype === "webgpu-mobile";
      const isWebGpuReq = requestedDtype === "webgpu" || isMobileGpuReq;
      const targetMaxChars = primaryIsPiper ? 280 : (isMobileGpuReq ? 130 : (isWebGpuReq ? 300 : 340));
      const firstChunkMaxChars = primaryIsPiper ? 110 : (isWebGpuReq ? (isMobileGpuReq ? 90 : 140) : 90);
      const chunkItems = buildChunksWithSpeakers(text, selectedVoice, targetMaxChars, firstChunkMaxChars);
      if (chunkItems.length === 0) {
        throw new Error("Please enter text to synthesize.");
      }

      const needsPiper = chunkItems.some((c) => isPiperVoiceId(c.voice));
      const needsKokoro = chunkItems.some((c) => !isPiperVoiceId(c.voice));

      let tts = null;
      let piper = null;

      if (needsPiper) {
        piper = await getPiperEngine();
        const firstPiperVoice = chunkItems.find((c) => isPiperVoiceId(c.voice))?.voice || selectedVoice;
        await piper.preloadPiperVoice(firstPiperVoice, (prog) => {
          if (prog.status === "ready") {
            self.postMessage({ status: "device_ready", device: "piper-onnx", dtype: "native" });
          } else {
            self.postMessage({
              status: "progress",
              id,
              data: { percent: prog.percent ?? 0, message: prog.message || "Downloading native neural voice..." }
            });
          }
        });
        self.postMessage({ status: "device_ready", device: "piper-onnx", dtype: "native" });
      }

      if (needsKokoro) {
        tts = await getOrInitTTS(requestedDtype);
      }

      const isMobileGpu = currentDevice === "webgpu" && requestedDtype === "webgpu-mobile";

      // Only add initial VRAM breather when using WebGPU Kokoro
      if (needsKokoro && currentDevice === "webgpu") {
        await new Promise((resolve) => setTimeout(resolve, isMobileGpu ? 60 : 25));
      }

      const audioSegments = [];
      const srtEntries = [];
      let cumulativeSamples = 0;
      let sampleRate = null;

      for (let i = 0; i < chunkItems.length; i++) {
        // Check if user requested cancellation
        if (cancelRequested || currentJobId !== id) {
          if (audioSegments.length > 0) {
            const activeRate = sampleRate || 24000;
            const totalSamples = audioSegments.reduce((acc, seg) => acc + seg.length, 0);
            const combinedBuffer = new Float32Array(totalSamples);
            let offset = 0;
            for (const seg of audioSegments) {
              combinedBuffer.set(seg, offset);
              offset += seg.length;
            }
            const partialBlob = createWavBlob(combinedBuffer, activeRate);
            const partialDuration = (totalSamples / activeRate).toFixed(1);
            self.postMessage({
              status: "cancelled",
              id,
              partialBlob,
              partialDuration,
              chunksProcessed: i,
              totalChunks: chunkItems.length,
              message: `Synthesis stopped. Preserved ${partialDuration}s audio (${i}/${chunkItems.length} parts).`
            });
          } else {
            self.postMessage({
              status: "cancelled",
              id,
              message: "Synthesis cancelled."
            });
          }
          return;
        }

        const chunk = chunkItems[i].text;
        if (!hasSpeakableContent(chunk)) {
          continue;
        }
        const chunkVoice = chunkItems[i].voice || selectedVoice;
        const chunkStyle = chunkItems[i].style || DEFAULT_DELIVERY_STYLE;
        const pauseBeforeSec = chunkItems[i].pauseBeforeSec || 0;
        const isBlockEnd = Boolean(chunkItems[i].isBlockEnd);
        const chunkSpeedValue = Math.max(0.5, Math.min(2.0, +(speedValue * (chunkStyle.speedMult || 1.0)).toFixed(3)));
        const progressPct = Math.round(((i + 1) / chunkItems.length) * 100);

        // Calculate dynamic estimated remaining time based on observed speed
        let estRemainingMsg = "";
        if (i > 0) {
          const avgChunkTime = (performance.now() - startTime) / i;
          const remainingChunks = chunkItems.length - i;
          const estSec = Math.max(1, Math.round((avgChunkTime * remainingChunks) / 1000));
          estRemainingMsg = ` (~${estSec}s remaining)`;
        }

        self.postMessage({
          status: "synthesizing",
          id,
          current: i + 1,
          total: chunkItems.length,
          percent: progressPct,
          message: `Synthesizing part ${i + 1} of ${chunkItems.length}${estRemainingMsg}...`
        });

        let res;
        if (isPiperVoiceId(chunkVoice)) {
          if (!piper) {
            piper = await getPiperEngine();
          }
          res = await piper.generatePiperChunk(chunk, chunkVoice, chunkSpeedValue, (prog) => {
            if (prog.status === "ready") {
              self.postMessage({ status: "device_ready", device: "piper-onnx", dtype: "native" });
            } else {
              self.postMessage({
                status: "progress",
                id,
                data: { percent: prog.percent ?? 0, message: prog.message || "Downloading native neural voice..." }
              });
            }
          });
        } else {
          if (!tts) {
            tts = await getOrInitTTS(requestedDtype);
          }
          try {
            res = await generateChunkWithVoiceOrBlend(
              tts,
              chunk,
              chunkVoice,
              chunkSpeedValue,
              blendVoice,
              blendWeight,
              chunkStyle
            );
          } catch (chunkErr) {
            // If WebGPU fails during shader execution, automatically fall back to fast WASM q8
            if (currentDevice === "webgpu") {
              console.warn("WebGPU inference failed, switching to WASM Fast Mode:", chunkErr);
              ttsInstance = null;
              currentDtype = null;
              tts = await getOrInitTTS("wasm");
              res = await generateChunkWithVoiceOrBlend(
                tts,
                chunk,
                chunkVoice,
                chunkSpeedValue,
                blendVoice,
                blendWeight,
                chunkStyle
              );
            } else {
              throw chunkErr;
            }
          }
        }

        const chunkRate = res.sampling_rate || 24000;
        if (sampleRate === null) {
          sampleRate = chunkRate;
        }

        let chunkAudio = res.audio;
        if (chunkAudio && chunkAudio.length > 0 && chunkRate !== sampleRate) {
          chunkAudio = resampleFloat32(chunkAudio, chunkRate, sampleRate);
        }

        if (chunkAudio && chunkAudio.length > 0) {
          // Trim excess leading/trailing dead air baked into chunk edges so adjacent chunks flow naturally
          let trimmedAudio = chunkAudio;
          const silenceThresh = 0.0025;
          let firstVoiceIdx = 0;
          while (firstVoiceIdx < trimmedAudio.length && Math.abs(trimmedAudio[firstVoiceIdx]) < silenceThresh) {
            firstVoiceIdx++;
          }
          let lastVoiceIdx = trimmedAudio.length - 1;
          while (lastVoiceIdx > firstVoiceIdx && Math.abs(trimmedAudio[lastVoiceIdx]) < silenceThresh) {
            lastVoiceIdx--;
          }
          if (lastVoiceIdx > firstVoiceIdx) {
            const leadPad = Math.round(sampleRate * 0.03);
            const tailPad = Math.round(sampleRate * 0.055);
            const sliceStart = Math.max(0, firstVoiceIdx - leadPad);
            const sliceEnd = Math.min(trimmedAudio.length, lastVoiceIdx + tailPad);
            trimmedAudio = trimmedAudio.slice(sliceStart, sliceEnd);
          }

          // Apply bracketed emotion/delivery shaping (whisper high-pass EQ & dynamic gain)
          trimmedAudio = applyDeliveryStyleToAudio(trimmedAudio, sampleRate, chunkStyle);

          // Prepend explicit [pause] / [long pause] / [2s pause] silence before this chunk if requested
          if (pauseBeforeSec > 0 && audioSegments.length > 0) {
            const prePauseSamples = new Float32Array(Math.round(sampleRate * pauseBeforeSec));
            audioSegments.push(prePauseSamples);
            cumulativeSamples += prePauseSamples.length;
          }

          const segStartSec = cumulativeSamples / sampleRate;
          const segEndSec = (cumulativeSamples + trimmedAudio.length) / sampleRate;
          srtEntries.push(
            `${srtEntries.length + 1}\n${formatSrtTimestamp(segStartSec)} --> ${formatSrtTimestamp(segEndSec)}\n${chunk}\n`
          );
          cumulativeSamples += trimmedAudio.length;
          audioSegments.push(trimmedAudio);

          // Dispatch individual chunk immediately for real-time progressive streaming
          const chunkBlob = createWavBlob(trimmedAudio, sampleRate);
          const chunkDuration = (trimmedAudio.length / sampleRate).toFixed(1);
          self.postMessage({
            status: "chunk_ready",
            id,
            chunkIndex: i,
            totalChunks: chunkItems.length,
            chunkBlob,
            chunkDuration,
            percent: progressPct
          });

          // Context-aware breath pause + dramatic style pause bonus
          if (i < chunkItems.length - 1) {
            const trimmedChunkText = chunk.trim();
            let pauseSec = 0;
            if (/[.!?।。！？؟۔]["'”’»)\]}]*$/.test(trimmedChunkText)) {
              pauseSec = (isBlockEnd ? 0.24 : 0.16) + (chunkStyle.pauseAfterBonus || 0);
            } else if (/[,;:—…،؛、，；：]["'”’»)\]}]*$/.test(trimmedChunkText)) {
              pauseSec = 0.065 + (chunkStyle.pauseAfterBonus ? chunkStyle.pauseAfterBonus * 0.4 : 0);
            } else if (isBlockEnd) {
              // Natural beat after unpunctuated headings/step titles (e.g. "How to Add Child Customers in Flexpoint")
              pauseSec = 0.22 + (chunkStyle.pauseAfterBonus || 0);
            }
            if (pauseSec > 0) {
              const pauseSamples = new Float32Array(Math.round(sampleRate * pauseSec));
              audioSegments.push(pauseSamples);
              cumulativeSamples += pauseSamples.length;
            }
          }
        }

        // Cooperative GPU & CPU yield between chunks:
        if (i < chunkItems.length - 1) {
          const yieldMs = needsKokoro && isMobileGpu ? 140 : (needsKokoro && currentDevice === "webgpu" ? 70 : 5);
          await new Promise((resolve) => setTimeout(resolve, yieldMs));
        }
      }

      const finalRate = sampleRate || 24000;
      const totalSamples = audioSegments.reduce((acc, seg) => acc + seg.length, 0);
      if (audioSegments.length === 0 || totalSamples === 0) {
        throw new Error("Neural synthesis produced empty audio. Please check your text or try CPU Safe Mode.");
      }
      const combinedBuffer = new Float32Array(totalSamples);
      let offset = 0;
      for (const seg of audioSegments) {
        combinedBuffer.set(seg, offset);
        offset += seg.length;
      }

      const totalDurationSec = (totalSamples / finalRate).toFixed(1);
      const elapsed = ((performance.now() - startTime) / 1000).toFixed(2);
      const blob = createWavBlob(combinedBuffer, finalRate);
      const srtContent = srtEntries.join("\n");

      self.postMessage({
        status: "complete",
        id,
        blob,
        srtContent,
        elapsed,
        totalDuration: totalDurationSec,
        chunksProcessed: chunkItems.length,
        engine: needsPiper && !needsKokoro ? "piper-onnx" : (currentDevice || "wasm"),
        message: `Generated ${totalDurationSec}s of audio in ${elapsed}s`
      });
    } catch (err) {
      console.error("Worker TTS error:", err);
      self.postMessage({
        status: "error",
        id,
        message: err.message || String(err)
      });
    }
  }
};
