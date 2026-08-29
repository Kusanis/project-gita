const SpeechRecognitionAPI =
  typeof window !== "undefined"
    ? window.SpeechRecognition || window.webkitSpeechRecognition
    : null;

let currentAudio = null;

export function recognitionSupported() {
  return Boolean(SpeechRecognitionAPI);
}

export function speechSupported() {
  return true;
}

export function stopSpeaking() {
  window.speechSynthesis?.cancel();
  if (currentAudio) {
    currentAudio.onended = null;
    currentAudio.onerror = null;
    currentAudio.pause();
    currentAudio.src = "";
    currentAudio = null;
  }
}

function pickBrowserVoice() {
  const voices = window.speechSynthesis?.getVoices?.() || [];
  const tests = [
    (v) => /ryan/i.test(v.name) && /en-GB/i.test(v.lang),
    (v) => /ryan/i.test(v.name),
    (v) => /en-GB/i.test(v.lang) && /male|daniel|george|thomas/i.test(v.name),
    (v) => /en-GB/i.test(v.lang),
    (v) => v.lang.startsWith("en"),
  ];
  for (const test of tests) {
    const match = voices.find(test);
    if (match) return match;
  }
  return voices[0] || null;
}

function speakBrowserFallback(text, { onStart, onEnd } = {}) {
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.rate = 0.96;
  utterance.pitch = 0.94;
  const voice = pickBrowserVoice();
  if (voice) {
    utterance.voice = voice;
    utterance.lang = voice.lang;
  } else {
    utterance.lang = "en-GB";
  }
  utterance.onstart = () => onStart?.();
  utterance.onend = () => onEnd?.();
  utterance.onerror = () => onEnd?.();
  window.speechSynthesis.speak(utterance);
}

export async function speakText(text, { onStart, onEnd } = {}) {
  stopSpeaking();
  onStart?.();

  try {
    const response = await fetch("/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (!response.ok) {
      throw new Error("Neural TTS request failed");
    }
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const audio = new Audio(url);
    currentAudio = audio;
    audio.onended = () => {
      URL.revokeObjectURL(url);
      if (currentAudio === audio) currentAudio = null;
      onEnd?.();
    };
    audio.onerror = () => {
      URL.revokeObjectURL(url);
      if (currentAudio === audio) currentAudio = null;
      onEnd?.();
    };
    await audio.play();
  } catch {
    speakBrowserFallback(text, { onStart, onEnd });
  }
}

export function createRecognizer({ onInterim, onFinal, onError, onStart, onEnd, lang = "en-IN" }) {
  if (!SpeechRecognitionAPI) return null;

  const recognition = new SpeechRecognitionAPI();
  recognition.continuous = false;
  recognition.interimResults = true;
  recognition.maxAlternatives = 1;
  recognition.lang = lang;

  recognition.onstart = () => onStart?.();
  recognition.onend = () => onEnd?.();
  recognition.onerror = (event) => {
    if (event.error === "aborted") {
      onEnd?.();
      return;
    }
    onError?.(event.error);
  };
  recognition.onresult = (event) => {
    let interim = "";
    let finalText = "";
    for (let i = event.resultIndex; i < event.results.length; i += 1) {
      const piece = event.results[i][0].transcript;
      if (event.results[i].isFinal) finalText += piece;
      else interim += piece;
    }
    if (interim) onInterim?.(interim.trim());
    if (finalText.trim()) onFinal?.(finalText.trim());
  };

  return recognition;
}
