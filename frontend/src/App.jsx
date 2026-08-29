import { useCallback, useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import "./App.css";
import {
  createRecognizer,
  recognitionSupported,
  speakText,
  stopSpeaking,
} from "./voice";

const CORPORA = {
  mahabharata: {
    id: "mahabharata",
    hidden: true,
    tab: "Mahabharata",
    kicker: "Mahabharata RAG",
    title: "Ask the epic",
    subtitle: "Grounded answers from Sadhguru’s Mahabharat articles — retrieved locally, spoken in a mentor’s voice.",
    storageKey: "mahabharata-chat-memory",
    placeholder: "Ask a question about the Mahabharata…",
    emptyTitle: "Begin wherever you are",
    emptyBody: "Type a question, tap the mic, or turn on Voice chat to talk back and forth.",
    starters: [
      "Who is Sahadeva, and why did Krishna ask him to answer only with questions?",
      "What happened when Tara eloped with Chandra?",
      "I feel lost after leaving a role that defined me. What does the Mahabharata say about that?",
    ],
  },
    gita: {
    id: "gita",
    tab: "Bhagavad Gita",
    kicker: "Bhagavad Gita",
    title: "Sit with Krishna",
    subtitle: "Bring what you are actually facing. A verse will come if it fits, then what it means for you.",
    storageKey: "gita-chat-memory",
    placeholder: "What are you facing? Duty, fear, grief, restlessness…",
    emptyTitle: "Stand on the field with Arjuna",
    emptyBody: "Speak as you would to someone who knows you. No need to be formal.",
    starters: [
      "I freeze when I have to act, even though I know what is right. What does Krishna say?",
      "Work consumes me and I cannot rest. How does the Gita speak to action without clinging?",
      "I feel an inner war I cannot name. What does Arjuna's battlefield have to do with that?",
    ],
  },
};

const MEMORY_TURNS = 12;

function loadMessages(storageKey) {
  try {
    const raw = localStorage.getItem(storageKey);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (message) =>
        message &&
        typeof message.content === "string" &&
        (message.role === "user" || message.role === "bot" || message.role === "error")
    ).map((message) => ({
      ...message,
      sources: Array.isArray(message.sources) ? message.sources : [],
    }));
  } catch {
    return [];
  }
}

function loadThreads() {
  return {
    mahabharata: loadMessages(CORPORA.mahabharata.storageKey),
    gita: loadMessages(CORPORA.gita.storageKey),
  };
}

function toHistory(messages) {
  return messages
    .filter((message) => message.role === "user" || message.role === "bot")
    .slice(-MEMORY_TURNS)
    .map((message) => ({
      role: message.role === "bot" ? "assistant" : "user",
      content: message.content,
    }));
}

function MarkdownBody({ text }) {
  return (
    <div className="md">
      <Markdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ href, children }) => (
            <a href={href} target="_blank" rel="noreferrer noopener">
              {children}
            </a>
          ),
        }}
      >
        {text}
      </Markdown>
    </div>
  );
}

function SourcePassages({ sources }) {
  if (!sources?.length) return null;
  return (
    <details className="sources">
      <summary>Source passages ({sources.length})</summary>
      {sources.map((source) => (
        <section key={source.index} className="source-chunk">
          <p className="source-label">[{source.index}]</p>
          <p>{source.content}</p>
        </section>
      ))}
    </details>
  );
}

function TypingIndicator() {
  return (
    <span className="typing" aria-label="Sage is composing a reply">
      <span />
      <span />
      <span />
    </span>
  );
}

function MicIcon() {
  return (
    <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
      <path
        fill="currentColor"
        d="M12 14a3 3 0 0 0 3-3V6a3 3 0 0 0-6 0v5a3 3 0 0 0 3 3Zm5-3a5 5 0 0 1-10 0H5a7 7 0 0 0 6 6.92V21h2v-3.08A7 7 0 0 0 19 11h-2Z"
      />
    </svg>
  );
}

function SpeakerIcon() {
  return (
    <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
      <path
        fill="currentColor"
        d="M14 3.23v2.06c2.89.86 5 3.54 5 6.71s-2.11 5.85-5 6.71v2.06c4.01-.91 7-4.49 7-8.77s-2.99-7.86-7-8.77ZM3 9v6h4l5 5V4L7 9H3Zm13.5 3c0-1.77-1.02-3.29-2.5-4.03v8.05c1.48-.73 2.5-2.25 2.5-4.02Z"
      />
    </svg>
  );
}

export default function App() {
  const [corpus, setCorpus] = useState("gita");
  const [threads, setThreads] = useState(loadThreads);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [listening, setListening] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [voiceMode, setVoiceMode] = useState(false);
  const [voiceHint, setVoiceHint] = useState("");
  const [indexing, setIndexing] = useState(false);
  const bottomRef = useRef(null);
  const sendRef = useRef(null);
  const recognitionRef = useRef(null);
  const voiceModeRef = useRef(false);
  const loadingRef = useRef(false);
  const skipListenRef = useRef(false);
  const corpusRef = useRef(corpus);
  const messagesRef = useRef(threads.gita);

  const active = CORPORA[corpus];
  const messages = threads[corpus];
  const canListen = recognitionSupported();

  useEffect(() => {
    voiceModeRef.current = voiceMode;
  }, [voiceMode]);

  useEffect(() => {
    loadingRef.current = loading;
  }, [loading]);

  useEffect(() => {
    corpusRef.current = corpus;
    messagesRef.current = threads[corpus];
  }, [corpus, threads]);

  useEffect(() => {
    try {
      localStorage.setItem(active.storageKey, JSON.stringify(messages));
    } catch {
      /* storage can be full or blocked */
    }
  }, [active.storageKey, messages]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading, indexing]);

  useEffect(() => {
    let cancelled = false;
    async function warmupGita() {
      setIndexing(true);
      try {
        const response = await fetch("/warmup", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ corpus: "gita" }),
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) {
          throw new Error(data.detail || "Could not load the Gita index.");
        }
      } catch (err) {
        if (!cancelled) {
          setVoiceHint(err.message || "Could not prepare the Gita.");
        }
      } finally {
        if (!cancelled) setIndexing(false);
      }
    }
    warmupGita();
    return () => {
      cancelled = true;
    };
  }, []);

  const stopListening = useCallback(() => {
    try {
      recognitionRef.current?.stop();
    } catch {
      /* already stopped */
    }
    setListening(false);
  }, []);

  const startListening = useCallback(() => {
    if (!canListen || loadingRef.current) return;
    stopSpeaking();
    setSpeaking(false);
    setVoiceHint("");

    if (!recognitionRef.current) {
      recognitionRef.current = createRecognizer({
        lang: "en-IN",
        onStart: () => setListening(true),
        onEnd: () => setListening(false),
        onInterim: (text) => setInput(text),
        onFinal: (text) => {
          setInput(text);
          sendRef.current?.(text, { fromVoice: true });
        },
        onError: (error) => {
          setListening(false);
          if (error === "not-allowed" || error === "service-not-allowed" || error === "not-allowed") {
            setVoiceHint("Microphone permission was denied. Allow it in the browser and try again.");
          } else if (error !== "no-speech") {
            setVoiceHint("Could not hear that clearly. Tap the mic and try again.");
          }
        },
      });
    }

    try {
      recognitionRef.current.start();
    } catch {
      /* start() throws if already started */
    }
  }, [canListen]);

  const speakAnswer = useCallback(
    (text) => {
      if (!text) return;
      stopListening();
      speakText(text, {
        onStart: () => setSpeaking(true),
        onEnd: () => {
          setSpeaking(false);
          if (voiceModeRef.current && !loadingRef.current && !skipListenRef.current) {
            window.setTimeout(() => startListening(), 350);
          }
        },
      });
    },
    [startListening, stopListening]
  );

  const send = useCallback(
    async (question, { fromVoice = false } = {}) => {
      const text = question.trim();
      if (!text || loadingRef.current) return;

      stopListening();
      setInput("");
      const history = toHistory(messagesRef.current);
      const corpusId = corpusRef.current;
      setThreads((prev) => ({
        ...prev,
        [corpusId]: [...prev[corpusId], { role: "user", content: text }],
      }));
      setLoading(true);

      try {
        const response = await fetch("/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: text, history, corpus: corpusId }),
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) {
          throw new Error(data.detail || "The sage could not answer just now.");
        }
        setThreads((prev) => ({
          ...prev,
          [corpusId]: [
            ...prev[corpusId],
            { role: "bot", content: data.answer, sources: data.sources || [] },
          ],
        }));
        if (fromVoice || voiceModeRef.current) {
          speakAnswer(data.answer);
        }
      } catch (err) {
        setThreads((prev) => ({
          ...prev,
          [corpusId]: [
            ...prev[corpusId],
            {
              role: "error",
              content:
                err.message ||
                "Could not reach the backend. Make sure FastAPI is running on port 8000.",
            },
          ],
        }));
        if (voiceModeRef.current) {
          window.setTimeout(() => startListening(), 400);
        }
      } finally {
        setLoading(false);
      }
    },
    [speakAnswer, startListening, stopListening]
  );

  sendRef.current = send;

  useEffect(() => {
    return () => {
      skipListenRef.current = true;
      stopListening();
      stopSpeaking();
    };
  }, [stopListening]);

  function toggleVoiceMode() {
    if (!canListen) {
      setVoiceHint(
        "Voice chat needs Chrome or Edge. Firefox and Safari do not support live speech recognition."
      );
      return;
    }
    const next = !voiceMode;
    setVoiceMode(next);
    skipListenRef.current = !next;
    if (next) {
      startListening();
    } else {
      stopListening();
      stopSpeaking();
      setSpeaking(false);
    }
  }

  function startNewConversation() {
    skipListenRef.current = true;
    stopListening();
    stopSpeaking();
    setSpeaking(false);
    setVoiceMode(false);
    setThreads((prev) => ({ ...prev, [corpus]: [] }));
    setInput("");
    setVoiceHint("");
    try {
      localStorage.removeItem(active.storageKey);
    } catch {
      /* ignore */
    }
    skipListenRef.current = false;
  }

  async function switchCorpus(nextId) {
    if (nextId === corpus) return;
    stopListening();
    stopSpeaking();
    setSpeaking(false);
    setVoiceMode(false);
    setInput("");
    setVoiceHint("");
    setCorpus(nextId);
    if (nextId === "gita") {
      setIndexing(true);
      try {
        const response = await fetch("/warmup", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ corpus: "gita" }),
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) {
          throw new Error(data.detail || "Could not load the Gita index.");
        }
      } catch (err) {
        setVoiceHint(err.message || "Could not prepare the Gita.");
      } finally {
        setIndexing(false);
      }
    }
  }

  function onMicClick() {
    if (!canListen) {
      setVoiceHint("Voice chat needs Chrome or Edge.");
      return;
    }
    if (listening) {
      stopListening();
      return;
    }
    startListening();
  }

  function onSubmit(event) {
    event.preventDefault();
    send(input);
  }

  function onKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      send(input);
    }
  }

  return (
    <div className="shell">
      <header className="header">
        <nav className="tabs" aria-label="Corpus">
          {Object.values(CORPORA)
            .filter((item) => !item.hidden)
            .map((item) => (
            <button
              key={item.id}
              type="button"
              className={`tab ${corpus === item.id ? "active" : ""}`}
              onClick={() => switchCorpus(item.id)}
            >
              {item.tab}
            </button>
          ))}
        </nav>
        <div className="header-row">
          <div>
            <p className="kicker">{active.kicker}</p>
            <h1>{active.title}</h1>
          </div>
          <div className="header-actions">
            {messages.length > 0 && (
              <button type="button" className="new-chat" onClick={startNewConversation}>
                New chat
              </button>
            )}
            <button
              type="button"
              className={`voice-toggle ${voiceMode ? "on" : ""} ${listening ? "live" : ""}`}
              onClick={toggleVoiceMode}
              aria-pressed={voiceMode}
            >
              <MicIcon />
              {voiceMode ? (listening ? "Listening…" : speaking ? "Speaking…" : "Voice on") : "Voice chat"}
            </button>
          </div>
        </div>
        <p className="subtitle">{active.subtitle}</p>
        {voiceHint && <p className="voice-hint">{voiceHint}</p>}
      </header>

      <main className="transcript">
        {indexing && (
          <div className="empty">
            <h2>Preparing the Gita</h2>
            <p>
              First visit builds the Gita index. This can take several minutes. Stay on this tab.
            </p>
            <TypingIndicator />
          </div>
        )}
        {messages.length === 0 && !loading && !indexing && (
          <div className="empty">
            <h2>{active.emptyTitle}</h2>
            <p>{active.emptyBody}</p>
            {active.starters.map((prompt) => (
              <p key={prompt}>
                <button type="button" onClick={() => send(prompt)}>
                  {prompt}
                </button>
              </p>
            ))}
          </div>
        )}

        {messages.map((message, index) => (
          <article
            key={`${message.role}-${index}`}
            className={`bubble ${message.role === "user" ? "user" : "bot"} ${
              message.role === "error" ? "error" : ""
            }`}
          >
            <span className="role">
              {message.role === "user" ? "You" : message.role === "error" ? "Error" : "Sage"}
              {message.role === "bot" && (
                <button
                  type="button"
                  className="speak-again"
                  onClick={() => speakAnswer(message.content)}
                  aria-label="Read this reply aloud"
                >
                  <SpeakerIcon />
                  Listen
                </button>
              )}
            </span>
            {message.role === "bot" ? (
              <MarkdownBody text={message.content} />
            ) : (
              <p className="plain">{message.content}</p>
            )}
            {message.role === "bot" && <SourcePassages sources={message.sources} />}
          </article>
        ))}

        {loading && (
          <article className="bubble bot">
            <span className="role">Sage</span>
            <TypingIndicator />
          </article>
        )}
        {listening && !loading && <p className="listening-banner">Listening — speak your question</p>}
        <div ref={bottomRef} />
      </main>

      <form className="composer" onSubmit={onSubmit}>
        <button
          type="button"
          className={`mic ${listening ? "live" : ""}`}
          onClick={onMicClick}
          disabled={loading || indexing}
          aria-label={listening ? "Stop listening" : "Speak your question"}
          title={listening ? "Stop listening" : "Speak"}
        >
          <MicIcon />
        </button>
        <textarea
          value={input}
          onChange={(event) => setInput(event.target.value)}
          onKeyDown={onKeyDown}
          placeholder={listening ? "Listening…" : active.placeholder}
          disabled={loading || indexing}
          rows={2}
        />
        <button type="submit" disabled={loading || indexing || !input.trim()}>
          {indexing ? "Indexing…" : loading ? "…" : "Send"}
        </button>
      </form>
    </div>
  );
}
