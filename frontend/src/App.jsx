import { useState, useRef, useEffect, useCallback } from "react"
import axios from "axios"

const BACKEND = import.meta.env.VITE_BACKEND_URL || "http://localhost:8000"

const i18n = {
  en: {
    idle: "Tap to activate",
    waiting: "Waiting for you...",
    listening: "Listening...",
    processing: "Thinking...",
    speaking: "Responding...",
    emergency: "Not a crisis service — Telefonseelsorge: 0800 111 0 111 (free, 24/7)",
    help: "Help",
    research: "Research tool — not a replacement for therapy",
    phase_onboarding: "Welcome",
    phase_assessment: "Assessment",
    phase_intervention: "Intervention",
    phase_reflection: "Reflection",
  },
  de: {
    idle: "Tippen zum Aktivieren",
    waiting: "Warten auf Sie...",
    listening: "Zuhören...",
    processing: "Denken...",
    speaking: "Antworten...",
    emergency: "Kein Notfalldienst — Telefonseelsorge: 0800 111 0 111 (kostenlos, 24/7)",
    help: "Hilfe",
    research: "Forschungswerkzeug — kein Ersatz für Therapie",
    phase_onboarding: "Willkommen",
    phase_assessment: "Einschätzung",
    phase_intervention: "Intervention",
    phase_reflection: "Reflexion",
  }
}

const SILENCE_THRESHOLD = 8
const SPEECH_THRESHOLD = 28
const SILENCE_DURATION = 1800
const MIN_SPEECH_DURATION = 800

export default function App() {
  const [state, setState] = useState("idle")
  const [lang, setLang] = useState("en")
  const [transcript, setTranscript] = useState("")
  const [response, setResponse] = useState("")
  const [phase, setPhase] = useState("assessment")
  const [isCrisis, setIsCrisis] = useState(false)
  const [turnCount, setTurnCount] = useState(0)
  const [active, setActive] = useState(false)

  const mediaRecorderRef = useRef(null)
  const audioChunksRef = useRef([])
  const audioRef = useRef(null)
  const animRef = useRef(null)
  const barsRef = useRef([])
  const audioContextRef = useRef(null)
  const analyserRef = useRef(null)
  const streamRef = useRef(null)
  const silenceTimerRef = useRef(null)
  const speechStartRef = useRef(null)
  const vadActiveRef = useRef(false)
  const stateRef = useRef("idle")
  const sessionIdRef = useRef(null)
  const lastSessionIdRef = useRef(null)
  const turnCountRef = useRef(0)
  const startVADRef = useRef(null)
  // VAD generation counter — each startVAD() call increments this.
  // Any checkAudio loop whose captured generation no longer matches exits,
  // preventing duplicate loops from stacking across turns.
  const vadGenerationRef = useRef(0)

  useEffect(() => { stateRef.current = state }, [state])
  useEffect(() => { turnCountRef.current = turnCount }, [turnCount])

  const t = i18n[lang]

  useEffect(() => {
    const bars = barsRef.current
    cancelAnimationFrame(animRef.current)
    const animate = () => {
      bars.forEach((bar, i) => {
        if (!bar) return
        let h
        if (state === "idle" || state === "waiting") {
          h = 3 + Math.abs(Math.sin(Date.now() / 2000 + i * 0.4)) * 4
        } else if (state === "listening") {
          // Read actual microphone frequency data from the analyser
          if (analyserRef.current) {
            const freqData = new Uint8Array(analyserRef.current.frequencyBinCount)
            analyserRef.current.getByteFrequencyData(freqData)
            // Voice sits in the lower half of the spectrum (0-128 of 256 bins).
            // Map 16 bars evenly across those bins, scale to 3-50px height.
            const binStep = Math.floor(freqData.length / 2 / bars.length)
            const binVal = freqData[i * binStep] || 0
            h = 3 + (binVal / 255) * 47
          } else {
            h = 4 + Math.abs(Math.sin(Date.now() / 180 + i * 0.7)) * 20
          }
        } else if (state === "speaking") {
          h = 4 + Math.abs(Math.sin(Date.now() / 140 + i * 0.5)) * 44 * (0.3 + Math.random() * 0.7)
        } else {
          h = 3
        }
        bar.style.height = h + "px"
      })
      animRef.current = requestAnimationFrame(animate)
    }
    animate()
    return () => cancelAnimationFrame(animRef.current)
  }, [state])

  const stopSession = useCallback(() => {
    vadActiveRef.current = false
    vadGenerationRef.current++           // invalidate any running checkAudio loop
    clearTimeout(silenceTimerRef.current)
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop()
    }
    if (audioContextRef.current) {
      audioContextRef.current.close()
      audioContextRef.current = null
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(t => t.stop())
      streamRef.current = null
    }
    setActive(false)
    setState("idle")
    setTranscript("")
    setResponse("")
    setPhase("assessment")
    setTurnCount(0)
  }, [])

  const sendAudio = useCallback(async (blob) => {
    if (blob.size < 5000) {
      setState("waiting")
      startVADRef.current?.()
      return
    }
    setState("processing")
    try {
      const formData = new FormData()
      formData.append("audio", blob, "recording.webm")
      if (sessionIdRef.current) {
        formData.append("session_id", sessionIdRef.current)
        formData.append("turn_number", String(turnCountRef.current + 1))
      }

      const res = await axios.post(`${BACKEND}/voice-turn`, formData, {
        responseType: "arraybuffer",
        headers: { "Content-Type": "multipart/form-data" }
      })

      if (res.headers["x-empty"] === "true") {
        setState("waiting")
        startVADRef.current?.()
        return
      }

      const detectedLang = res.headers["x-language"] || "en"
      const transcriptText = decodeURIComponent(res.headers["x-transcript"] || "")
      const responseText = decodeURIComponent(res.headers["x-response"] || "")
      const crisis = res.headers["x-crisis"] === "true"
      const serverPhase = res.headers["x-phase"] || "assessment"
      const serverTurn = Number(res.headers["x-turn-number"] || turnCountRef.current + 1)

      setLang(detectedLang === "de" ? "de" : "en")
      setTranscript(transcriptText)
      setResponse(responseText)
      setIsCrisis(crisis)
      setPhase(serverPhase)
      setTurnCount(Number.isFinite(serverTurn) ? serverTurn : turnCountRef.current + 1)

      setState("speaking")
      const audioBlob = new Blob([res.data], { type: "audio/wav" })
      const audioUrl = URL.createObjectURL(audioBlob)
      const audio = new Audio(audioUrl)
      audioRef.current = audio

      const afterAudio = () => {
        URL.revokeObjectURL(audioUrl)
        if (vadActiveRef.current) {
          setState("waiting")
          startVADRef.current?.()   // increments generation — kills any stale loops
        } else {
          setState("idle")
        }
      }

      audio.onended = afterAudio
      audio.onerror = afterAudio

      audio.onloadedmetadata = () => {
        if (audio.duration && isFinite(audio.duration)) {
          setTimeout(() => {
            if (audioRef.current === audio) afterAudio()
          }, (audio.duration + 0.8) * 1000)
        }
      }

      audio.play().catch(() => afterAudio())

    } catch (err) {
      console.error("Pipeline error:", err)
      if (vadActiveRef.current) {
        setState("waiting")
        startVADRef.current?.()
      } else {
        setState("idle")
      }
    }
  }, [])

  const startVAD = useCallback(() => {
    if (!streamRef.current || !audioContextRef.current) return

    // Capture this loop's generation ID. If startVAD() is called again
    // before this loop exits, vadGenerationRef.current will have moved on
    // and every guard below will kill this loop immediately.
    const myGeneration = ++vadGenerationRef.current

    const analyser = analyserRef.current
    const dataArray = new Uint8Array(analyser.frequencyBinCount)
    let speechDetected = false
    let recorder = null

    const checkAudio = () => {
      // Guard: stale loop — a newer startVAD() has been called, exit.
      if (!vadActiveRef.current || vadGenerationRef.current !== myGeneration) return

      if (stateRef.current === "speaking" || stateRef.current === "processing") {
        requestAnimationFrame(checkAudio)
        return
      }

      analyser.getByteFrequencyData(dataArray)
      const rms = Math.sqrt(dataArray.reduce((s, v) => s + v * v, 0) / dataArray.length)

      if (rms > SPEECH_THRESHOLD && !speechDetected) {
        speechDetected = true
        speechStartRef.current = Date.now()
        clearTimeout(silenceTimerRef.current)

        audioChunksRef.current = []
        recorder = new MediaRecorder(streamRef.current)
        recorder.ondataavailable = (e) => {
          if (e.data.size > 0) audioChunksRef.current.push(e.data)
        }
        recorder.onstop = () => {
          // Guard: only act if this is still the active VAD generation
          if (vadGenerationRef.current !== myGeneration) return
          const blob = new Blob(audioChunksRef.current, { type: "audio/webm" })
          const speechDuration = Date.now() - (speechStartRef.current || 0)
          if (speechDuration >= MIN_SPEECH_DURATION) {
            sendAudio(blob)
          } else {
            setState("waiting")
            startVADRef.current?.()
          }
        }
        recorder.start()
        mediaRecorderRef.current = recorder
        setState("listening")
      }

      if (rms < SILENCE_THRESHOLD && speechDetected) {
        if (!silenceTimerRef.current) {
          silenceTimerRef.current = setTimeout(() => {
            speechDetected = false
            silenceTimerRef.current = null
            if (recorder && recorder.state === "recording") {
              recorder.stop()
            }
          }, SILENCE_DURATION)
        }
      }

      if (rms > SPEECH_THRESHOLD && silenceTimerRef.current) {
        clearTimeout(silenceTimerRef.current)
        silenceTimerRef.current = null
      }

      requestAnimationFrame(checkAudio)
    }

    requestAnimationFrame(checkAudio)
  }, [sendAudio])

  useEffect(() => {
    startVADRef.current = startVAD
  }, [startVAD])

  const activateSession = async () => {
    if (active) {
      if (sessionIdRef.current) {
        lastSessionIdRef.current = sessionIdRef.current
        await axios.post(`${BACKEND}/session/${sessionIdRef.current}/end`)
        sessionIdRef.current = null
      }
      stopSession()
      return
    }

    try {
      const res = await axios.post(`${BACKEND}/session/start`)
      sessionIdRef.current = res.data.session_id
      lastSessionIdRef.current = res.data.session_id
      console.log("Session started:", sessionIdRef.current)

      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      streamRef.current = stream

      const audioContext = new AudioContext()
      audioContextRef.current = audioContext

      const analyser = audioContext.createAnalyser()
      analyser.fftSize = 512
      analyserRef.current = analyser

      const source = audioContext.createMediaStreamSource(stream)
      source.connect(analyser)

      vadActiveRef.current = true
      setActive(true)
      setState("waiting")
      setPhase(res.data.phase || "assessment")
      setTurnCount(0)
      setIsCrisis(false)
      startVAD()

    } catch (err) {
      console.error("Activation error:", err)
      alert("Microphone access denied. Please allow mic in browser settings.")
    }
  }

  const orbBorder = {
    idle: "#2a2e36",
    waiting: "#1d9e7566",
    listening: "#1d9e75",
    processing: "#534ab7",
    speaking: "#7f77dd"
  }[state] || "#2a2e36"

  const orbBg = {
    idle: "#1a2030",
    waiting: "#0a1f17",
    listening: "#0a1f17",
    processing: "#0a0a1f",
    speaking: "#110f1e"
  }[state] || "#1a2030"

  const barColor = {
    idle: "#2a2e36",
    waiting: "#1d9e7540",
    listening: "#1d9e75",
    processing: "#534ab7",
    speaking: "#7f77dd"
  }[state] || "#2a2e36"

  const ringOpacity = active ? "40" : "15"

  return (
    <div style={{
      background: "#0d1117", minHeight: "100vh",
      display: "flex", flexDirection: "column",
      fontFamily: "system-ui, sans-serif", color: "#fff", userSelect: "none"
    }}>

      {/* Top bar */}
      <div style={{ padding: "14px 20px", display: "flex", alignItems: "center", justifyContent: "space-between" }}>
        <div style={{ fontSize: 13, color: "#4a4f58", letterSpacing: "0.04em" }}>
          MCT-LLM <span style={{ color: "#1d9e75", marginLeft: 4 }}>Rostock</span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          {active && (
            <div style={{ width: 6, height: 6, borderRadius: "50%", background: "#1d9e75", animation: "blink 2s ease-in-out infinite" }} />
          )}
          <div style={{ fontSize: 11, background: "#161b22", color: "#7f77dd", padding: "3px 12px", borderRadius: 20, border: "1px solid #2a2550" }}>
            {t[`phase_${phase}`]}
          </div>
        </div>
      </div>

      {/* Emergency bar */}
      {isCrisis ? (
        <div style={{ margin: "0 16px", background: "#2a0a0a", border: "1px solid #a32d2d", borderRadius: 10, padding: "12px 16px", display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
          <div style={{ fontSize: 12, color: "#e24b4a", lineHeight: 1.6 }}>
            {lang === "de" ? "Bitte rufen Sie jetzt an: Telefonseelsorge 0800 111 0 111" : "Please call now: Telefonseelsorge 0800 111 0 111"}
          </div>
          <button onClick={() => setIsCrisis(false)} style={{ background: "#a32d2d", color: "#fde", border: "none", borderRadius: 7, padding: "6px 14px", fontSize: 11, fontWeight: 500, cursor: "pointer" }}>
            {t.help}
          </button>
        </div>
      ) : (
        <div style={{ margin: "0 16px", background: "#161b22", border: "1px solid #21262d", borderRadius: 10, padding: "8px 16px", display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
          <div style={{ fontSize: 11, color: "#4a4f58" }}>{t.emergency}</div>
          <button onClick={() => alert("Telefonseelsorge: 0800 111 0 111\nEmergency: 112")} style={{ background: "transparent", color: "#e24b4a", border: "1px solid #3d1515", borderRadius: 7, padding: "4px 12px", fontSize: 11, cursor: "pointer" }}>
            {t.help}
          </button>
        </div>
      )}

      {/* Main orb area */}
      <div style={{ flex: 1, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: 36, padding: "40px 20px" }}>

        {/* Status */}
        <div style={{ fontSize: 12, letterSpacing: "0.1em", textTransform: "uppercase", color: state === "idle" ? "#2a2e36" : orbBorder, transition: "color 0.4s" }}>
          {t[state] || t.idle}
        </div>

        {/* Orb with rings */}
        <div style={{ position: "relative", width: 220, height: 220, display: "flex", alignItems: "center", justifyContent: "center" }}>
          {[200, 162, 126].map((size, i) => (
            <div key={i} style={{
              position: "absolute", width: size, height: size, borderRadius: "50%",
              border: `1px solid ${orbBorder}${ringOpacity}`,
              transition: "border-color 0.6s",
              animation: active ? `ringpulse ${1.5 + i * 0.4}s ease-in-out infinite ${i * 0.3}s` : "none"
            }} />
          ))}

          <div onClick={activateSession} style={{
            width: 96, height: 96, borderRadius: "50%",
            background: orbBg, border: `1.5px solid ${orbBorder}`,
            display: "flex", alignItems: "center", justifyContent: "center",
            cursor: "pointer", transition: "all 0.4s", position: "relative", zIndex: 2
          }}>
            {state === "processing" ? (
              <div style={{ width: 20, height: 20, borderRadius: "50%", border: `2px solid ${orbBorder}`, borderTopColor: "transparent", animation: "spin 0.8s linear infinite" }} />
            ) : (
              <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke={orbBorder} strokeWidth="1.5" strokeLinecap="round">
                {active ? (
                  <>
                    <path d="M18.36 6.64A9 9 0 1 1 5.64 6.64" />
                    <line x1="12" y1="2" x2="12" y2="12" />
                  </>
                ) : (
                  <>
                    <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z" />
                    <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
                    <line x1="12" y1="19" x2="12" y2="23" />
                    <line x1="8" y1="23" x2="16" y2="23" />
                  </>
                )}
              </svg>
            )}
          </div>
        </div>

        {/* Wave bars */}
        <div style={{ display: "flex", alignItems: "center", gap: 4, height: 52 }}>
          {Array.from({ length: 16 }).map((_, i) => (
            <div key={i} ref={el => barsRef.current[i] = el} style={{ width: 3, height: 4, borderRadius: 3, background: barColor, transition: "background 0.4s" }} />
          ))}
        </div>

        {/* Transcript and response */}
        <div style={{ textAlign: "center", maxWidth: 340, minHeight: 80 }}>
          {transcript && (
            <div style={{ fontSize: 13, color: "#4a4f58", fontStyle: "italic", marginBottom: 12, lineHeight: 1.6 }}>
              "{transcript}"
            </div>
          )}
          {response && (
            <div style={{ fontSize: 15, color: "#c9d1d9", lineHeight: 1.7 }}>
              {response}
            </div>
          )}
        </div>
      </div>

      {/* Bottom */}
      <div style={{ padding: "16px 20px", textAlign: "center" }}>
        <div style={{ fontSize: 11, color: "#21262d" }}>{t.research}</div>
      </div>

      <style>{`
        @keyframes ringpulse {
          0%, 100% { transform: scale(1); opacity: 0.5; }
          50% { transform: scale(1.06); opacity: 1; }
        }
        @keyframes spin { to { transform: rotate(360deg); } }
        @keyframes blink { 0%, 100% { opacity: 1; } 50% { opacity: 0.3; } }
      `}</style>
    </div>
  )
}
