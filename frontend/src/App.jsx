import { useState, useRef, useEffect, useCallback } from "react"
import axios from "axios"

const BACKEND = "http://localhost:8000"

// ─── i18n strings ─────────────────────────────────────────────────────────────
const i18n = {
  en: {
    idle: "Tap to activate",
    waiting: "Waiting for you...",
    listening: "Listening...",
    processing: "Thinking...",
    speaking: "Responding...",
    calibrating: "Calibrating mic...",
    emergency: "Not a crisis service — Telefonseelsorge: 0800 111 0 111 (free, 24/7)",
    help: "Help",
    research: "Research tool — not a replacement for therapy",
    phase_onboarding: "Welcome",
    phase_assessment: "Assessment",
    phase_intervention: "Intervention",
    phase_reflection: "Reflection",
    onboarding_title: "MCT Research Tool",
    onboarding_subtitle: "Metacognitive Therapy — AI Research Prototype",
    onboarding_body:
      "This is a research prototype exploring AI support for mental wellbeing using " +
      "Metacognitive Therapy principles (Wells, 2009). It is NOT a therapist, NOT a crisis " +
      "service, and NOT a replacement for professional support. All data stays on this device. " +
      "You can stop at any time.",
    onboarding_consent: "I understand this is a research prototype, not therapy",
    onboarding_begin: "Begin Session",
    onboarding_lang: "Language / Sprache",
    notes_title: "What are you taking away?",
    notes_subtitle: "Jot down anything useful from this session (saved locally with your session).",
    notes_placeholder: "Your reflections...",
    notes_save: "Save & Close",
    notes_skip: "Skip",
  },
  de: {
    idle: "Tippen zum Aktivieren",
    waiting: "Warten auf Sie...",
    listening: "Zuhören...",
    processing: "Denken...",
    speaking: "Antworten...",
    calibrating: "Mikrofon kalibrieren...",
    emergency: "Kein Notfalldienst — Telefonseelsorge: 0800 111 0 111 (kostenlos, 24/7)",
    help: "Hilfe",
    research: "Forschungswerkzeug — kein Ersatz für Therapie",
    phase_onboarding: "Willkommen",
    phase_assessment: "Einschätzung",
    phase_intervention: "Intervention",
    phase_reflection: "Reflexion",
    onboarding_title: "MCT Forschungswerkzeug",
    onboarding_subtitle: "Metakognitive Therapie — KI-Forschungsprototyp",
    onboarding_body:
      "Dies ist ein Forschungsprototyp zur KI-Unterstützung des mentalen Wohlbefindens nach " +
      "Prinzipien der Metakognitiven Therapie (Wells, 2009). Es ist KEIN Therapeut, KEIN " +
      "Krisenservice und KEIN Ersatz für professionelle Hilfe. Alle Daten bleiben auf diesem Gerät. " +
      "Sie können jederzeit aufhören.",
    onboarding_consent: "Ich verstehe, dass dies ein Forschungsprototyp ist, keine Therapie",
    onboarding_begin: "Sitzung beginnen",
    onboarding_lang: "Sprache / Language",
    notes_title: "Was nehmen Sie mit?",
    notes_subtitle: "Notieren Sie alles Nützliche aus dieser Sitzung.",
    notes_placeholder: "Ihre Gedanken...",
    notes_save: "Speichern & Schließen",
    notes_skip: "Überspringen",
  }
}

// ─── VAD defaults (overridden after calibration) ──────────────────────────────
const DEFAULT_SPEECH_THRESHOLD = 28
const DEFAULT_SILENCE_THRESHOLD = 8
const SILENCE_DURATION = 1800
const MIN_SPEECH_DURATION = 800

export default function App() {
  // ─── Screen state ────────────────────────────────────────────────────────
  // "onboarding" → "session" → "notes" → "session" (idle)
  const [screen, setScreen] = useState("onboarding")
  const [consented, setConsented] = useState(false)

  // ─── Session state ───────────────────────────────────────────────────────
  const [state, setState] = useState("idle")
  const [lang, setLang] = useState("en")
  const [selectedLang, setSelectedLang] = useState("en")  // O: user-locked language
  const [transcript, setTranscript] = useState("")
  const [response, setResponse] = useState("")
  const [phase, setPhase] = useState("assessment")
  const [isCrisis, setIsCrisis] = useState(false)
  const [turnCount, setTurnCount] = useState(0)
  const [active, setActive] = useState(false)

  // ─── Notes state ─────────────────────────────────────────────────────────
  const [notes, setNotes] = useState("")

  // ─── Refs for async closures ─────────────────────────────────────────────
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
  const turnCountRef = useRef(0)
  const phaseRef = useRef("assessment")
  const vadGenerationRef = useRef(0)
  const speechThresholdRef = useRef(DEFAULT_SPEECH_THRESHOLD)
  const silenceThresholdRef = useRef(DEFAULT_SILENCE_THRESHOLD)

  useEffect(() => { stateRef.current = state }, [state])
  useEffect(() => { turnCountRef.current = turnCount }, [turnCount])
  useEffect(() => { phaseRef.current = phase }, [phase])

  const t = i18n[lang]

  // ─── Visualiser ─────────────────────────────────────────────────────────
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
          if (analyserRef.current) {
            const freqData = new Uint8Array(analyserRef.current.frequencyBinCount)
            analyserRef.current.getByteFrequencyData(freqData)
            const binStep = Math.floor(freqData.length / 2 / bars.length)
            const binVal = freqData[i * binStep] || 0
            h = 3 + (binVal / 255) * 47
          } else {
            h = 4 + Math.abs(Math.sin(Date.now() / 180 + i * 0.7)) * 20
          }
        } else if (state === "speaking") {
          h = 4 + Math.abs(Math.sin(Date.now() / 140 + i * 0.5)) * 44 * (0.3 + Math.random() * 0.7)
        } else if (state === "calibrating") {
          h = 3 + Math.abs(Math.sin(Date.now() / 300 + i * 0.6)) * 12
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
    vadGenerationRef.current++
    clearTimeout(silenceTimerRef.current)
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop()
    }
    if (audioRef.current) {
      audioRef.current.pause()
      audioRef.current = null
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
  }, [])

  const sendAudio = useCallback(async (blob) => {
    if (blob.size < 5000) {
      setState("waiting")
      startVAD()
      return
    }
    setState("processing")
    try {
      const formData = new FormData()
      formData.append("audio", blob, "recording.webm")

      // D: compute phase from turn count at submit time (not from React state)
      const submittingTurn = turnCountRef.current + 1
      const computedPhase =
        submittingTurn >= 10 ? "reflection" :
        submittingTurn >= 3  ? "intervention" :
                               "assessment"
      // Use content-based backend recommendation if we already have it,
      // but seed with the computed turn-count phase for this turn.
      const phaseToSend = phaseRef.current || computedPhase

      if (sessionIdRef.current) {
        formData.append("session_id", sessionIdRef.current)
        formData.append("turn_number", String(submittingTurn))
        formData.append("phase", phaseToSend)
      }

      const res = await axios.post(`${BACKEND}/voice-turn`, formData, {
        responseType: "arraybuffer",
        headers: { "Content-Type": "multipart/form-data" }
      })

      // L: handle empty transcript
      if (res.headers["x-empty"] === "true") {
        setState("waiting")
        startVAD()
        return
      }

      const detectedLang   = res.headers["x-language"] || "en"
      const transcriptText = decodeURIComponent(res.headers["x-transcript"] || "")
      const responseText   = decodeURIComponent(res.headers["x-response"] || "")
      const crisis         = res.headers["x-crisis"] === "true"
      // C: update phase from backend recommendation
      const backendPhase   = res.headers["x-recommended-phase"] || computedPhase

      setLang(detectedLang === "de" ? "de" : "en")
      setTranscript(transcriptText)
      setResponse(responseText)
      setIsCrisis(crisis)
      setTurnCount(p => p + 1)
      setPhase(backendPhase)

      setState("speaking")
      const audioBlob = new Blob([res.data], { type: "audio/wav" })
      const audioUrl  = URL.createObjectURL(audioBlob)
      const audio     = new Audio(audioUrl)
      audioRef.current = audio

      const afterAudio = () => {
        URL.revokeObjectURL(audioUrl)
        if (audioRef.current === audio) audioRef.current = null
        if (vadActiveRef.current) {
          setState("waiting")
          startVAD()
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
        startVAD()
      } else {
        setState("idle")
      }
    }
  }, [])

  // sendAudio reference used inside startVAD — capture via ref to avoid stale closure
  const sendAudioRef = useRef(sendAudio)
  useEffect(() => { sendAudioRef.current = sendAudio }, [sendAudio])

  const startVAD = useCallback(() => {
    if (!streamRef.current || !audioContextRef.current) return

    const myGeneration = ++vadGenerationRef.current
    const analyser     = analyserRef.current
    const dataArray    = new Uint8Array(analyser.frequencyBinCount)
    let speechDetected = false
    let recorder       = null

    const checkAudio = () => {
      if (!vadActiveRef.current || vadGenerationRef.current !== myGeneration) return

      const currentState = stateRef.current

      // Skip during processing
      if (currentState === "processing") {
        requestAnimationFrame(checkAudio)
        return
      }

      analyser.getByteFrequencyData(dataArray)
      const rms = Math.sqrt(dataArray.reduce((s, v) => s + v * v, 0) / dataArray.length)

      // J: interrupt assistant speech if user starts speaking
      if (currentState === "speaking") {
        if (rms > speechThresholdRef.current && !speechDetected) {
          const currentAudio = audioRef.current
          if (currentAudio) {
            currentAudio.onended = null
            currentAudio.onerror = null
            currentAudio.onloadedmetadata = null
            currentAudio.pause()
            audioRef.current = null
          }
          // Fall through to start recording below
          setState("listening")
        } else {
          requestAnimationFrame(checkAudio)
          return
        }
      }

      // Speech onset
      if (rms > speechThresholdRef.current && !speechDetected) {
        speechDetected         = true
        speechStartRef.current = Date.now()
        clearTimeout(silenceTimerRef.current)

        audioChunksRef.current = []
        recorder = new MediaRecorder(streamRef.current)
        recorder.ondataavailable = (e) => {
          if (e.data.size > 0) audioChunksRef.current.push(e.data)
        }
        recorder.onstop = () => {
          if (vadGenerationRef.current !== myGeneration) return
          const blob          = new Blob(audioChunksRef.current, { type: "audio/webm" })
          const speechDuration = Date.now() - (speechStartRef.current || 0)
          if (speechDuration >= MIN_SPEECH_DURATION) {
            sendAudioRef.current(blob)
          } else {
            setState("waiting")
            startVAD()
          }
        }
        recorder.start()
        mediaRecorderRef.current = recorder
        setState("listening")
      }

      // Silence timeout
      if (rms < silenceThresholdRef.current && speechDetected) {
        if (!silenceTimerRef.current) {
          silenceTimerRef.current = setTimeout(() => {
            speechDetected         = false
            silenceTimerRef.current = null
            if (recorder && recorder.state === "recording") {
              recorder.stop()
            }
          }, SILENCE_DURATION)
        }
      }

      // Silence timer reset if speech resumes
      if (rms > speechThresholdRef.current && silenceTimerRef.current) {
        clearTimeout(silenceTimerRef.current)
        silenceTimerRef.current = null
      }

      requestAnimationFrame(checkAudio)
    }

    requestAnimationFrame(checkAudio)
  }, [])

  // K: 3-second noise-floor calibration
  const runCalibration = useCallback((analyser) => {
    return new Promise((resolve) => {
      setState("calibrating")
      const samples    = []
      const dataArray  = new Uint8Array(analyser.frequencyBinCount)
      const endTime    = Date.now() + 3000
      const interval   = setInterval(() => {
        analyser.getByteFrequencyData(dataArray)
        const rms = Math.sqrt(dataArray.reduce((s, v) => s + v * v, 0) / dataArray.length)
        samples.push(rms)
        if (Date.now() >= endTime) {
          clearInterval(interval)
          const avg    = samples.reduce((s, v) => s + v, 0) / samples.length
          const speech = Math.max(avg * 3, 12)
          const silence = Math.max(avg * 1.5, 4)
          speechThresholdRef.current  = speech
          silenceThresholdRef.current = silence
          console.log(
            `VAD calibrated: noise floor=${avg.toFixed(1)} ` +
            `speech=${speech.toFixed(1)} silence=${silence.toFixed(1)}`
          )
          resolve()
        }
      }, 100)
    })
  }, [])

  const activateSession = async () => {
    if (active) {
      // Ending session — show notes screen (P)
      if (sessionIdRef.current) {
        await axios.post(`${BACKEND}/session/${sessionIdRef.current}/end`)
      }
      stopSession()
      setScreen("notes")
      return
    }

    try {
      // O: pass locked language to backend
      const res = await axios.post(`${BACKEND}/session/start`, null, {
        params: { locked_language: selectedLang !== "auto" ? selectedLang : undefined }
      })
      sessionIdRef.current = res.data.session_id
      console.log("Session started:", sessionIdRef.current)

      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      streamRef.current = stream

      const audioContext = new AudioContext()
      audioContextRef.current = audioContext

      const analyser    = audioContext.createAnalyser()
      analyser.fftSize  = 512
      analyserRef.current = analyser

      const source = audioContext.createMediaStreamSource(stream)
      source.connect(analyser)

      // K: calibrate before activating VAD
      await runCalibration(analyser)

      vadActiveRef.current = true
      setActive(true)
      setState("waiting")
      startVAD()

    } catch (err) {
      console.error("Activation error:", err)
      alert("Microphone access denied. Please allow mic in browser settings.")
    }
  }

  // P: save notes and return to idle
  const saveNotes = async () => {
    if (sessionIdRef.current && notes.trim()) {
      await axios.post(
        `${BACKEND}/session/${sessionIdRef.current}/notes`,
        new URLSearchParams({ notes })
      )
    }
    sessionIdRef.current = null
    setTurnCount(0)
    setPhase("assessment")
    setTranscript("")
    setResponse("")
    setNotes("")
    setScreen("session")
  }

  // ─── Colours ─────────────────────────────────────────────────────────────
  const orbBorder = {
    idle:        "#2a2e36",
    waiting:     "#1d9e7566",
    listening:   "#1d9e75",
    processing:  "#534ab7",
    speaking:    "#7f77dd",
    calibrating: "#e0a000",
  }[state] || "#2a2e36"

  const orbBg = {
    idle:        "#1a2030",
    waiting:     "#0a1f17",
    listening:   "#0a1f17",
    processing:  "#0a0a1f",
    speaking:    "#110f1e",
    calibrating: "#1a1500",
  }[state] || "#1a2030"

  const barColor = {
    idle:        "#2a2e36",
    waiting:     "#1d9e7540",
    listening:   "#1d9e75",
    processing:  "#534ab7",
    speaking:    "#7f77dd",
    calibrating: "#e0a000",
  }[state] || "#2a2e36"

  const ringOpacity = active ? "40" : "15"

  // ─── Onboarding screen ───────────────────────────────────────────────────
  if (screen === "onboarding") {
    const ot = i18n[selectedLang]
    return (
      <div style={{
        background: "#0d1117", minHeight: "100vh",
        display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center",
        fontFamily: "system-ui, sans-serif", color: "#fff", padding: "32px 24px"
      }}>
        <div style={{ maxWidth: 480, width: "100%" }}>
          <div style={{ fontSize: 11, color: "#1d9e75", letterSpacing: "0.12em", textTransform: "uppercase", marginBottom: 8 }}>
            MCT-LLM · Rostock
          </div>
          <h1 style={{ fontSize: 26, fontWeight: 600, margin: "0 0 6px" }}>{ot.onboarding_title}</h1>
          <p style={{ fontSize: 13, color: "#7f77dd", margin: "0 0 28px" }}>{ot.onboarding_subtitle}</p>

          {/* Language selector */}
          <div style={{ marginBottom: 24 }}>
            <div style={{ fontSize: 11, color: "#4a4f58", marginBottom: 8 }}>{ot.onboarding_lang}</div>
            <div style={{ display: "flex", gap: 8 }}>
              {["en", "de"].map(l => (
                <button key={l} onClick={() => setSelectedLang(l)} style={{
                  padding: "8px 20px", borderRadius: 8, cursor: "pointer", fontSize: 13, fontWeight: 500,
                  border: `1px solid ${selectedLang === l ? "#1d9e75" : "#21262d"}`,
                  background: selectedLang === l ? "#0a1f17" : "#161b22",
                  color: selectedLang === l ? "#1d9e75" : "#8b949e"
                }}>
                  {l === "en" ? "English" : "Deutsch"}
                </button>
              ))}
            </div>
          </div>

          {/* Disclaimer */}
          <div style={{
            background: "#161b22", border: "1px solid #21262d", borderRadius: 10,
            padding: "16px 18px", marginBottom: 24, fontSize: 13, color: "#8b949e", lineHeight: 1.7
          }}>
            {ot.onboarding_body}
          </div>

          {/* Crisis info */}
          <div style={{
            background: "#1a0a0a", border: "1px solid #a32d2d44", borderRadius: 8,
            padding: "10px 14px", marginBottom: 24, fontSize: 12, color: "#e24b4a"
          }}>
            {ot.emergency}
          </div>

          {/* Consent */}
          <label style={{ display: "flex", alignItems: "flex-start", gap: 10, cursor: "pointer", marginBottom: 24 }}>
            <input type="checkbox" checked={consented} onChange={e => setConsented(e.target.checked)}
              style={{ marginTop: 2, accentColor: "#1d9e75" }} />
            <span style={{ fontSize: 13, color: "#c9d1d9", lineHeight: 1.5 }}>{ot.onboarding_consent}</span>
          </label>

          <button
            disabled={!consented}
            onClick={() => { setLang(selectedLang); setScreen("session") }}
            style={{
              width: "100%", padding: "14px", borderRadius: 10, border: "none",
              background: consented ? "#1d9e75" : "#21262d",
              color: consented ? "#fff" : "#4a4f58",
              fontSize: 15, fontWeight: 600, cursor: consented ? "pointer" : "default",
              transition: "all 0.2s"
            }}
          >
            {ot.onboarding_begin}
          </button>
        </div>
      </div>
    )
  }

  // ─── Notes screen ────────────────────────────────────────────────────────
  if (screen === "notes") {
    return (
      <div style={{
        background: "#0d1117", minHeight: "100vh",
        display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center",
        fontFamily: "system-ui, sans-serif", color: "#fff", padding: "32px 24px"
      }}>
        <div style={{ maxWidth: 480, width: "100%" }}>
          <h2 style={{ fontSize: 22, fontWeight: 600, margin: "0 0 8px" }}>{t.notes_title}</h2>
          <p style={{ fontSize: 13, color: "#8b949e", margin: "0 0 20px", lineHeight: 1.6 }}>{t.notes_subtitle}</p>
          <textarea
            value={notes}
            onChange={e => setNotes(e.target.value)}
            placeholder={t.notes_placeholder}
            rows={6}
            style={{
              width: "100%", boxSizing: "border-box",
              background: "#161b22", border: "1px solid #21262d",
              borderRadius: 10, padding: "14px", color: "#c9d1d9",
              fontSize: 14, lineHeight: 1.6, resize: "vertical",
              fontFamily: "system-ui, sans-serif", outline: "none"
            }}
          />
          <div style={{ display: "flex", gap: 10, marginTop: 16 }}>
            <button onClick={saveNotes} style={{
              flex: 1, padding: "12px", borderRadius: 8, border: "none",
              background: "#1d9e75", color: "#fff", fontSize: 14, fontWeight: 600, cursor: "pointer"
            }}>
              {t.notes_save}
            </button>
            <button onClick={() => { sessionIdRef.current = null; setTurnCount(0); setPhase("assessment"); setTranscript(""); setResponse(""); setScreen("session") }} style={{
              padding: "12px 20px", borderRadius: 8, border: "1px solid #21262d",
              background: "transparent", color: "#8b949e", fontSize: 14, cursor: "pointer"
            }}>
              {t.notes_skip}
            </button>
          </div>
        </div>
      </div>
    )
  }

  // ─── Main session screen ─────────────────────────────────────────────────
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

      {/* Emergency / crisis bar */}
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

      {/* Bottom bar */}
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
