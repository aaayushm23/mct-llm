import { useState, useRef, useEffect, useCallback, useMemo } from "react"
import axios from "axios"

const BACKEND = import.meta.env.VITE_BACKEND_URL || (import.meta.env.DEV ? "http://localhost:8000" : window.location.origin)

const i18n = {
  en: {
    idle: "Tap to activate",
    waiting: "Waiting for you...",
    listening: "Listening...",
    processing: "Thinking...",
    speaking: "Responding...",
    report: "Clinical report",
    download: "Download",
    close: "Close",
    latency: "Latency",
    emergency: "Not a crisis service - Telefonseelsorge: 0800 111 0 111 (free, 24/7)",
    help: "Help",
    research: "Research tool - not a replacement for therapy",
    phase_onboarding: "Welcome",
    phase_assessment: "Assessment",
    phase_intervention: "Intervention",
    phase_reflection: "Reflection",
  },
  de: {
    idle: "Tippen zum Aktivieren",
    waiting: "Warten auf Sie...",
    listening: "Zuhoeren...",
    processing: "Denken...",
    speaking: "Antworten...",
    report: "Klinischer Bericht",
    download: "Download",
    close: "Schliessen",
    latency: "Latenz",
    emergency: "Kein Notfalldienst - Telefonseelsorge: 0800 111 0 111 (kostenlos, 24/7)",
    help: "Hilfe",
    research: "Forschungswerkzeug - kein Ersatz fuer Therapie",
    phase_onboarding: "Willkommen",
    phase_assessment: "Einschaetzung",
    phase_intervention: "Intervention",
    phase_reflection: "Reflexion",
  }
}

const SILENCE_THRESHOLD = 8
const SPEECH_THRESHOLD = 28
const SILENCE_DURATION = 1800
const MIN_SPEECH_DURATION = 800

function renderInline(text) {
  return String(text).split(/(\*\*[^*]+\*\*)/g).map((part, index) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return <strong key={index}>{part.slice(2, -2)}</strong>
    }
    return <span key={index}>{part}</span>
  })
}

function buildReportBlocks(lines) {
  const blocks = []
  let paragraph = []
  let list = []

  const flushParagraph = () => {
    if (paragraph.length) {
      blocks.push({ type: "paragraph", text: paragraph.join(" ") })
      paragraph = []
    }
  }

  const flushList = () => {
    if (list.length) {
      blocks.push({ type: "list", items: list })
      list = []
    }
  }

  lines.forEach((line) => {
    const clean = line.trim()
    if (!clean) {
      flushParagraph()
      flushList()
      return
    }
    if (clean.startsWith("- ")) {
      flushParagraph()
      list.push(clean.slice(2))
      return
    }
    flushList()
    paragraph.push(clean)
  })

  flushParagraph()
  flushList()
  return blocks
}

function parseClinicalReport(markdown) {
  const lines = String(markdown || "").split(/\r?\n/)
  const report = { title: "Clinical report", intro: [], sections: [] }
  let current = null

  lines.forEach((line) => {
    if (line.startsWith("# ")) {
      report.title = line.slice(2).trim()
      return
    }
    if (line.startsWith("## ")) {
      current = { title: line.slice(3).trim(), lines: [] }
      report.sections.push(current)
      return
    }
    if (current) {
      current.lines.push(line)
    } else if (line.trim()) {
      report.intro.push(line)
    }
  })

  return {
    ...report,
    introBlocks: buildReportBlocks(report.intro),
    sections: report.sections.map((section) => ({
      ...section,
      blocks: buildReportBlocks(section.lines),
    })),
  }
}

function ClinicalReportView({ report }) {
  if (!report) {
    return (
      <div style={{ padding: 24, color: "#4f5d55" }}>
        No report is available for this session yet.
      </div>
    )
  }

  return (
    <article style={{
      padding: "28px clamp(20px, 4vw, 42px) 38px",
      color: "#17211c",
      background: "#fbfcfa",
      lineHeight: 1.55
    }}>
      <header style={{
        borderBottom: "2px solid #17211c",
        paddingBottom: 16,
        marginBottom: 22,
        display: "grid",
        gap: 8
      }}>
        <div style={{ fontSize: 12, color: "#647168", fontWeight: 650, textTransform: "uppercase" }}>
          Metacognitive Therapy Clinical Support Note
        </div>
        <h1 style={{ margin: 0, fontSize: "clamp(24px, 3vw, 34px)", lineHeight: 1.15 }}>
          {report.title}
        </h1>
        <div style={{ display: "grid", gap: 6, color: "#34423a", fontSize: 14 }}>
          {report.introBlocks.map((block, index) => (
            <ReportBlock key={index} block={block} />
          ))}
        </div>
      </header>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 16 }}>
        {report.sections.map((section) => (
          <section key={section.title} style={{
            borderTop: "1px solid #d8e1dc",
            paddingTop: 14,
            minHeight: 80
          }}>
            <h2 style={{ margin: "0 0 10px", fontSize: 16, lineHeight: 1.3 }}>
              {section.title.replace(/^\d+\.\s*/, "")}
            </h2>
            <div style={{ display: "grid", gap: 10, fontSize: 13.5, color: "#25332b" }}>
              {section.blocks.map((block, index) => (
                <ReportBlock key={index} block={block} />
              ))}
            </div>
          </section>
        ))}
      </div>
    </article>
  )
}

function ReportBlock({ block }) {
  if (block.type === "list") {
    return (
      <ul style={{ margin: 0, paddingLeft: 18, display: "grid", gap: 5 }}>
        {block.items.map((item, index) => (
          <li key={index}>{renderInline(item)}</li>
        ))}
      </ul>
    )
  }
  return <p style={{ margin: 0 }}>{renderInline(block.text)}</p>
}

export default function App() {
  const [state, setState] = useState("idle")
  const [lang, setLang] = useState("en")
  const [transcript, setTranscript] = useState("")
  const [response, setResponse] = useState("")
  const [phase, setPhase] = useState("assessment")
  const [isCrisis, setIsCrisis] = useState(false)
  const [turnCount, setTurnCount] = useState(0)
  const [active, setActive] = useState(false)
  const [latency, setLatency] = useState(null)
  const [mctMove, setMctMove] = useState("assessment_opening")
  const [voiceTone, setVoiceTone] = useState("warm")
  const [report, setReport] = useState("")
  const [reportOpen, setReportOpen] = useState(false)
  const [reportLoading, setReportLoading] = useState(false)
  const [reportSessionId, setReportSessionId] = useState(null)

  const mediaRecorderRef = useRef(null)
  const audioChunksRef = useRef([])
  const audioRef = useRef(null)
  const animRef = useRef(null)
  const canvasRef = useRef(null)
  const audioContextRef = useRef(null)
  const analyserRef = useRef(null)
  const playbackContextRef = useRef(null)
  const playbackAnalyserRef = useRef(null)
  const playbackSourceRef = useRef(null)
  const streamRef = useRef(null)
  const silenceTimerRef = useRef(null)
  const speechStartRef = useRef(null)
  const vadActiveRef = useRef(false)
  const stateRef = useRef("idle")
  const sessionIdRef = useRef(null)
  const turnCountRef = useRef(0)
  const startVADRef = useRef(null)
  const vadGenerationRef = useRef(0)

  useEffect(() => { stateRef.current = state }, [state])
  useEffect(() => { turnCountRef.current = turnCount }, [turnCount])

  const t = i18n[lang]
  const parsedReport = useMemo(() => parseClinicalReport(report), [report])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return undefined
    const context = canvas.getContext("2d")
    let frame = 0

    const colors = {
      idle: "#6e7772",
      waiting: "#9aa39e",
      listening: "#ffffff",
      processing: "#b7a5ff",
      speaking: "#7dd3fc",
    }

    const resize = () => {
      const rect = canvas.getBoundingClientRect()
      const ratio = window.devicePixelRatio || 1
      canvas.width = Math.floor(rect.width * ratio)
      canvas.height = Math.floor(rect.height * ratio)
      context.setTransform(ratio, 0, 0, ratio, 0, 0)
    }

    const analyserEnergy = (analyser, divisor = 120) => {
      if (!analyser) return 0
      const freqData = new Uint8Array(analyser.frequencyBinCount)
      analyser.getByteFrequencyData(freqData)
      const speechBins = freqData.slice(1, Math.floor(freqData.length * 0.45))
      const avg = speechBins.reduce((sum, value) => sum + value, 0) / Math.max(1, speechBins.length)
      return Math.min(1, avg / divisor)
    }

    const activeEnergy = () => {
      if (state === "listening") return analyserEnergy(analyserRef.current, 120)
      if (state === "speaking") return analyserEnergy(playbackAnalyserRef.current, 92)
      if (state === "processing") return 0.34
      return 0.14
    }

    const draw = () => {
      frame += 1
      const width = canvas.clientWidth
      const height = canvas.clientHeight
      const centerY = height * 0.52
      const energy = activeEnergy()
      const pointColor = colors[state] || colors.idle
      const dotCount = Math.max(140, Math.floor(width / 6))
      const verticalBands = 17

      context.clearRect(0, 0, width, height)
      context.fillStyle = "#101211"
      context.fillRect(0, 0, width, height)

      for (let i = 0; i < dotCount; i += 1) {
        const x = (i / (dotCount - 1)) * width
        const nx = i / dotCount
        const drift = frame * (state === "speaking" ? 0.026 : 0.018)
        const envelope = 0.28 + 0.72 * Math.sin(Math.PI * nx)
        const waveA = Math.sin(nx * Math.PI * 5.2 + drift)
        const waveB = Math.sin(nx * Math.PI * 13.5 - drift * 1.4)
        const waveC = Math.sin(nx * Math.PI * 2.8 + drift * 0.65)
        const baseWave = (waveA * 0.52 + waveB * 0.22 + waveC * 0.26)
        const amplitude = (38 + energy * 96) * envelope
        const y = centerY + baseWave * amplitude
        const spread = 16 + energy * 58 * envelope

        for (let j = 0; j < verticalBands; j += 1) {
          const band = j - Math.floor(verticalBands / 2)
          const jitter = Math.sin(i * 12.9898 + j * 78.233 + frame * 0.03) * 5
          const px = x + Math.sin(j * 1.7 + frame * 0.015 + i * 0.03) * 2.4
          const py = y + band * (spread / verticalBands) * 2.1 + jitter
          const distance = Math.abs(band) / (verticalBands / 2)
          const alpha = Math.max(0.12, (1 - distance) * (0.38 + energy * 0.56))
          const size = 1.05 + (1 - distance) * 0.62 + energy * 0.22

          context.globalAlpha = alpha
          context.fillStyle = pointColor
          context.beginPath()
          context.arc(px, py, size, 0, Math.PI * 2)
          context.fill()
        }
      }

      context.globalAlpha = 1
      animRef.current = requestAnimationFrame(draw)
    }

    resize()
    window.addEventListener("resize", resize)
    draw()

    return () => {
      window.removeEventListener("resize", resize)
      cancelAnimationFrame(animRef.current)
    }
  }, [state, active])

  const stopSession = useCallback(() => {
    vadActiveRef.current = false
    vadGenerationRef.current += 1
    clearTimeout(silenceTimerRef.current)
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop()
    }
    if (audioContextRef.current) {
      audioContextRef.current.close()
      audioContextRef.current = null
    }
    if (audioRef.current) {
      audioRef.current.pause()
      audioRef.current = null
    }
    if (playbackSourceRef.current) {
      playbackSourceRef.current.disconnect()
      playbackSourceRef.current = null
    }
    if (playbackAnalyserRef.current) {
      playbackAnalyserRef.current.disconnect()
      playbackAnalyserRef.current = null
    }
    if (playbackContextRef.current) {
      playbackContextRef.current.close()
      playbackContextRef.current = null
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop())
      streamRef.current = null
    }
    setActive(false)
    setState("idle")
    setTranscript("")
    setResponse("")
    setPhase("assessment")
    setTurnCount(0)
    setLatency(null)
  }, [])

  const fetchReport = useCallback(async (sessionId, open = true) => {
    if (!sessionId) return
    setReportLoading(true)
    try {
      const res = await axios.get(`${BACKEND}/session/${sessionId}/report`)
      setReport(res.data.report_markdown || "")
      setReportSessionId(sessionId)
      setReportOpen(open)
    } catch (err) {
      console.error("Report error:", err)
    } finally {
      setReportLoading(false)
    }
  }, [])

  const downloadReport = useCallback(() => {
    if (!report) return
    const blob = new Blob([report], { type: "text/markdown;charset=utf-8" })
    const url = URL.createObjectURL(blob)
    const link = document.createElement("a")
    link.href = url
    link.download = `mct-clinician-handoff-${reportSessionId || "session"}.md`
    document.body.appendChild(link)
    link.click()
    link.remove()
    URL.revokeObjectURL(url)
  }, [report, reportSessionId])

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
      const latencyHeaders = {
        stt: Number(res.headers["x-latency-stt-ms"] || 0),
        brain: Number(res.headers["x-latency-brain-ms"] || 0),
        tts: Number(res.headers["x-latency-tts-ms"] || 0),
        total: Number(res.headers["x-latency-total-ms"] || 0),
      }

      setLang(detectedLang === "de" ? "de" : "en")
      setTranscript(transcriptText)
      setResponse(responseText)
      setIsCrisis(crisis)
      setPhase(serverPhase)
      setTurnCount(Number.isFinite(serverTurn) ? serverTurn : turnCountRef.current + 1)
      setLatency(latencyHeaders)
      setMctMove(res.headers["x-mct-move"] || "process_reflection")
      setVoiceTone(res.headers["x-voice-tone"] || "warm")

      setState("speaking")
      const audioBlob = new Blob([res.data], { type: "audio/wav" })
      const audioUrl = URL.createObjectURL(audioBlob)
      const audio = new Audio(audioUrl)
      audio.preload = "auto"
      audioRef.current = audio
      let playbackSource = null
      let playbackAnalyser = null
      let finished = false

      const afterAudio = () => {
        if (finished) return
        finished = true
        const sourceToDisconnect = playbackSource
        const analyserToDisconnect = playbackAnalyser
        if (sourceToDisconnect) {
          sourceToDisconnect.disconnect()
        }
        if (analyserToDisconnect) {
          analyserToDisconnect.disconnect()
        }
        if (playbackSourceRef.current === sourceToDisconnect) playbackSourceRef.current = null
        if (playbackAnalyserRef.current === analyserToDisconnect) playbackAnalyserRef.current = null
        playbackSource = null
        playbackAnalyser = null
        if (audioRef.current === audio) audioRef.current = null
        URL.revokeObjectURL(audioUrl)
        if (vadActiveRef.current) {
          setState("waiting")
          startVADRef.current?.()
        } else {
          setState("idle")
        }
      }

      audio.onended = afterAudio
      audio.onerror = afterAudio

      try {
        const AudioCtx = window.AudioContext || window.webkitAudioContext
        if (AudioCtx) {
          let playbackContext = playbackContextRef.current
          if (!playbackContext || playbackContext.state === "closed") {
            playbackContext = new AudioCtx()
            playbackContextRef.current = playbackContext
          }
          playbackAnalyser = playbackContext.createAnalyser()
          playbackAnalyser.fftSize = 512
          playbackAnalyser.smoothingTimeConstant = 0.72
          playbackSource = playbackContext.createMediaElementSource(audio)
          playbackSource.connect(playbackAnalyser)
          playbackAnalyser.connect(playbackContext.destination)
          playbackSourceRef.current = playbackSource
          playbackAnalyserRef.current = playbackAnalyser
          await playbackContext.resume()
        }
      } catch (err) {
        console.warn("Playback analyser unavailable:", err)
        if (playbackSource) {
          playbackSource.disconnect()
          playbackSource = null
        }
        if (playbackAnalyser) {
          playbackAnalyser.disconnect()
          playbackAnalyser = null
        }
        playbackAnalyserRef.current = null
        playbackSourceRef.current = null
      }

      audio.load()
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
    if (!streamRef.current || !audioContextRef.current || !analyserRef.current) return

    const myGeneration = ++vadGenerationRef.current
    const analyser = analyserRef.current
    const dataArray = new Uint8Array(analyser.frequencyBinCount)
    let speechDetected = false
    let recorder = null

    const checkAudio = () => {
      if (!vadActiveRef.current || vadGenerationRef.current !== myGeneration) return

      if (stateRef.current === "speaking" || stateRef.current === "processing") {
        requestAnimationFrame(checkAudio)
        return
      }

      analyser.getByteFrequencyData(dataArray)
      const rms = Math.sqrt(dataArray.reduce((sum, value) => sum + value * value, 0) / dataArray.length)

      if (rms > SPEECH_THRESHOLD && !speechDetected) {
        speechDetected = true
        speechStartRef.current = Date.now()
        clearTimeout(silenceTimerRef.current)

        audioChunksRef.current = []
        recorder = new MediaRecorder(streamRef.current)
        recorder.ondataavailable = (event) => {
          if (event.data.size > 0) audioChunksRef.current.push(event.data)
        }
        recorder.onstop = () => {
          if (vadGenerationRef.current !== myGeneration) return
          const audioBlob = new Blob(audioChunksRef.current, { type: "audio/webm" })
          const speechDuration = Date.now() - (speechStartRef.current || 0)
          if (speechDuration >= MIN_SPEECH_DURATION) {
            sendAudio(audioBlob)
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
      const endedSessionId = sessionIdRef.current
      if (endedSessionId) {
        setReportSessionId(endedSessionId)
        await axios.post(`${BACKEND}/session/${endedSessionId}/end`)
        sessionIdRef.current = null
      }
      stopSession()
      if (endedSessionId) {
        await fetchReport(endedSessionId, true)
      }
      return
    }

    try {
      setReport("")
      setReportOpen(false)
      setReportSessionId(null)
      const res = await axios.post(`${BACKEND}/session/start`)
      sessionIdRef.current = res.data.session_id
      setReportSessionId(res.data.session_id)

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

  const statusColor = {
    idle: "#9aa39e",
    waiting: "#ffffff",
    listening: "#ffffff",
    processing: "#b7a5ff",
    speaking: "#7dd3fc",
  }[state] || "#9aa39e"

  const phaseLabel = t[`phase_${phase}`] || phase
  const toneLabel = voiceTone.replaceAll("_", " ")
  const moveLabel = mctMove.replaceAll("_", " ")

  return (
    <div style={{
      background: "#101211",
      minHeight: "100vh",
      display: "flex",
      flexDirection: "column",
      fontFamily: "-apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Segoe UI', sans-serif",
      color: "#f7faf8",
      userSelect: "none"
    }}>
      <header style={{
        padding: "18px clamp(18px, 4vw, 44px)",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        gap: 16
      }}>
        <div style={{ display: "grid", gap: 2 }}>
          <div style={{ fontSize: 15, fontWeight: 680 }}>MCT-LLM</div>
          <div style={{ fontSize: 12, color: "#8b9690" }}>Rostock / local voice session</div>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap", justifyContent: "flex-end" }}>
          <div style={{ fontSize: 12, color: "#d9e1dd", border: "1px solid #303735", padding: "6px 11px", borderRadius: 999 }}>
            {phaseLabel}
          </div>
          {active && (
            <div style={{ display: "flex", alignItems: "center", gap: 7, fontSize: 12, color: statusColor }}>
              <span style={{ width: 7, height: 7, borderRadius: "50%", background: statusColor, animation: "blink 1.8s ease-in-out infinite" }} />
              live
            </div>
          )}
        </div>
      </header>

      <div style={{
        margin: "0 clamp(18px, 4vw, 44px)",
        borderTop: `1px solid ${isCrisis ? "#a65f56" : "#252b29"}`,
        borderBottom: `1px solid ${isCrisis ? "#a65f56" : "#252b29"}`,
        padding: "10px 0",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        gap: 14
      }}>
        <div style={{ fontSize: 12, color: isCrisis ? "#ffc6be" : "#8b9690", lineHeight: 1.5 }}>
          {isCrisis
            ? (lang === "de" ? "Bitte rufen Sie jetzt an: Telefonseelsorge 0800 111 0 111" : "Please call now: Telefonseelsorge 0800 111 0 111")
            : t.emergency}
        </div>
        <button onClick={() => alert("Telefonseelsorge: 0800 111 0 111\nEmergency: 112")} style={{
          background: "transparent",
          color: isCrisis ? "#ffc6be" : "#d2d9d5",
          border: "1px solid #3a4240",
          borderRadius: 8,
          padding: "6px 12px",
          fontSize: 12,
          cursor: "pointer"
        }}>
          {t.help}
        </button>
      </div>

      <main style={{
        flex: 1,
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "center",
        gap: 24,
        padding: "28px 0 22px",
        overflow: "hidden"
      }}>
        <div style={{ fontSize: 15, color: statusColor, fontWeight: 620, transition: "color 0.35s" }}>
          {t[state] || t.idle}
        </div>

        <canvas ref={canvasRef} style={{
          width: "min(1180px, 100vw)",
          height: "clamp(260px, 42vh, 430px)",
          display: "block"
        }} />

        <button onClick={activateSession} aria-label={active ? "Stop session" : "Start session"} style={{
          width: 92,
          height: 92,
          borderRadius: "50%",
          border: `1px solid ${active ? statusColor : "#f7faf8"}`,
          background: active ? "#f7faf8" : "transparent",
          color: active ? "#101211" : "#f7faf8",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          cursor: "pointer",
          boxShadow: active ? `0 0 50px ${statusColor}22` : "0 0 40px rgba(255, 255, 255, 0.08)",
          transition: "background 0.35s, color 0.35s, box-shadow 0.35s, transform 0.35s",
          transform: state === "speaking" ? "scale(1.04)" : "scale(1)"
        }}>
          {state === "processing" ? (
            <div style={{ width: 24, height: 24, borderRadius: "50%", border: "2px solid currentColor", borderTopColor: "transparent", animation: "spin 0.8s linear infinite" }} />
          ) : (
            <span style={{
              width: active ? 22 : 18,
              height: active ? 22 : 30,
              borderRadius: active ? 5 : 999,
              background: "currentColor",
              display: "block",
              transition: "all 0.25s"
            }} />
          )}
        </button>

        <div style={{
          textAlign: "center",
          width: "min(640px, 90vw)",
          minHeight: 98,
          display: "flex",
          flexDirection: "column",
          gap: 10,
          justifyContent: "center"
        }}>
          {transcript && (
            <div style={{ fontSize: 13, color: "#cbd4cf", fontStyle: "italic", lineHeight: 1.55 }}>
              "{transcript}"
            </div>
          )}
          {response && (
            <div style={{ fontSize: 17, color: "#f7faf8", lineHeight: 1.65, fontWeight: 430 }}>
              {response}
            </div>
          )}
          {active && (
            <div style={{ display: "flex", justifyContent: "center", gap: 12, flexWrap: "wrap", marginTop: 4 }}>
              <span style={{ fontSize: 12, color: "#8b9690" }}>{moveLabel}</span>
              <span style={{ fontSize: 12, color: statusColor }}>{toneLabel}</span>
              {latency?.total > 0 && <span style={{ fontSize: 12, color: "#8b9690" }}>{t.latency}: {(latency.total / 1000).toFixed(1)}s</span>}
            </div>
          )}
        </div>
      </main>

      <footer style={{
        padding: "18px clamp(18px, 4vw, 44px) 22px",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        gap: 16,
        flexWrap: "wrap"
      }}>
        <div style={{ fontSize: 12, color: "#8b9690" }}>{t.research}</div>
        {(reportSessionId || report) && (
          <button onClick={() => report ? setReportOpen(true) : fetchReport(reportSessionId, true)} disabled={reportLoading} style={{
            background: "#f7faf8",
            color: "#101211",
            border: "1px solid #f7faf8",
            borderRadius: 8,
            padding: "8px 12px",
            fontSize: 13,
            cursor: reportLoading ? "default" : "pointer"
          }}>
            {reportLoading ? "..." : t.report}
          </button>
        )}
      </footer>

      {reportOpen && (
        <div style={{
          position: "fixed",
          inset: 0,
          background: "rgba(5, 6, 6, 0.72)",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          padding: 18,
          zIndex: 10
        }}>
          <section style={{
            width: "min(980px, 96vw)",
            maxHeight: "88vh",
            background: "#fbfcfa",
            border: "1px solid #d8e1dc",
            borderRadius: 8,
            boxShadow: "0 30px 90px rgba(0, 0, 0, 0.42)",
            display: "flex",
            flexDirection: "column",
            overflow: "hidden"
          }}>
            <div style={{
              padding: "16px 18px",
              borderBottom: "1px solid #d8e1dc",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 12,
              background: "#fbfcfa",
              color: "#17211c"
            }}>
              <div style={{ fontSize: 15, fontWeight: 680 }}>{t.report}</div>
              <div style={{ display: "flex", gap: 8 }}>
                <button onClick={downloadReport} style={{ background: "#17211c", color: "#f4f7f5", border: "none", borderRadius: 8, padding: "8px 12px", fontSize: 13, cursor: "pointer" }}>{t.download}</button>
                <button onClick={() => setReportOpen(false)} style={{ background: "#ffffff", color: "#17211c", border: "1px solid #d8e1dc", borderRadius: 8, padding: "8px 12px", fontSize: 13, cursor: "pointer" }}>{t.close}</button>
              </div>
            </div>
            <div style={{ overflow: "auto" }}>
              <ClinicalReportView report={parsedReport} />
            </div>
          </section>
        </div>
      )}

      <style>{`
        @keyframes spin { to { transform: rotate(360deg); } }
        @keyframes blink { 0%, 100% { opacity: 1; } 50% { opacity: 0.3; } }
        button:focus-visible {
          outline: 2px solid #7dd3fc;
          outline-offset: 3px;
        }
      `}</style>
    </div>
  )
}
