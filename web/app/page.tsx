"use client";

import React, { useState, useEffect, useRef, useCallback } from "react";
import {
  Plus,
  Mic,
  ArrowUp,
  ChevronDown,
  User,
  RefreshCw,
  Copy,
  Check,
  Paperclip,
  Trash2,
  X,
  Square,
  Sparkles,
  Brain,
  Play,
  PanelLeftClose,
  PanelLeftOpen,
  MessageSquare,
  Terminal,
  Zap,
  Pencil,
  Download,
  Video,
  Image as ImageIcon,
} from "lucide-react";

const API_BASE = "http://127.0.0.1:8000";

interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: string;
  attachments?: AttachedDoc[];
}

interface ChatSession {
  id: string;
  title: string;
  messages: Message[];
  mode: string;
  createdAt: number;
  updatedAt: number;
}

interface AttachedDoc {
  id: string;
  name: string;
  size: number;
  content: string;
  type: "text" | "image" | "video" | "binary";
}

interface ModelInfo {
  model_name: string;
  version: string;
  params_million: number;
  d_model: number;
  n_layers: number;
  n_heads: number;
  vocab_size: number;
  device: string;
}

interface ExecutionResult {
  stdout: string;
  stderr: string;
  exitCode: number;
  durationMs: number;
  error?: string | null;
}

// 24-spoke white radial starburst logo matching the exact uploaded image
function StarburstLogo({ className = "w-14 h-14" }: { className?: string }) {
  const spokes = Array.from({ length: 24 }, (_, i) => {
    const angle = (i * 360) / 24;
    const rad = (angle * Math.PI) / 180;
    const x1 = 40 + 11 * Math.cos(rad);
    const y1 = 40 + 11 * Math.sin(rad);
    const x2 = 40 + 31 * Math.cos(rad);
    const y2 = 40 + 31 * Math.sin(rad);
    return (
      <line
        key={i}
        x1={x1}
        y1={y1}
        x2={x2}
        y2={y2}
        stroke="white"
        strokeWidth="2.2"
        strokeLinecap="round"
      />
    );
  });

  return (
    <svg
      viewBox="0 0 80 80"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
    >
      {spokes}
    </svg>
  );
}

// Code Block with 1-click Copy and Live Python Sandbox Execution
function CodeBlock({ language, code }: { language: string; code: string }) {
  const [copied, setCopied] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [sandboxResult, setSandboxResult] = useState<ExecutionResult | null>(null);
  const [showSandbox, setShowSandbox] = useState(false);

  const handleCopy = () => {
    navigator.clipboard.writeText(code);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const handleRun = async () => {
    setIsRunning(true);
    setShowSandbox(true);
    try {
      const res = await fetch(`${API_BASE}/api/sandbox/execute`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ code, language: language || "python", timeout: 10 }),
      });
      const data = await res.json();
      setSandboxResult({
        stdout: data.stdout || "",
        stderr: data.stderr || "",
        exitCode: data.exit_code,
        durationMs: data.duration_ms,
        error: data.error,
      });
    } catch (err: any) {
      setSandboxResult({
        stdout: "",
        stderr: `Sandbox execution error: ${err.message}`,
        exitCode: 1,
        durationMs: 0,
        error: err.message,
      });
    } finally {
      setIsRunning(false);
    }
  };

  const isExecutable =
    !language ||
    ["python", "py", "bash", "sh"].includes(language.toLowerCase());

  return (
    <div className="rounded-2xl bg-[#141517] border border-white/[0.08] my-3.5 overflow-hidden text-xs shadow-lg">
      <div className="flex items-center justify-between px-4 py-2 bg-[#1a1b1e] border-b border-white/[0.06] text-[11px] text-[#8e8e93]">
        <div className="flex items-center gap-2">
          <Terminal className="w-3.5 h-3.5 text-emerald-400" />
          <span className="font-mono lowercase text-[#c4c7c5]">
            {language || "python"}
          </span>
        </div>
        <div className="flex items-center gap-1.5">
          {isExecutable && (
            <button
              onClick={handleRun}
              disabled={isRunning}
              title="Execute in Mimir Sandbox"
              className="flex items-center gap-1 px-2.5 py-1 rounded-full bg-emerald-500/10 hover:bg-emerald-500/20 text-emerald-400 transition"
            >
              {isRunning ? (
                <RefreshCw className="w-3 h-3 animate-spin" />
              ) : (
                <Play className="w-3 h-3 fill-current" />
              )}
              <span className="font-medium text-[10px]">
                {isRunning ? "Running..." : "Run in Sandbox"}
              </span>
            </button>
          )}
          <button
            onClick={handleCopy}
            className="flex items-center gap-1 text-[#8e8e93] hover:text-white transition px-2.5 py-1 rounded-full hover:bg-white/5"
          >
            {copied ? (
              <Check className="w-3 h-3 text-emerald-400" />
            ) : (
              <Copy className="w-3 h-3" />
            )}
            <span>{copied ? "Copied" : "Copy"}</span>
          </button>
        </div>
      </div>

      <pre className="p-4 overflow-x-auto font-mono text-[13px] leading-relaxed text-[#e3e3e3] bg-[#121315]">
        <code>{code}</code>
      </pre>

      {/* Live Sandbox Execution Output Terminal */}
      {showSandbox && (
        <div className="border-t border-white/[0.08] bg-[#0d0e10] p-3.5 text-xs font-mono">
          <div className="flex items-center justify-between text-[11px] text-[#8e8e93] mb-2 pb-1.5 border-b border-white/[0.05]">
            <span className="flex items-center gap-1.5 text-emerald-400 font-semibold">
              <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
              Sandbox Terminal Output
            </span>
            {sandboxResult && (
              <span className="text-[10px] text-neutral-400">
                Exit {sandboxResult.exitCode} • {sandboxResult.durationMs}ms
              </span>
            )}
          </div>

          {isRunning ? (
            <div className="flex items-center gap-2 text-neutral-400 py-1">
              <RefreshCw className="w-3.5 h-3.5 animate-spin text-emerald-400" />
              <span>Executing script in isolated sandbox...</span>
            </div>
          ) : sandboxResult ? (
            <div className="space-y-1">
              {sandboxResult.stdout && (
                <pre className="text-emerald-300 whitespace-pre-wrap leading-relaxed">
                  {sandboxResult.stdout}
                </pre>
              )}
              {sandboxResult.stderr && (
                <pre className="text-red-400 whitespace-pre-wrap leading-relaxed">
                  {sandboxResult.stderr}
                </pre>
              )}
              {!sandboxResult.stdout && !sandboxResult.stderr && (
                <span className="text-neutral-500 italic">
                  Process completed with no output.
                </span>
              )}
            </div>
          ) : null}
        </div>
      )}
    </div>
  );
}

// Inline Markdown formatter (bold, inline code, headers, lists)
function renderInline(str: string): React.ReactNode {
  const codeParts = str.split(/(`[^`]+`)/g);

  return codeParts.map((part, idx) => {
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <code
          key={idx}
          className="px-1.5 py-0.5 rounded bg-white/10 text-emerald-300 font-mono text-[12px]"
        >
          {part.slice(1, -1)}
        </code>
      );
    }

    const boldParts = part.split(/(\*\*[^*]+\*\*)/g);
    return boldParts.map((bPart, bIdx) => {
      if (bPart.startsWith("**") && bPart.endsWith("**") && bPart.length > 4) {
        return (
          <strong key={`${idx}-${bIdx}`} className="font-semibold text-white">
            {bPart.slice(2, -2)}
          </strong>
        );
      }
      return bPart;
    });
  });
}

function TextMarkdown({ text }: { text: string }) {
  const lines = text.split("\n");
  const elements: React.ReactNode[] = [];

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];

    if (line.startsWith("### ")) {
      elements.push(
        <h4 key={i} className="text-[15px] font-semibold text-white mt-3.5 mb-1">
          {renderInline(line.slice(4))}
        </h4>
      );
    } else if (line.startsWith("## ")) {
      elements.push(
        <h3 key={i} className="text-[16px] font-semibold text-white mt-4 mb-1.5">
          {renderInline(line.slice(3))}
        </h3>
      );
    } else if (line.startsWith("# ")) {
      elements.push(
        <h2 key={i} className="text-[18px] font-bold text-white mt-4.5 mb-2">
          {renderInline(line.slice(2))}
        </h2>
      );
    } else if (line.startsWith("> ")) {
      elements.push(
        <blockquote
          key={i}
          className="border-l-2 border-emerald-500/60 pl-3.5 my-2 text-neutral-300 italic text-[13px] bg-white/[0.02] py-1 rounded-r-md"
        >
          {renderInline(line.slice(2))}
        </blockquote>
      );
    } else if (/^[-*]\s+/.test(line)) {
      elements.push(
        <li key={i} className="ml-4 list-disc text-neutral-300 my-0.5 leading-relaxed">
          {renderInline(line.replace(/^[-*]\s+/, ""))}
        </li>
      );
    } else if (/^\d+\.\s+/.test(line)) {
      elements.push(
        <li key={i} className="ml-4 list-decimal text-neutral-300 my-0.5 leading-relaxed">
          {renderInline(line.replace(/^\d+\.\s+/, ""))}
        </li>
      );
    } else if (line.trim() === "") {
      elements.push(<div key={i} className="h-1.5" />);
    } else {
      elements.push(
        <p key={i} className="leading-relaxed text-neutral-200 my-0.5">
          {renderInline(line)}
        </p>
      );
    }
  }

  return <div className="text-[14px]">{elements}</div>;
}

function FormattedContent({ content }: { content: string }) {
  if (!content) return null;

  const codeBlockRegex = /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g;
  const parts: React.ReactNode[] = [];
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = codeBlockRegex.exec(content)) !== null) {
    if (match.index > lastIndex) {
      const textBefore = content.substring(lastIndex, match.index);
      parts.push(<TextMarkdown key={`text-${lastIndex}`} text={textBefore} />);
    }
    const lang = match[1] || "";
    const code = match[2];
    parts.push(
      <CodeBlock
        key={`code-${match.index}`}
        language={lang}
        code={code.replace(/\n$/, "")}
      />
    );
    lastIndex = match.index + match[0].length;
  }

  if (lastIndex < content.length) {
    parts.push(
      <TextMarkdown
        key={`text-${lastIndex}`}
        text={content.substring(lastIndex)}
      />
    );
  }

  return <div className="space-y-1">{parts}</div>;
}

export default function MimirExactUI() {
  // Session History State
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [currentSessionId, setCurrentSessionId] = useState<string>("");
  const [isSidebarOpen, setIsSidebarOpen] = useState(false);

  // Active Chat State
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [selectedMode, setSelectedMode] = useState<"Chat Standard" | "Deep Reasoning">("Chat Standard");
  const [isDropdownOpen, setIsDropdownOpen] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [isListening, setIsListening] = useState(false);
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [attachedDocs, setAttachedDocs] = useState<AttachedDoc[]>([]);

  // User Settings State
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  const [userName, setUserName] = useState("Shafayat");
  const [systemPrompt, setSystemPrompt] = useState("");
  const [savedSettingsNotice, setSavedSettingsNotice] = useState(false);
  const [memories, setMemories] = useState<string[]>([]);
  const [newMemoryInput, setNewMemoryInput] = useState("");

  // Chat History Management State
  const [editingSessionId, setEditingSessionId] = useState<string | null>(null);
  const [editingSessionTitle, setEditingSessionTitle] = useState("");
  const [sessionToDelete, setSessionToDelete] = useState<ChatSession | null>(null);

  // Message Editing State
  const [editingMessageId, setEditingMessageId] = useState<string | null>(null);
  const [editingMessageText, setEditingMessageText] = useState("");

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const recognitionRef = useRef<any>(null);
  const abortControllerRef = useRef<AbortController | null>(null);

  // Exact 2 Modes requested by user
  const modes = [
    {
      name: "Chat Standard" as const,
      desc: "Fast, concise & fluid response for everyday tasks",
      icon: Zap,
    },
    {
      name: "Deep Reasoning" as const,
      desc: "Deep chain-of-thought analysis for complex tasks",
      icon: Brain,
    },
  ];

  // Load user settings, memories & session history from localStorage
  useEffect(() => {
    try {
      const storedName = localStorage.getItem("mimir_user_name");
      if (storedName) setUserName(storedName);

      const storedPrompt = localStorage.getItem("mimir_custom_system_prompt");
      if (storedPrompt) setSystemPrompt(storedPrompt);

      const storedMemories = localStorage.getItem("mimir_user_memories");
      if (storedMemories) {
        const parsed = JSON.parse(storedMemories);
        if (Array.isArray(parsed)) setMemories(parsed);
      }

      const storedSessions = localStorage.getItem("mimir_chat_sessions_v2");
      if (storedSessions) {
        const parsed: ChatSession[] = JSON.parse(storedSessions);
        setSessions(parsed);
        if (parsed.length > 0) {
          const first = parsed[0];
          setCurrentSessionId(first.id);
          setMessages(first.messages);
        }
      }
    } catch {}
  }, []);

  // Save sessions to localStorage whenever they change
  const saveSessions = (updated: ChatSession[]) => {
    setSessions(updated);
    try {
      localStorage.setItem("mimir_chat_sessions_v2", JSON.stringify(updated));
    } catch {}
  };

  // Check backend health & model metadata
  useEffect(() => {
    let isMounted = true;
    const checkHealth = async () => {
      try {
        const res = await fetch(`${API_BASE}/api/health`);
        if (isMounted) setApiOnline(res.ok);
        if (res.ok) {
          const mRes = await fetch(`${API_BASE}/api/model`);
          if (mRes.ok && isMounted) {
            const mData = await mRes.json();
            setModelInfo(mData);
          }
        }
      } catch {
        if (isMounted) setApiOnline(false);
      }
    };

    checkHealth();
    const interval = setInterval(checkHealth, 8000);
    return () => {
      isMounted = false;
      clearInterval(interval);
    };
  }, []);

  // Close dropdowns on click outside
  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      const target = e.target as HTMLElement;
      if (!target.closest("[data-dropdown-container]")) {
        setIsDropdownOpen(false);
      }
      if (!target.closest("[data-settings-container]") && !target.closest("[data-settings-modal]")) {
        setIsSettingsOpen(false);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  // Auto-scroll chat smoothly
  useEffect(() => {
    if (messagesEndRef.current) {
      messagesEndRef.current.scrollIntoView({
        behavior: isGenerating ? "auto" : "smooth",
      });
    }
  }, [messages, isGenerating]);

  // Auto-resize textarea
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
      textareaRef.current.style.height = `${Math.min(
        textareaRef.current.scrollHeight,
        messages.length > 0 ? 140 : 180
      )}px`;
    }
  }, [input, messages.length]);

  // Voice Input via Web Speech API
  const toggleMic = useCallback(() => {
    if (isListening) {
      if (recognitionRef.current) {
        try {
          recognitionRef.current.stop();
        } catch {}
      }
      setIsListening(false);
      return;
    }

    if (typeof window === "undefined") return;

    const SpeechRecognition =
      (window as any).SpeechRecognition ||
      (window as any).webkitSpeechRecognition;

    if (!SpeechRecognition) {
      alert("Voice speech recognition is not supported in this browser. Please use Chrome, Edge, or Safari.");
      return;
    }

    try {
      const recognition = new SpeechRecognition();
      recognition.continuous = false;
      recognition.interimResults = true;
      recognition.lang = "en-US";

      recognition.onstart = () => setIsListening(true);
      recognition.onresult = (event: any) => {
        const transcript = Array.from(event.results)
          .map((r: any) => r[0]?.transcript || "")
          .join("");
        if (transcript) {
          setInput((prev) => {
            const trimmed = prev.trim();
            return trimmed ? `${trimmed} ${transcript}` : transcript;
          });
        }
      };

      recognition.onerror = () => setIsListening(false);
      recognition.onend = () => setIsListening(false);

      recognitionRef.current = recognition;
      recognition.start();
    } catch {
      setIsListening(false);
    }
  }, [isListening]);

  // File Upload handler (reads text files, images, videos)
  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    const isImage =
      file.type.startsWith("image/") ||
      /\.(png|jpe?g|webp|gif|bmp)$/i.test(file.name);
    const isVideo =
      file.type.startsWith("video/") ||
      /\.(mp4|webm|mov|avi|mkv)$/i.test(file.name);
    const isText =
      file.type.startsWith("text/") ||
      /\.(txt|md|py|json|csv|log|ts|tsx|js|jsx|html|css)$/i.test(file.name);

    if (isImage || isVideo) {
      const reader = new FileReader();
      reader.onload = (event) => {
        const dataUrl = (event.target?.result as string) || "";
        setAttachedDocs((prev) => [
          ...prev,
          {
            id: Date.now().toString(),
            name: file.name,
            size: file.size,
            content: dataUrl,
            type: isVideo ? "video" : "image",
          },
        ]);
      };
      reader.readAsDataURL(file);
    } else if (isText) {
      const reader = new FileReader();
      reader.onload = (event) => {
        const text = (event.target?.result as string) || "";
        setAttachedDocs((prev) => [
          ...prev,
          {
            id: Date.now().toString(),
            name: file.name,
            size: file.size,
            content: text,
            type: "text",
          },
        ]);
      };
      reader.readAsText(file);
    } else {
      const reader = new FileReader();
      reader.onload = (event) => {
        const dataUrl = (event.target?.result as string) || "";
        setAttachedDocs((prev) => [
          ...prev,
          {
            id: Date.now().toString(),
            name: file.name,
            size: file.size,
            content: dataUrl,
            type: "binary",
          },
        ]);
      };
      reader.readAsDataURL(file);
    }

    e.target.value = "";
  };

  const removeAttachedDoc = (id: string) => {
    setAttachedDocs((prev) => prev.filter((d) => d.id !== id));
  };

  // Stop Generation handler
  const handleStop = () => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
    setIsGenerating(false);
  };

  // Save Settings handler
  const handleSaveSettings = () => {
    try {
      localStorage.setItem("mimir_user_name", userName);
      localStorage.setItem("mimir_custom_system_prompt", systemPrompt);
      setSavedSettingsNotice(true);
      setTimeout(() => setSavedSettingsNotice(false), 2000);
    } catch {}
  };

  // Start New Chat
  const handleNewChat = () => {
    setMessages([]);
    setAttachedDocs([]);
    setCurrentSessionId("");
    setIsSidebarOpen(false);
  };

  // Switch to an existing session
  const handleSelectSession = (session: ChatSession) => {
    if (editingSessionId) return;
    setCurrentSessionId(session.id);
    setMessages(session.messages);
    setIsSidebarOpen(false);
  };

  // Chat Session Rename handlers
  const startEditingSession = (session: ChatSession, e: React.MouseEvent) => {
    e.stopPropagation();
    setEditingSessionId(session.id);
    setEditingSessionTitle(session.title || "Untitled Chat");
  };

  const saveEditedSessionTitle = (sessionId: string, e?: React.MouseEvent | React.FormEvent) => {
    if (e) e.stopPropagation();
    const trimmed = editingSessionTitle.trim();
    if (!trimmed) {
      setEditingSessionId(null);
      return;
    }
    const updated = sessions.map((s) => (s.id === sessionId ? { ...s, title: trimmed } : s));
    saveSessions(updated);
    setEditingSessionId(null);
  };

  // Chat Session Delete with Confirmation Popup
  const requestDeleteSession = (session: ChatSession, e: React.MouseEvent) => {
    e.stopPropagation();
    setSessionToDelete(session);
  };

  const confirmDeleteSession = () => {
    if (!sessionToDelete) return;
    const targetId = sessionToDelete.id;
    const updated = sessions.filter((s) => s.id !== targetId);
    saveSessions(updated);
    if (currentSessionId === targetId) {
      if (updated.length > 0) {
        setCurrentSessionId(updated[0].id);
        setMessages(updated[0].messages);
      } else {
        handleNewChat();
      }
    }
    setSessionToDelete(null);
  };

  // Memory Management handlers
  const handleAddMemory = () => {
    const val = newMemoryInput.trim();
    if (!val) return;
    const updated = [...memories, val];
    setMemories(updated);
    setNewMemoryInput("");
    try {
      localStorage.setItem("mimir_user_memories", JSON.stringify(updated));
    } catch {}
  };

  const handleDeleteMemory = (index: number) => {
    const updated = memories.filter((_, i) => i !== index);
    setMemories(updated);
    try {
      localStorage.setItem("mimir_user_memories", JSON.stringify(updated));
    } catch {}
  };

  const handleExportMemories = () => {
    const exportData = {
      user: userName || "Shafayat",
      exportedAt: new Date().toISOString(),
      memories: memories,
    };
    const blob = new Blob([JSON.stringify(exportData, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `mimir_memory_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  // Core Generation Stream Engine (reusable for Send, Edit, and Regenerate)
  const executeChatGeneration = async (
    historyForApi: Message[],
    assistantMsgId: string,
    sessionId: string,
    promptTitleCandidate: string,
    attachmentsPayload?: any[]
  ) => {
    setIsGenerating(true);
    const controller = new AbortController();
    abortControllerRef.current = controller;

    try {
      // Inject user memories directly into system instructions
      let combinedSystemPrompt = systemPrompt.trim();
      if (memories.length > 0) {
        const memoryContext = `[USER MEMORIES & PREFERENCES]:\n${memories
          .map((m) => `- ${m}`)
          .join("\n")}`;
        combinedSystemPrompt = combinedSystemPrompt
          ? `${combinedSystemPrompt}\n\n${memoryContext}`
          : memoryContext;
      }

      const chatHistory = historyForApi.map((m) => ({
        role: m.role,
        content: m.content,
      }));

      const apiMode = selectedMode === "Deep Reasoning" ? "deep_reasoning" : "standard";

      const response = await fetch(`${API_BASE}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          messages: chatHistory,
          attachments: attachmentsPayload || [],
          stream: true,
          use_tools: true,
          use_rag: true,
          user_name: userName || "Shafayat",
          system_prompt: combinedSystemPrompt || undefined,
          mode: apiMode,
        }),
      });

      if (!response.ok || !response.body) {
        throw new Error(`HTTP error ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let accumulated = "";
      let unparsedBuffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        unparsedBuffer += decoder.decode(value, { stream: true });
        const lines = unparsedBuffer.split("\n");
        unparsedBuffer = lines.pop() || "";

        for (const line of lines) {
          const trimmed = line.trim();
          if (trimmed.startsWith("data: ")) {
            try {
              const data = JSON.parse(trimmed.slice(6));
              if (data.type === "token" && data.content) {
                accumulated += data.content;
                setMessages((prev) =>
                  prev.map((msg) =>
                    msg.id === assistantMsgId
                      ? { ...msg, content: accumulated }
                      : msg
                  )
                );
              } else if (data.type === "error" && data.error) {
                accumulated += `\n\n*[Notice: ${data.error}]*`;
                setMessages((prev) =>
                  prev.map((msg) =>
                    msg.id === assistantMsgId
                      ? { ...msg, content: accumulated }
                      : msg
                  )
                );
              }
            } catch {}
          }
        }
      }

      // Flush remaining data chunk
      if (unparsedBuffer.trim().startsWith("data: ")) {
        try {
          const data = JSON.parse(unparsedBuffer.trim().slice(6));
          if (data.type === "token" && data.content) {
            accumulated += data.content;
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === assistantMsgId
                  ? { ...msg, content: accumulated }
                  : msg
              )
            );
          }
        } catch {}
      }

      // Save to sessions
      const finalAssistantMessage: Message = {
        id: assistantMsgId,
        role: "assistant",
        content: accumulated,
        timestamp: new Date().toLocaleTimeString([], {
          hour: "2-digit",
          minute: "2-digit",
        }),
      };
      const fullTurnMessages = [...historyForApi, finalAssistantMessage];

      setSessions((prev) => {
        const titleSnippet =
          promptTitleCandidate.length > 32
            ? promptTitleCandidate.slice(0, 32) + "..."
            : promptTitleCandidate;
        const existingIdx = prev.findIndex((s) => s.id === sessionId);
        if (existingIdx >= 0) {
          const updated = [...prev];
          updated[existingIdx] = {
            ...updated[existingIdx],
            messages: fullTurnMessages,
            updatedAt: Date.now(),
          };
          saveSessions(updated);
          return updated;
        } else {
          const newSession: ChatSession = {
            id: sessionId,
            title: titleSnippet,
            messages: fullTurnMessages,
            mode: selectedMode,
            createdAt: Date.now(),
            updatedAt: Date.now(),
          };
          const updated = [newSession, ...prev];
          saveSessions(updated);
          return updated;
        }
      });
    } catch (err: any) {
      if (err.name === "AbortError") return;

      const fallbackText =
        "I am **Mimir**, guardian of wisdom and counsel.\n\n" +
        "The backend server on `http://127.0.0.1:8000` is currently offline.\n\n" +
        "To awaken my 134.5M Neural Intelligence, please launch the master backend in your terminal:\n" +
        "```powershell\npython main.py\n```";

      setMessages((prev) =>
        prev.map((msg) =>
          msg.id === assistantMsgId
            ? { ...msg, content: fallbackText }
            : msg
        )
      );
    } finally {
      setIsGenerating(false);
      abortControllerRef.current = null;
    }
  };

  // Submit prompt handler
  const handleSend = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (!input.trim() || isGenerating) return;

    const userText = input.trim();
    setInput("");
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }

    if (isListening && recognitionRef.current) {
      try {
        recognitionRef.current.stop();
      } catch {}
      setIsListening(false);
    }

    // Ingest text attachments into RAG
    const currentDocs = [...attachedDocs];
    setAttachedDocs([]);

    for (const doc of currentDocs) {
      if (doc.type === "text" && doc.content) {
        try {
          await fetch(`${API_BASE}/api/rag/ingest`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              text: doc.content,
              source_id: doc.name,
              metadata: { filename: doc.name, size: doc.size },
            }),
          });
        } catch {}
      }
    }

    let finalPrompt = userText;
    const textAttachments = currentDocs.filter((d) => d.type === "text" && d.content);
    if (textAttachments.length > 0) {
      const snippets = textAttachments
        .map((d) => `[Document: ${d.name}]\n${d.content.slice(0, 3000)}`)
        .join("\n\n");
      finalPrompt = `${snippets}\n\nQuestion: ${userText}`;
    }

    const attachmentsPayload = currentDocs.map((d) => ({
      name: d.name,
      media_type: d.type,
      data_base64: d.content,
      size: d.size,
    }));

    const userMsg: Message = {
      id: Date.now().toString(),
      role: "user",
      content: userText,
      timestamp: new Date().toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
      }),
      attachments: currentDocs,
    };

    const newMessagesList = [...messages, userMsg];
    setMessages(newMessagesList);

    const assistantMsgId = (Date.now() + 1).toString();
    const newAssistantMsg: Message = {
      id: assistantMsgId,
      role: "assistant",
      content: "",
      timestamp: new Date().toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
      }),
    };
    setMessages((prev) => [...prev, newAssistantMsg]);

    let activeSessionId = currentSessionId;
    if (!activeSessionId) {
      activeSessionId = Date.now().toString();
      setCurrentSessionId(activeSessionId);
    }

    const historyForApi = newMessagesList.map((m) =>
      m.id === userMsg.id ? { ...m, content: finalPrompt } : m
    );

    await executeChatGeneration(
      historyForApi,
      assistantMsgId,
      activeSessionId,
      userText,
      attachmentsPayload
    );
  };

  // Regenerate Assistant response
  const handleRegenerate = async (assistantMsgId: string) => {
    if (isGenerating) return;
    const assistantIdx = messages.findIndex((m) => m.id === assistantMsgId);
    if (assistantIdx <= 0) return;

    const userMsg = messages[assistantIdx - 1];
    if (userMsg.role !== "user") return;

    const attachmentsPayload = (userMsg.attachments || []).map((d) => ({
      name: d.name,
      media_type: d.type,
      data_base64: d.content,
      size: d.size,
    }));

    // Truncate messages list up to the user message
    const truncatedHistory = messages.slice(0, assistantIdx);

    const newAssistantId = (Date.now() + 1).toString();
    const newAssistantMsg: Message = {
      id: newAssistantId,
      role: "assistant",
      content: "",
      timestamp: new Date().toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
      }),
    };

    setMessages([...truncatedHistory, newAssistantMsg]);

    let activeSessionId = currentSessionId || Date.now().toString();
    if (!currentSessionId) setCurrentSessionId(activeSessionId);

    await executeChatGeneration(
      truncatedHistory,
      newAssistantId,
      activeSessionId,
      userMsg.content,
      attachmentsPayload
    );
  };

  // User edits their previously sent message & Mimir regenerates
  const handleSaveEditedUserMessage = async (userMsgId: string) => {
    if (isGenerating || !editingMessageText.trim()) return;

    const userIdx = messages.findIndex((m) => m.id === userMsgId);
    if (userIdx < 0) return;

    const prevMsg = messages[userIdx];
    const updatedUserMsg: Message = {
      ...prevMsg,
      content: editingMessageText.trim(),
      timestamp: new Date().toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
      }),
    };

    const attachmentsPayload = (prevMsg.attachments || []).map((d) => ({
      name: d.name,
      media_type: d.type,
      data_base64: d.content,
      size: d.size,
    }));

    // Slice history up to and including the updated user message
    const truncatedHistory = [...messages.slice(0, userIdx), updatedUserMsg];

    const newAssistantId = (Date.now() + 1).toString();
    const newAssistantMsg: Message = {
      id: newAssistantId,
      role: "assistant",
      content: "",
      timestamp: new Date().toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
      }),
    };

    setMessages([...truncatedHistory, newAssistantMsg]);
    setEditingMessageId(null);
    setEditingMessageText("");

    let activeSessionId = currentSessionId || Date.now().toString();
    if (!currentSessionId) setCurrentSessionId(activeSessionId);

    await executeChatGeneration(
      truncatedHistory,
      newAssistantId,
      activeSessionId,
      updatedUserMsg.content,
      attachmentsPayload
    );
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const copyToClipboard = (text: string, id: string) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  const hasMessages = messages.length > 0;

  // Reusable input capsule bar
  const renderInputCapsule = (isHero: boolean) => (
    <div className="w-full bg-[#1b1c1e] rounded-[28px] p-4 pt-3.5 pb-3 border border-white/[0.06] shadow-[0_8px_32px_rgba(0,0,0,0.45)] focus-within:border-white/[0.14] transition-all">
      {/* Attached documents tags / thumbnails */}
      {attachedDocs.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 mb-2 pb-2 border-b border-white/[0.06]">
          {attachedDocs.map((doc) => (
            <div
              key={doc.id}
              className="flex items-center gap-1.5 px-2.5 py-1 rounded-xl bg-white/[0.06] border border-white/[0.08] text-xs text-[#c4c7c5]"
            >
              {doc.type === "image" && doc.content ? (
                <img
                  src={doc.content}
                  alt={doc.name}
                  className="w-5 h-5 object-cover rounded-md"
                />
              ) : doc.type === "video" ? (
                <Video className="w-3.5 h-3.5 text-blue-400" />
              ) : (
                <Paperclip className="w-3.5 h-3.5 text-emerald-400" />
              )}
              <span className="truncate max-w-[140px] font-medium">{doc.name}</span>
              <button
                type="button"
                onClick={() => removeAttachedDoc(doc.id)}
                className="hover:text-white transition p-0.5 rounded-full hover:bg-white/10"
                title="Remove attachment"
              >
                <X className="w-3 h-3" />
              </button>
            </div>
          ))}
        </div>
      )}

      <textarea
        ref={textareaRef}
        value={input}
        onChange={(e) => setInput(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder="Type your prompt..."
        rows={1}
        className="w-full bg-transparent resize-none outline-none text-[#e3e3e3] placeholder-[#8e8e93] text-[15px] leading-relaxed max-h-48 overflow-y-auto px-1"
      />

      {/* Control row */}
      <div className="flex items-center justify-between pt-3 mt-1">
        {/* Left: Attachment & 2 Modes Dropdown */}
        <div className="flex items-center space-x-2" data-dropdown-container>
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            aria-label="Add attachment"
            title="Attach file or code"
            className="w-7 h-7 rounded-full flex items-center justify-center text-[#c4c7c5] hover:text-white hover:bg-white/10 transition"
          >
            <Plus className="w-4 h-4" />
          </button>
          <input
            ref={fileInputRef}
            type="file"
            onChange={handleFileUpload}
            className="hidden"
          />

          {/* Mode Pill Dropdown: Only Chat Standard & Deep Reasoning */}
          <div className="relative">
            <button
              type="button"
              onClick={() => setIsDropdownOpen((prev) => !prev)}
              className="flex items-center space-x-1.5 px-3.5 py-1.5 rounded-full bg-[#27282b] hover:bg-[#323337] text-[13px] text-[#e3e3e3] transition border border-white/[0.06]"
            >
              <span>{selectedMode}</span>
              <ChevronDown className="w-3.5 h-3.5 text-[#8e8e93]" />
            </button>

            {isDropdownOpen && (
              <div
                className={`absolute left-0 ${
                  isHero ? "mt-2 top-full" : "bottom-full mb-2"
                } w-64 rounded-2xl bg-[#1b1c1e] border border-white/[0.1] shadow-2xl p-1.5 z-40 space-y-1`}
              >
                {modes.map((m) => {
                  const Icon = m.icon;
                  const isSelected = selectedMode === m.name;
                  return (
                    <button
                      key={m.name}
                      type="button"
                      onClick={() => {
                        setSelectedMode(m.name);
                        setIsDropdownOpen(false);
                      }}
                      className={`w-full text-left px-3 py-2.5 rounded-xl text-xs transition flex items-start gap-2.5 ${
                        isSelected
                          ? "bg-white/[0.09] text-white font-medium"
                          : "text-[#c4c7c5] hover:bg-white/[0.05]"
                      }`}
                    >
                      <Icon
                        className={`w-4 h-4 mt-0.5 flex-shrink-0 ${
                          isSelected ? "text-emerald-400" : "text-[#8e8e93]"
                        }`}
                      />
                      <div>
                        <div className="font-medium text-[13px]">{m.name}</div>
                        <div className="text-[11px] text-[#8e8e93] leading-snug mt-0.5">
                          {m.desc}
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        {/* Right: Mic & Submit / Stop Button */}
        <div className="flex items-center space-x-2">
          <button
            type="button"
            onClick={toggleMic}
            aria-label="Voice input"
            title={isListening ? "Listening... click to stop" : "Voice input"}
            className={`w-8 h-8 rounded-full flex items-center justify-center transition ${
              isListening
                ? "text-red-400 bg-red-500/15 ring-2 ring-red-400/40 animate-pulse"
                : "text-[#c4c7c5] hover:text-white hover:bg-white/10"
            }`}
          >
            <Mic className="w-4 h-4" />
          </button>

          {isGenerating ? (
            <button
              type="button"
              onClick={handleStop}
              aria-label="Stop generation"
              title="Stop generation"
              className="w-8 h-8 rounded-full flex items-center justify-center bg-white/10 hover:bg-red-500/20 text-white hover:text-red-400 transition"
            >
              <Square className="w-3 h-3 fill-current" />
            </button>
          ) : (
            <button
              type="button"
              onClick={() => handleSend()}
              disabled={!input.trim()}
              aria-label="Submit prompt"
              className={`w-8 h-8 rounded-full flex items-center justify-center transition ${
                input.trim()
                  ? "bg-white text-black hover:bg-neutral-200"
                  : "bg-[#27282b] text-[#8e8e93] cursor-not-allowed"
              }`}
            >
              <ArrowUp className="w-4 h-4 stroke-[2.5]" />
            </button>
          )}
        </div>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-[#131314] text-[#e3e3e3] font-sans flex overflow-hidden relative selection:bg-[#333538] selection:text-white">
      {/* ========================================================
         LEFT SIDEBAR: CHAT HISTORY (PERSISTENT / COLLAPSIBLE)
         ======================================================== */}
      {isSidebarOpen && (
        <div
          className="fixed inset-0 bg-black/50 z-30 md:hidden"
          onClick={() => setIsSidebarOpen(false)}
        />
      )}

      <aside
        className={`fixed md:relative top-0 bottom-0 left-0 z-40 w-72 bg-[#17181a] border-r border-white/[0.06] flex flex-col justify-between transition-transform duration-300 ease-in-out ${
          isSidebarOpen
            ? "translate-x-0"
            : "-translate-x-full md:-translate-x-72 md:w-0 md:opacity-0 overflow-hidden"
        }`}
      >
        {/* Sidebar Header */}
        <div className="p-4 border-b border-white/[0.05]">
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center gap-2.5">
              <StarburstLogo className="w-6 h-6" />
              <span className="font-semibold text-white tracking-wide text-sm">
                Mimir
              </span>
            </div>
            <button
              onClick={() => setIsSidebarOpen(false)}
              className="text-[#8e8e93] hover:text-white p-1 rounded-lg hover:bg-white/5 transition"
              title="Close sidebar"
            >
              <PanelLeftClose className="w-4 h-4" />
            </button>
          </div>

          <button
            onClick={handleNewChat}
            className="w-full flex items-center justify-center gap-2 py-2 px-3 rounded-full bg-white/[0.07] hover:bg-white/[0.12] text-xs font-medium text-white transition border border-white/[0.06]"
          >
            <Plus className="w-3.5 h-3.5" />
            New Chat
          </button>
        </div>

        {/* Sessions List */}
        <div className="flex-1 overflow-y-auto p-2 space-y-1 scrollbar-thin">
          <div className="px-2 py-1 text-[11px] font-medium text-[#8e8e93] uppercase tracking-wider">
            Conversations
          </div>
          {sessions.length === 0 ? (
            <div className="text-center py-8 text-xs text-[#8e8e93]">
              No previous chats yet.
            </div>
          ) : (
            sessions.map((s) => {
              const isActive = s.id === currentSessionId;
              const isEditing = s.id === editingSessionId;

              return (
                <div
                  key={s.id}
                  onClick={() => handleSelectSession(s)}
                  className={`group flex items-center justify-between px-3 py-2 rounded-xl text-xs cursor-pointer transition ${
                    isActive
                      ? "bg-white/[0.09] text-white font-medium"
                      : "text-[#c4c7c5] hover:bg-white/[0.04]"
                  }`}
                >
                  {isEditing ? (
                    <div
                      className="flex items-center gap-1.5 flex-1 min-w-0"
                      onClick={(e) => e.stopPropagation()}
                    >
                      <input
                        type="text"
                        value={editingSessionTitle}
                        onChange={(e) => setEditingSessionTitle(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") saveEditedSessionTitle(s.id);
                          if (e.key === "Escape") setEditingSessionId(null);
                        }}
                        autoFocus
                        className="w-full bg-[#121315] border border-white/[0.18] rounded px-2 py-0.5 text-xs text-white outline-none focus:border-emerald-500"
                      />
                      <button
                        type="button"
                        onClick={(e) => saveEditedSessionTitle(s.id, e)}
                        className="p-1 text-emerald-400 hover:text-emerald-300"
                        title="Save name"
                      >
                        <Check className="w-3.5 h-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          setEditingSessionId(null);
                        }}
                        className="p-1 text-[#8e8e93] hover:text-white"
                        title="Cancel"
                      >
                        <X className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ) : (
                    <>
                      <div className="flex items-center gap-2 truncate pr-1">
                        <MessageSquare className="w-3.5 h-3.5 text-[#8e8e93] flex-shrink-0" />
                        <span className="truncate">{s.title || "Untitled Chat"}</span>
                      </div>
                      <div className="flex items-center gap-0.5 opacity-0 group-hover:opacity-100 transition">
                        <button
                          type="button"
                          onClick={(e) => startEditingSession(s, e)}
                          title="Rename chat"
                          className="p-1 hover:text-white text-[#8e8e93] transition rounded"
                        >
                          <Pencil className="w-3 h-3" />
                        </button>
                        <button
                          type="button"
                          onClick={(e) => requestDeleteSession(s, e)}
                          title="Delete conversation"
                          className="p-1 hover:text-red-400 text-[#8e8e93] transition rounded"
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      </div>
                    </>
                  )}
                </div>
              );
            })
          )}
        </div>
      </aside>

      {/* ========================================================
         MAIN CANVAS
         ======================================================== */}
      <div className="flex-1 flex flex-col justify-between min-w-0 h-screen overflow-hidden relative">
        {/* Top Header */}
        <header className="w-full flex items-center justify-between px-6 py-4 absolute top-0 left-0 right-0 z-20">
          <div className="flex items-center space-x-2">
            {!isSidebarOpen && (
              <button
                onClick={() => setIsSidebarOpen(true)}
                title="Open Chat History"
                className="w-9 h-9 rounded-full flex items-center justify-center text-[#8e8e93] hover:text-white hover:bg-white/5 transition"
              >
                <PanelLeftOpen className="w-5 h-5" />
              </button>
            )}
            {hasMessages && (
              <button
                onClick={handleNewChat}
                className="text-xs text-[#8e8e93] hover:text-white transition flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-[#1b1c1e] border border-white/[0.06]"
              >
                <Plus className="w-3.5 h-3.5" />
                New chat
              </button>
            )}
          </div>

          {/* Top Right Ghost Icon -> Personalization & System Settings */}
          <div className="relative" data-settings-container>
            <button
              onClick={() => setIsSettingsOpen((prev) => !prev)}
              aria-label="Settings & Persona"
              title="Personalization & System Settings"
              className="w-9 h-9 rounded-full flex items-center justify-center text-[#8e8e93] hover:text-white hover:bg-white/5 transition"
            >
              {/* Ghost outline icon matching screenshot */}
              <svg
                className="w-5 h-5"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.75"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <path d="M9 10h.01" />
                <path d="M15 10h.01" />
                <path d="M12 2a8 8 0 0 0-8 8v12l3-3 2.5 2.5L12 19l2.5 2.5L17 19l3 3V10a8 8 0 0 0-8-8z" />
              </svg>
            </button>
          </div>
        </header>

        {/* Main View Area */}
        <main className="flex-1 flex flex-col justify-center items-center w-full px-4 pt-16 pb-6 overflow-hidden">
          {!hasMessages ? (
            /* ========================================================
               EXACT HERO SCREEN MATCHING THE UPLOADED SCREENSHOT
               ======================================================== */
            <div className="w-full max-w-2xl flex flex-col items-center justify-center -mt-8 space-y-6">
              {/* White Radial Starburst Logo */}
              <div className="mb-2">
                <StarburstLogo className="w-16 h-16 drop-shadow-[0_0_20px_rgba(255,255,255,0.18)]" />
              </div>

              {/* Title from image */}
              <h1 className="text-3xl md:text-4xl font-normal text-white tracking-tight text-center">
                What would you like to ask?
              </h1>

              {/* Floating Capsule Input Bar */}
              {renderInputCapsule(true)}
            </div>
          ) : (
            /* ========================================================
               ACTIVE CONVERSATION FEED WITH ANCHORED CAPSULE
               ======================================================== */
            <div className="w-full max-w-3xl flex-1 flex flex-col justify-between h-[calc(100vh-6.5rem)]">
              <div className="flex-1 overflow-y-auto space-y-7 pr-2 mb-4 scrollbar-thin">
                {messages.map((msg) => (
                  <div key={msg.id} className="w-full">
                    {msg.role === "user" ? (
                      /* USER MESSAGE BUBBLE WITH EDIT BUTTON */
                      <div className="flex items-start justify-end gap-2.5 group">
                        {editingMessageId === msg.id ? (
                          <div className="w-full max-w-2xl bg-[#1e1f23] border border-white/[0.12] rounded-2xl p-3.5 space-y-2.5">
                            <textarea
                              value={editingMessageText}
                              onChange={(e) => setEditingMessageText(e.target.value)}
                              rows={3}
                              className="w-full bg-[#121315] border border-white/[0.1] rounded-xl p-2.5 text-xs text-white outline-none focus:border-emerald-500/60 resize-none font-sans leading-relaxed"
                              autoFocus
                            />
                            <div className="flex items-center justify-end gap-2 text-xs">
                              <button
                                type="button"
                                onClick={() => setEditingMessageId(null)}
                                className="px-3 py-1 rounded-full text-[#8e8e93] hover:text-white hover:bg-white/5 transition"
                              >
                                Cancel
                              </button>
                              <button
                                type="button"
                                onClick={() => handleSaveEditedUserMessage(msg.id)}
                                disabled={!editingMessageText.trim() || isGenerating}
                                className="px-4 py-1.5 rounded-full bg-white text-black hover:bg-neutral-200 font-medium transition disabled:opacity-50"
                              >
                                Save &amp; Submit
                              </button>
                            </div>
                          </div>
                        ) : (
                          <>
                            {!isGenerating && (
                              <button
                                type="button"
                                onClick={() => {
                                  setEditingMessageId(msg.id);
                                  setEditingMessageText(msg.content);
                                }}
                                className="opacity-0 group-hover:opacity-100 p-1.5 rounded-lg text-[#8e8e93] hover:text-white hover:bg-white/5 transition self-center"
                                title="Edit message"
                              >
                                <Pencil className="w-3.5 h-3.5" />
                              </button>
                            )}
                            <div className="bg-[#27282b] text-[#f3f4f6] rounded-[22px] rounded-tr-sm px-4 py-2.5 text-[14px] leading-relaxed whitespace-pre-wrap max-w-[85%] shadow-sm space-y-2.5">
                              {msg.attachments && msg.attachments.length > 0 && (
                                <div className="flex flex-wrap gap-2 pb-1">
                                  {msg.attachments.map((att) => {
                                    if (att.type === "image" && att.content) {
                                      return (
                                        <div
                                          key={att.id}
                                          className="relative rounded-xl border border-white/10 overflow-hidden max-w-[300px] bg-black/40"
                                        >
                                          <img
                                            src={att.content}
                                            alt={att.name}
                                            className="max-h-60 w-auto object-contain rounded-xl"
                                          />
                                          <div className="text-[10px] text-white/80 bg-black/60 px-2 py-0.5 truncate">
                                            {att.name}
                                          </div>
                                        </div>
                                      );
                                    }
                                    if (att.type === "video" && att.content) {
                                      return (
                                        <div
                                          key={att.id}
                                          className="relative rounded-xl border border-white/10 overflow-hidden max-w-[340px] bg-black"
                                        >
                                          <video
                                            src={att.content}
                                            controls
                                            className="max-h-64 w-full rounded-xl"
                                          />
                                          <div className="text-[10px] text-white/80 bg-black/60 px-2 py-0.5 truncate flex items-center gap-1">
                                            <Video className="w-3 h-3 text-blue-400" />
                                            <span>{att.name}</span>
                                          </div>
                                        </div>
                                      );
                                    }
                                    return (
                                      <div
                                        key={att.id}
                                        className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-white/5 border border-white/10 text-xs text-[#c4c7c5]"
                                      >
                                        <Paperclip className="w-3 h-3 text-[#8e8e93]" />
                                        <span className="truncate max-w-[150px]">{att.name}</span>
                                      </div>
                                    );
                                  })}
                                </div>
                              )}
                              <div>{msg.content}</div>
                            </div>
                            <div className="w-8 h-8 rounded-full bg-[#27282b] border border-white/10 flex items-center justify-center flex-shrink-0 mt-0.5 text-[#c4c7c5]">
                              <User className="w-4 h-4" />
                            </div>
                          </>
                        )}
                      </div>
                    ) : (
                      /* ASSISTANT MESSAGE: NO ENCLOSING BOX, OPEN STREAMING WITH COPY & REGENERATE */
                      <div className="flex items-start gap-3.5 w-full">
                        <div className="w-7 h-7 rounded-full bg-[#1b1c1e] border border-white/10 flex items-center justify-center flex-shrink-0 mt-0.5">
                          <StarburstLogo className="w-4 h-4" />
                        </div>

                        {/* Open response without box/border */}
                        <div className="flex-1 min-w-0 text-[14.5px] leading-relaxed text-[#e3e3e3]">
                          {msg.content ? (
                            <FormattedContent content={msg.content} />
                          ) : (
                            <div className="flex items-center gap-2 py-1 text-[#8e8e93]">
                              <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
                              <span className="text-xs">
                                {selectedMode === "Deep Reasoning"
                                  ? "Mimir is reasoning deeply..."
                                  : "Mimir is thinking..."}
                              </span>
                            </div>
                          )}

                          {/* Bottom Action Bar: Copy & Regenerate */}
                          {msg.content && !isGenerating && (
                            <div className="flex items-center gap-3 mt-3 text-xs text-[#8e8e93]">
                              <button
                                type="button"
                                onClick={() => copyToClipboard(msg.content, msg.id)}
                                className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[#8e8e93] hover:text-white hover:bg-white/[0.06] transition text-[11px]"
                                title="Copy response"
                              >
                                {copiedId === msg.id ? (
                                  <>
                                    <Check className="w-3.5 h-3.5 text-emerald-400" />
                                    <span className="text-emerald-400">Copied</span>
                                  </>
                                ) : (
                                  <>
                                    <Copy className="w-3.5 h-3.5" />
                                    <span>Copy</span>
                                  </>
                                )}
                              </button>

                              <button
                                type="button"
                                onClick={() => handleRegenerate(msg.id)}
                                className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[#8e8e93] hover:text-white hover:bg-white/[0.06] transition text-[11px]"
                                title="Regenerate response"
                              >
                                <RefreshCw className="w-3.5 h-3.5" />
                                <span>Regenerate</span>
                              </button>
                            </div>
                          )}
                        </div>
                      </div>
                    )}
                  </div>
                ))}
                <div ref={messagesEndRef} />
              </div>

              {/* Bottom Input Capsule */}
              {renderInputCapsule(false)}
            </div>
          )}
        </main>

        {/* Footer disclaimer */}
        <footer className="w-full py-2.5 text-center text-[11px] text-[#8e8e93]/60 select-none">
          Mimir may display accurate information including people and facts.
        </footer>
      </div>

      {/* ========================================================
         CONFIRM DELETE SESSION POPUP MODAL
         ======================================================== */}
      {sessionToDelete && (
        <div className="fixed inset-0 bg-black/70 backdrop-blur-sm z-50 flex items-center justify-center p-4 animate-in fade-in duration-100">
          <div className="w-full max-w-sm bg-[#1a1b1d] border border-white/[0.1] rounded-2xl p-5 shadow-2xl space-y-4 animate-in zoom-in-95 duration-150">
            <h4 className="font-semibold text-white text-sm">Delete chat?</h4>
            <p className="text-xs text-[#8e8e93] leading-relaxed">
              This will delete{" "}
              <span className="text-white font-medium">
                &ldquo;{sessionToDelete.title || "Untitled Chat"}&rdquo;
              </span>
              . This action cannot be undone.
            </p>
            <div className="flex items-center justify-end gap-2.5 pt-2">
              <button
                type="button"
                onClick={() => setSessionToDelete(null)}
                className="px-3.5 py-1.5 rounded-full text-xs text-[#c4c7c5] hover:text-white hover:bg-white/5 transition"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={confirmDeleteSession}
                className="px-4 py-1.5 rounded-full bg-red-500/90 hover:bg-red-500 text-white font-medium text-xs transition shadow-sm"
              >
                Delete
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ========================================================
         SETTINGS & PERSONALIZATION MODAL (GHOST ICON)
         ======================================================== */}
      {isSettingsOpen && (
        <div className="fixed inset-0 bg-black/60 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div
            data-settings-modal
            className="w-full max-w-lg bg-[#1a1b1d] border border-white/[0.09] rounded-3xl shadow-2xl overflow-hidden p-6 text-xs space-y-4 animate-in fade-in zoom-in-95 duration-150"
          >
            {/* Header */}
            <div className="flex items-center justify-between pb-3 border-b border-white/[0.06]">
              <div className="flex items-center gap-2.5">
                <div className="w-8 h-8 rounded-full bg-white/[0.06] flex items-center justify-center text-white">
                  <User className="w-4 h-4" />
                </div>
                <h3 className="font-semibold text-white text-[15px]">Settings</h3>
              </div>
              <button
                onClick={() => setIsSettingsOpen(false)}
                className="p-1 rounded-full text-[#8e8e93] hover:text-white hover:bg-white/5 transition"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {/* User Name Setting */}
            <div className="space-y-1.5">
              <label className="font-medium text-white text-xs">Your Name</label>
              <input
                type="text"
                value={userName}
                onChange={(e) => setUserName(e.target.value)}
                placeholder="Shafayat"
                className="w-full bg-[#121315] border border-white/[0.08] rounded-xl px-3.5 py-2 text-white outline-none focus:border-emerald-500/50 text-xs transition"
              />
            </div>

            {/* Custom System Prompt Setting */}
            <div className="space-y-1.5">
              <label className="font-medium text-white text-xs">System Prompt</label>
              <textarea
                value={systemPrompt}
                onChange={(e) => setSystemPrompt(e.target.value)}
                rows={3}
                placeholder="Set system instructions for Mimir..."
                className="w-full bg-[#121315] border border-white/[0.08] rounded-xl p-3 text-white outline-none focus:border-emerald-500/50 text-xs transition resize-none"
              />
            </div>

            {/* Memory Section with Add, List, and Export */}
            <div className="space-y-2 pt-2 border-t border-white/[0.06]">
              <div className="flex items-center justify-between">
                <label className="font-medium text-white text-xs">Memory</label>
                <button
                  type="button"
                  onClick={handleExportMemories}
                  className="flex items-center gap-1.5 text-[11px] text-[#8e8e93] hover:text-white px-2.5 py-1 rounded-lg bg-white/[0.04] hover:bg-white/[0.08] transition"
                  title="Export saved memories"
                >
                  <Download className="w-3 h-3" />
                  <span>Export Memory</span>
                </button>
              </div>

              {/* Add Memory Input Row */}
              <div className="flex gap-2">
                <input
                  type="text"
                  value={newMemoryInput}
                  onChange={(e) => setNewMemoryInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      handleAddMemory();
                    }
                  }}
                  placeholder="Add memory..."
                  className="flex-1 bg-[#121315] border border-white/[0.08] rounded-xl px-3.5 py-2 text-white outline-none focus:border-emerald-500/50 text-xs transition"
                />
                <button
                  type="button"
                  onClick={handleAddMemory}
                  className="px-3.5 py-2 rounded-xl bg-white/[0.08] hover:bg-white/[0.14] text-xs font-medium text-white transition"
                >
                  + Add
                </button>
              </div>

              {/* Saved Memories List */}
              {memories.length > 0 ? (
                <div className="space-y-1.5 max-h-36 overflow-y-auto pr-1 scrollbar-thin">
                  {memories.map((mem, idx) => (
                    <div
                      key={idx}
                      className="flex items-center justify-between px-3 py-1.5 rounded-lg bg-[#121315] border border-white/[0.05] text-xs text-[#c4c7c5]"
                    >
                      <span className="truncate pr-2">{mem}</span>
                      <button
                        type="button"
                        onClick={() => handleDeleteMemory(idx)}
                        className="text-[#8e8e93] hover:text-red-400 p-0.5 transition"
                        title="Delete memory"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="text-[11px] text-[#8e8e93]/60 italic py-1">
                  No memories saved yet.
                </div>
              )}
            </div>

            {/* Actions */}
            <div className="flex items-center justify-end pt-3">
              <div className="flex items-center gap-2">
                {savedSettingsNotice && (
                  <span className="text-emerald-400 text-xs font-medium animate-pulse">
                    Saved!
                  </span>
                )}
                <button
                  type="button"
                  onClick={handleSaveSettings}
                  className="px-5 py-2 rounded-full bg-white text-black hover:bg-neutral-200 font-medium text-xs transition"
                >
                  Save Preferences
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
