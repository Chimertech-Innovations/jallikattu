import { useEffect, useRef, useState } from "react";
import { ProgressState } from "@/types/api";

export function useSessionProgressWs(sessionId: string | undefined, enabled: boolean) {
  const [progress, setProgress] = useState<ProgressState | null>(null);
  const [connected, setConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    if (!sessionId || !enabled) {
      setConnected(false);
      return;
    }

    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const host = window.location.host;
    const rawApiBase = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/+$/, "");
    const derivedWsBase = rawApiBase
      ? rawApiBase.replace(/^https:/i, "wss:").replace(/^http:/i, "ws:")
      : `${protocol}//${host}`;
    const wsBase = (import.meta.env.VITE_WS_BASE_URL || derivedWsBase).replace(/\/+$/, "");
    const url = `${wsBase}/ws/sessions/${encodeURIComponent(sessionId)}/progress`;

    const ws = new WebSocket(url);
    wsRef.current = ws;

    ws.onopen = () => setConnected(true);
    ws.onclose = () => setConnected(false);
    ws.onerror = () => setConnected(false);
    ws.onmessage = (evt) => {
      try {
        const data = JSON.parse(evt.data) as ProgressState;
        setProgress(data);
      } catch {
        // Ignore malformed payload
      }
    };

    const ping = window.setInterval(() => {
      if (ws.readyState === WebSocket.OPEN) {
        ws.send("ping");
      }
    }, 15_000);

    return () => {
      window.clearInterval(ping);
      ws.close();
      wsRef.current = null;
    };
  }, [sessionId, enabled]);

  return { progress, connected };
}
