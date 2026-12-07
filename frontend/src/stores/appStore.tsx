import React, { createContext, useContext, useEffect, useState } from "react";
import { AnalysisConfiguration } from "@/types/api";
import { defaultAnalysisConfiguration } from "@/utils/format";

interface AppStoreContextValue {
  darkMode: boolean;
  toggleDarkMode: () => void;
  defaultConfig: AnalysisConfiguration;
  setDefaultConfig: React.Dispatch<React.SetStateAction<AnalysisConfiguration>>;
  seekRequest: { sessionId: string; timestamp: number } | null;
  requestSeek: (sessionId: string, timestamp: number) => void;
  clearSeekRequest: () => void;
}

const AppStoreContext = createContext<AppStoreContextValue | null>(null);

const CONFIG_STORAGE_KEY = "jallikattu_ai_default_config_v3";
const THEME_STORAGE_KEY = "jallikattu_ai_theme";

export function AppStoreProvider({ children }: { children: React.ReactNode }) {
  const [darkMode, setDarkMode] = useState<boolean>(() => {
    return localStorage.getItem(THEME_STORAGE_KEY) === "dark";
  });

  const [defaultConfig, setDefaultConfig] = useState<AnalysisConfiguration>(() => {
    try {
      const saved = localStorage.getItem(CONFIG_STORAGE_KEY);
      if (saved) {
        return { ...defaultAnalysisConfiguration(), ...JSON.parse(saved) };
      }
    } catch {
      // Ignore parse errors
    }
    return defaultAnalysisConfiguration();
  });

  const [seekRequest, setSeekRequest] = useState<{ sessionId: string; timestamp: number } | null>(
    null
  );

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) {
      root.classList.add("dark");
      localStorage.setItem(THEME_STORAGE_KEY, "dark");
    } else {
      root.classList.remove("dark");
      localStorage.setItem(THEME_STORAGE_KEY, "light");
    }
  }, [darkMode]);

  useEffect(() => {
    try {
      localStorage.setItem(CONFIG_STORAGE_KEY, JSON.stringify(defaultConfig));
    } catch {
      // Ignore storage quota errors
    }
  }, [defaultConfig]);

  const toggleDarkMode = () => setDarkMode((prev) => !prev);
  const requestSeek = (sessionId: string, timestamp: number) =>
    setSeekRequest({ sessionId, timestamp });
  const clearSeekRequest = () => setSeekRequest(null);

  return (
    <AppStoreContext.Provider
      value={{
        darkMode,
        toggleDarkMode,
        defaultConfig,
        setDefaultConfig,
        seekRequest,
        requestSeek,
        clearSeekRequest,
      }}
    >
      {children}
    </AppStoreContext.Provider>
  );
}

export function useAppStore(): AppStoreContextValue {
  const ctx = useContext(AppStoreContext);
  if (!ctx) {
    throw new Error("useAppStore must be used inside AppStoreProvider");
  }
  return ctx;
}
