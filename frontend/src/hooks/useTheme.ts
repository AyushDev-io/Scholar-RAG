import { useCallback, useEffect, useState } from "react";
import { loadStoredTheme, saveStoredTheme } from "@/services/storage";
import type { ThemeMode } from "@/types/api";

export function useTheme() {
  const [theme, setThemeState] = useState<ThemeMode>(() => loadStoredTheme());

  useEffect(() => {
    const root = document.documentElement;
    root.classList.remove("light", "dark");
    root.classList.add(theme);
    saveStoredTheme(theme);
  }, [theme]);

  const setTheme = useCallback((next: ThemeMode) => {
    setThemeState(next);
  }, []);

  const toggleTheme = useCallback(() => {
    setThemeState((prev) => (prev === "dark" ? "light" : "dark"));
  }, []);

  return { theme, setTheme, toggleTheme };
}
