import type { QuerySettingsConfig, RecentQueryEntry, ThemeMode } from "@/types/api";

const THEME_KEY = "scholarrag.theme";
const SETTINGS_KEY = "scholarrag.query_settings";
const HISTORY_KEY = "scholarrag.recent_queries";
const MAX_HISTORY_ITEMS = 12;

export const DEFAULT_QUERY_SETTINGS: QuerySettingsConfig = {
  top_k: 10,
  enable_rerank: false,
  max_context_tokens: 3200,
};

export function loadStoredTheme(): ThemeMode {
  try {
    const val = localStorage.getItem(THEME_KEY);
    return val === "light" || val === "dark" ? val : "dark";
  } catch {
    return "dark";
  }
}

export function saveStoredTheme(theme: ThemeMode): void {
  try {
    localStorage.setItem(THEME_KEY, theme);
  } catch {
    // Ignore storage quota or private browsing errors
  }
}

export function loadQuerySettings(): QuerySettingsConfig {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    if (!raw) return DEFAULT_QUERY_SETTINGS;
    const parsed = JSON.parse(raw) as Partial<QuerySettingsConfig>;
    return {
      top_k: clampInt(parsed.top_k, 3, 20, DEFAULT_QUERY_SETTINGS.top_k),
      enable_rerank: Boolean(parsed.enable_rerank),
      max_context_tokens: clampInt(
        parsed.max_context_tokens,
        1200,
        4800,
        DEFAULT_QUERY_SETTINGS.max_context_tokens
      ),
    };
  } catch {
    return DEFAULT_QUERY_SETTINGS;
  }
}

export function saveQuerySettings(settings: QuerySettingsConfig): void {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
  } catch {
    // Ignore storage errors
  }
}

export function loadRecentQueries(): RecentQueryEntry[] {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as RecentQueryEntry[]) : [];
  } catch {
    return [];
  }
}

export function saveRecentQueries(entries: RecentQueryEntry[]): void {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(entries.slice(0, MAX_HISTORY_ITEMS)));
  } catch {
    // Ignore storage errors (e.g. quota exceeded)
  }
}

function clampInt(value: unknown, min: number, max: number, fallback: number): number {
  if (typeof value !== "number" || Number.isNaN(value)) return fallback;
  return Math.min(max, Math.max(min, Math.round(value)));
}
