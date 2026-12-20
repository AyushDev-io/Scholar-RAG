import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

const SUPERSCRIPT_MAP: Record<string, string> = {
  "0": "⁰",
  "1": "¹",
  "2": "²",
  "3": "³",
  "4": "⁴",
  "5": "⁵",
  "6": "⁶",
  "7": "⁷",
  "8": "⁸",
  "9": "⁹",
};

/** Cleans simple inline LaTeX math tokens (e.g. "C$^2$-Routing" -> "C²-Routing") in paper titles. */
export function formatPaperTitle(title: string): string {
  return title
    .replace(/\$\^\{?([0-9])\}?\$/g, (_, d: string) => SUPERSCRIPT_MAP[d] ?? `^${d}`)
    .replace(/\$([^$]+)\$/g, "$1");
}
