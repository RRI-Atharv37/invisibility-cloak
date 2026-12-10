// The only thing the demo stores. legal/COOKIES.md lists this key and these three values.
const KEY = "cloak.settings.v1";

export interface Settings {
  cinematic: boolean;
  guard: boolean;
  kScale: number;
}

export const K_SCALE_RANGE = { min: 1, max: 4 };
const DEFAULTS: Settings = { cinematic: false, guard: true, kScale: 2 };

export function loadSettings(): Settings {
  let stored: unknown;
  try {
    stored = JSON.parse(localStorage.getItem(KEY) ?? "null");
  } catch (error) {
    // SyntaxError: someone else's value. DOMException: storage is blocked.
    if (!(error instanceof SyntaxError || error instanceof DOMException)) throw error;
    return { ...DEFAULTS };
  }
  if (typeof stored !== "object" || stored === null) return { ...DEFAULTS };
  const { cinematic, guard, kScale } = stored as Record<string, unknown>;
  return {
    cinematic: typeof cinematic === "boolean" ? cinematic : DEFAULTS.cinematic,
    guard: typeof guard === "boolean" ? guard : DEFAULTS.guard,
    kScale:
      typeof kScale === "number" && Number.isFinite(kScale)
        ? Math.min(Math.max(kScale, K_SCALE_RANGE.min), K_SCALE_RANGE.max)
        : DEFAULTS.kScale,
  };
}

export function saveSettings({ cinematic, guard, kScale }: Settings): void {
  try {
    localStorage.setItem(KEY, JSON.stringify({ cinematic, guard, kScale }));
  } catch (error) {
    // Storage can be full or blocked; the settings then last for this visit only.
    if (!(error instanceof DOMException)) throw error;
  }
}
