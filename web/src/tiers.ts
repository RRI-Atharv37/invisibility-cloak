// Steps quality down when frames run long. It never steps back up by itself, which would make
// it oscillate.

export type Tier = "T1" | "T0" | "T0-low";

const WINDOW_FRAMES = 60;
const SLOW_MS = 40;
const SLOW_FOR_MS = 2000;
const NEXT: Record<Tier, Tier | null> = { T1: "T0", T0: "T0-low", "T0-low": null };

export interface TierController {
  /**
   * Call once per processed frame. `skipped` says whether camera frames arrived that the page
   * did not render (true), or every one was rendered so that a long interval is the camera's
   * doing (false); null when the browser cannot tell.
   */
  frame(now: number, skipped: boolean | null): void;
  /** Back to the top tier with a clean timing history. */
  reset(): void;
}

export function createTierController(onChange: (tier: Tier) => void): TierController {
  let tier: Tier = "T1";
  let intervals: number[] = [];
  let last: number | null = null;
  let slowSince: number | null = null;

  const clear = () => {
    intervals = [];
    last = null;
    slowSince = null;
  };

  return {
    frame(now, skipped) {
      // A dim room makes webcams deliver 15 fps; that is no reason to lower the quality.
      if (last !== null) intervals.push(skipped === false ? 0 : now - last);
      last = now;
      if (intervals.length > WINDOW_FRAMES) intervals.shift();
      if (intervals.length < WINDOW_FRAMES) return;
      const median = [...intervals].sort((a, b) => a - b)[WINDOW_FRAMES >> 1] ?? 0;
      if (median <= SLOW_MS) {
        slowSince = null;
        return;
      }
      slowSince ??= now;
      const next = NEXT[tier];
      if (next && now - slowSince >= SLOW_FOR_MS) {
        tier = next;
        clear();
        onChange(tier);
      }
    },
    reset() {
      tier = "T1";
      clear();
    },
  };
}
