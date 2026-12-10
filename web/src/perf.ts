const WINDOW = 60;
const REFRESH_EVERY_N_FRAMES = 15;

export interface PerfHud {
  toggle(): void;
  /** Times the CPU side of one section; the GPU may still be working when it returns. */
  time(section: string, work: () => void): void;
  frame(now: number): void;
  note(key: string, text: string): void;
}

export function createPerfHud(root: HTMLElement, open: boolean): PerfHud {
  const panel = document.createElement("pre");
  panel.className = "hud";
  panel.hidden = !open;
  root.append(panel);
  const sections = new Map<string, number[]>();
  const notes = new Map<string, string>();
  const intervals: number[] = [];
  let last: number | null = null;
  let count = 0;

  const median = (values: number[]) => [...values].sort((a, b) => a - b)[values.length >> 1] ?? 0;
  const push = (values: number[], value: number) => {
    values.push(value);
    if (values.length > WINDOW) values.shift();
  };

  return {
    toggle() {
      panel.hidden = !panel.hidden;
    },
    time(section, work) {
      const start = performance.now();
      work();
      let values = sections.get(section);
      if (!values) {
        values = [];
        sections.set(section, values);
      }
      push(values, performance.now() - start);
    },
    frame(now) {
      if (last !== null) push(intervals, now - last);
      last = now;
      if (panel.hidden || ++count % REFRESH_EVERY_N_FRAMES !== 0) return;
      const interval = median(intervals);
      const lines = [`${interval > 0 ? (1000 / interval).toFixed(1) : "-"} fps`];
      for (const [name, values] of sections) {
        lines.push(`${name.padEnd(12)}${median(values).toFixed(1).padStart(6)} ms`);
      }
      lines.push("CPU time; GPU time not measured", ...[...notes].map(([k, v]) => `${k}: ${v}`));
      panel.textContent = lines.join("\n");
    },
    note(key, text) {
      notes.set(key, text);
    },
  };
}
