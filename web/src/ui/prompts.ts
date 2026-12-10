import { CALIBRATION_BOX } from "../color/calibrate";
import type { ColorAdvice } from "../color/advisor";
import type { CameraFailure } from "../camera";
import { CAP } from "../frame";
import { button, element } from "./dom";

const CAMERA_ERRORS: Record<CameraFailure, string> = {
  denied: "Camera access was blocked. Allow it in the address bar, then try again.",
  notfound: "No camera found.",
  inuse: "The camera is in use by another app.",
  insecure: "The camera needs a secure (https) page.",
  other: "The camera could not be started.",
};

export function waiting(message: string): HTMLElement {
  return element("section", { class: "screen" }, element("p", { role: "status" }, message));
}

export function cameraError(reason: CameraFailure, retry: () => void): HTMLElement {
  return element(
    "section",
    { class: "screen" },
    element("p", { role: "alert" }, CAMERA_ERRORS[reason]),
    button("Try again", retry, "primary"),
  );
}

export function countdown(): { node: HTMLElement; show(seconds: number): void } {
  const number = element("p", { class: "count", "aria-live": "assertive" });
  const node = element(
    "section",
    { class: "prompt" },
    number,
    element("p", {}, "Step out of the frame"),
  );
  return {
    node,
    show: (seconds) => {
      number.textContent = String(seconds);
    },
  };
}

export interface ProgressPrompt {
  node: HTMLElement;
  update: (progress: number) => void;
}

export function progressPrompt(message: string): ProgressPrompt {
  const bar = element("progress", { max: "1", value: "0", "aria-label": message });
  return {
    node: element("section", { class: "prompt" }, element("p", {}, message), bar),
    update: (progress) => {
      bar.value = progress;
    },
  };
}

/** The box to hold the cloth in, with a progress bar underneath. */
export function calibrationPrompt(): ProgressPrompt {
  const prompt = progressPrompt("Hold your cloth so it fills the box");
  const { x, y, width, height } = CALIBRATION_BOX;
  const box = element("div", { class: "box" });
  const percent = (value: number, of: number) => `${(100 * value) / of}%`;
  // Mirrored, like the picture behind it.
  box.style.left = percent(CAP.width - x - width, CAP.width);
  box.style.top = percent(y, CAP.height);
  box.style.width = percent(width, CAP.width);
  box.style.height = percent(height, CAP.height);
  return { node: element("div", { class: "overlay" }, box, prompt.node), update: prompt.update };
}

export function advisorCard(advice: ColorAdvice[], onContinue: () => void): HTMLElement {
  const swatches = advice.map(({ name, css, verdict }) => {
    const swatch = element("span", { class: "swatch" });
    swatch.style.background = css;
    return element(
      "li",
      {},
      swatch,
      element("span", {}, name),
      element("span", { class: `verdict ${verdict}` }, verdict),
    );
  });
  return element(
    "section",
    { class: "screen card" },
    element("h2", {}, "Which cloth will work here"),
    element("p", {}, "Colours that are rare in your background hide most cleanly."),
    element("ul", { class: "swatches" }, ...swatches),
    button("Continue", onContinue, "primary"),
  );
}
