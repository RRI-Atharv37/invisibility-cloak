import { button, element } from "./dom";

const STEPS = [
  "Step out of the picture for three seconds while it learns your background.",
  "Hold your cloth in the box. A plain, bright colour works best.",
  "Throw it over your shoulders.",
];

/** `onStart` is null when the browser lacks WebGL2. */
export function landing(onStart: (() => void) | null): HTMLElement {
  const start = onStart
    ? button("Start camera", onStart, "primary")
    : element(
        "p",
        { class: "warning" },
        "This demo needs WebGL2, which this browser does not provide.",
      );
  const link = (href: string, text: string) => element("a", { href }, text);
  return element(
    "section",
    { class: "screen landing" },
    element("h1", {}, "Invisibility Cloak"),
    element(
      "p",
      {},
      "Hold up a cloth, and the camera sees straight through it. Everything runs in your " +
        "browser — no video leaves your device.",
    ),
    element("ol", {}, ...STEPS.map((step) => element("li", {}, step))),
    start,
    element(
      "footer",
      {},
      link("#/privacy", "Privacy"),
      link("#/cookies", "Cookies"),
      link("#/terms", "Terms"),
      link("https://github.com/RRI-Atharv37/invisibility-cloak", "Source"),
    ),
  );
}
