import { K_SCALE_RANGE } from "../settings";
import { button, element } from "./dom";

export interface ControlActions {
  cinematic: () => void;
  guard: () => void;
  debug: () => void;
  still: () => void;
  /** Null where the browser cannot record, which hides the button. */
  record: (() => void) | null;
  recalibrate: () => void;
  newBackground: () => void;
  tolerance: (kScale: number) => void;
}

export interface ControlState {
  cinematic: boolean;
  guard: boolean;
  /** Why the guard cannot be used, or null when it can. */
  guardUnavailable: string | null;
  debug: boolean;
  /** Seconds recorded so far, or null when not recording. */
  recordedSeconds: number | null;
  kScale: number;
}

export function createToolbar(actions: ControlActions) {
  const cinematic = button("Cinematic", actions.cinematic);
  const guard = button("Person guard", actions.guard);
  const debug = button("Debug", actions.debug);
  const record = actions.record ? button("Record", actions.record) : null;
  const slider = element("input", {
    type: "range",
    min: String(K_SCALE_RANGE.min),
    max: String(K_SCALE_RANGE.max),
    step: "0.1",
  });
  slider.addEventListener("input", () => {
    actions.tolerance(slider.valueAsNumber);
  });
  const more = element(
    "details",
    {},
    element("summary", {}, "More"),
    element("label", { class: "popover" }, "Colour tolerance", slider),
  );
  const node = element(
    "div",
    { class: "toolbar", role: "toolbar", "aria-label": "Cloak controls" },
    cinematic,
    guard,
    debug,
    button("Still", actions.still),
    ...(record ? [record] : []),
    button("Recalibrate", actions.recalibrate),
    button("New background", actions.newBackground),
    more,
  );

  return {
    node,
    update(state: ControlState): void {
      cinematic.setAttribute("aria-pressed", String(state.cinematic));
      guard.setAttribute("aria-pressed", String(state.guard && !state.guardUnavailable));
      guard.disabled = state.guardUnavailable !== null;
      guard.title = state.guardUnavailable ?? "";
      debug.setAttribute("aria-pressed", String(state.debug));
      slider.value = String(state.kScale);
      if (record) {
        const seconds = state.recordedSeconds;
        record.textContent =
          seconds === null
            ? "Record"
            : `Stop ${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
      }
    },
  };
}
