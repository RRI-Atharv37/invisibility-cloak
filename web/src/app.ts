// The demo's state machine: landing, camera, background, colour advice, calibration, live.

import { openCamera, type CameraFailure } from "./camera";
import { type ColorAdvice, modelBackgroundLeak, rankClothColors } from "./color/advisor";
import { CalibrationSession } from "./color/calibrate";
import { CAP, PROC } from "./frame";
import { createGl, type GlEnv } from "./gl/context";
import { DEBUG_LABELS } from "./passes/debugGrid";
import { createPerfHud } from "./perf";
import { createPipeline, type Pipeline, type PipelineOptions } from "./pipeline";
import { capturePlate, type PlateImage } from "./plate/capture";
import { download, pickRecorderMime, type Recorder, saveStill, startRecording } from "./record";
import { createPersonSegmenter, type PersonSegmenter } from "./segmenter";
import { loadSettings, saveSettings } from "./settings";
import { createTierController } from "./tiers";
import { type ControlActions, createToolbar } from "./ui/controls";
import { element } from "./ui/dom";
import { landing } from "./ui/landing";
import {
  advisorCard,
  calibrationPrompt,
  cameraError,
  countdown,
  progressPrompt,
  type ProgressPrompt,
  waiting,
} from "./ui/prompts";
import { createToaster } from "./ui/toast";

const COUNTDOWN_SECONDS = 3;
const PLATE_FRAMES = 15;
const PLATE_INTERVAL_MS = 100;
const LEAK_WARNING = 0.005; // fraction of the background the model mistakes for cloth
const LOW_PROC = { width: 480, height: 270 };

type Stage =
  | { name: "preview" }
  | { name: "calibrating"; session: CalibrationSession; prompt: ProgressPrompt }
  | { name: "live" };

/** Everything that exists only while the camera is running. */
interface CameraSession {
  video: HTMLVideoElement;
  stream: MediaStream;
  pipeline: Pipeline;
  segmenter: Promise<PersonSegmenter | null>;
  person: PersonSegmenter | null;
  plate: PlateImage | null;
  stage: Stage;
  recording: { recorder: Recorder; startedMs: number; shownSeconds: number } | null;
  presentedFrames: number | null; // the camera's frame counter at the last callback
}

export function startApp(root: HTMLElement): void {
  const debugMode = new URLSearchParams(location.search).has("debug");
  const canvas = element("canvas", { width: String(CAP.width), height: String(CAP.height) });
  canvas.hidden = true;
  const labels = element(
    "div",
    { class: "labels" },
    ...DEBUG_LABELS.map((label) => element("span", {}, label)),
  );
  labels.hidden = true;
  const screen = element("div", { class: "layer" });
  const stageNode = element("div", { class: "stage" }, canvas, labels, screen);
  root.append(stageNode);
  const toast = createToaster(stageNode);
  const perf = createPerfHud(stageNode, debugMode);
  const mime = pickRecorderMime();

  const settings = loadSettings();
  // What is running now. The tier controller can switch the guard off without changing the
  // saved choice.
  const options: PipelineOptions = {
    cleanup: true,
    temporal: true,
    refine: true,
    despill: true,
    guard: settings.guard,
    photometric: true,
    cinematic: settings.cinematic,
    debug: false,
  };

  let env: GlEnv | null = null;
  let camera: CameraSession | null = null;
  let guardUnavailable: string | null = "The person model is still loading";
  // Bumped whenever the user moves on, so that an older countdown or capture gives up.
  let flow = 0;

  const show = (...nodes: HTMLElement[]) => {
    screen.replaceChildren(...nodes);
  };

  const tiers = createTierController((tier) => {
    // Without a segmenter the guard is not running, so there is nothing to give up.
    if (tier === "T0" && options.guard && guardUnavailable === null) {
      options.guard = false;
      toast("Person guard turned off to keep up — you can turn it back on");
      refreshToolbar();
    } else if (tier === "T0-low") {
      camera?.pipeline.setProcSize(LOW_PROC.width, LOW_PROC.height);
      toast("Lowered the processing resolution to keep up");
    }
  });

  const actions: ControlActions = {
    cinematic: () => {
      options.cinematic = settings.cinematic = !options.cinematic;
      saveSettings(settings);
      refreshToolbar();
    },
    guard: () => {
      if (guardUnavailable) {
        toast(guardUnavailable);
        return;
      }
      options.guard = settings.guard = !options.guard;
      saveSettings(settings);
      if (options.guard) {
        tiers.reset();
        camera?.pipeline.setProcSize(PROC.width, PROC.height);
      }
      refreshToolbar();
    },
    debug: () => {
      options.debug = !options.debug;
      labels.hidden = !options.debug;
      refreshToolbar();
    },
    still: () => {
      stillRequested = true;
    },
    record: mime
      ? () => {
          if (!camera) return;
          if (camera.recording) {
            void stopRecording(camera);
          } else {
            camera.recording = {
              recorder: startRecording(canvas, mime),
              startedMs: performance.now(),
              shownSeconds: 0,
            };
          }
          refreshToolbar();
        }
      : null,
    recalibrate: () => {
      if (camera) void adviseColour(camera);
    },
    newBackground: () => {
      if (camera) void captureBackground(camera);
    },
    tolerance: (kScale) => {
      settings.kScale = kScale;
      saveSettings(settings);
      camera?.pipeline.setTolerance(kScale);
    },
  };
  const toolbar = createToolbar(actions);
  let stillRequested = false;

  function refreshToolbar(): void {
    toolbar.update({
      cinematic: options.cinematic,
      guard: options.guard,
      guardUnavailable,
      debug: options.debug,
      recordedSeconds: camera?.recording?.shownSeconds ?? null,
      kScale: settings.kScale,
    });
  }

  async function stopRecording(session: CameraSession): Promise<void> {
    const recording = session.recording;
    if (!recording || !mime) return;
    session.recording = null;
    refreshToolbar();
    const clip = await recording.recorder.stop();
    download(clip, mime.startsWith("video/mp4") ? "mp4" : "webm");
  }

  /** Leaves the live view for one of the setup steps. Returns this step's flow number. */
  function beginSetup(session: CameraSession): number {
    void stopRecording(session);
    session.stage = { name: "preview" };
    options.debug = false;
    labels.hidden = true;
    stillRequested = false;
    return ++flow;
  }

  async function startCamera(): Promise<void> {
    const mine = ++flow;
    show(waiting("Waiting for camera permission…"));
    const result = await openCamera();
    if (mine !== flow) return;
    if (!result.ok) {
      show(cameraError(result.reason, () => void startCamera()));
      return;
    }
    if (!env) return;
    // The new pipeline starts at full size with the saved guard setting; the tier state of the
    // last session would never step it down again.
    tiers.reset();
    options.guard = settings.guard;
    let pipeline: Pipeline;
    try {
      pipeline = createPipeline(env, perf);
    } catch (error) {
      // A shader or render target the GPU refuses; the camera is not needed any more.
      if (!(error instanceof Error)) throw error;
      warnInDebug(error);
      result.stream.getTracks().forEach((track) => {
        track.stop();
      });
      show(cameraError("other", () => void startCamera()));
      return;
    }
    canvas.hidden = false;
    const session: CameraSession = {
      video: result.video,
      stream: result.stream,
      pipeline,
      segmenter: createPersonSegmenter(env),
      person: null,
      plate: null,
      stage: { name: "preview" },
      recording: null,
      presentedFrames: null,
    };
    camera = session;
    guardUnavailable = "The person model is still loading";
    perf.note("targets", env.floatTargets === "none" ? "8-bit mode" : env.floatTargets);
    for (const track of session.stream.getVideoTracks()) {
      track.addEventListener("ended", () => {
        endCamera("other");
      });
    }
    void session.segmenter.then((segmenter) => {
      if (camera !== session) {
        segmenter?.dispose();
        return;
      }
      session.person = segmenter;
      pipeline.setSegmenter(segmenter);
      guardUnavailable = segmenter ? null : "Person guard is not available in this browser";
      perf.note("segmenter", segmenter?.delegate ?? "unavailable");
      if (!segmenter) toast("Person guard unavailable");
      refreshToolbar();
    });
    schedule(session);
    await captureBackground(session);
  }

  function endCamera(reason: CameraFailure): void {
    const session = camera;
    if (!session) return;
    void stopRecording(session);
    camera = null;
    flow++;
    session.stream.getTracks().forEach((track) => {
      track.stop();
    });
    session.video.srcObject = null;
    session.pipeline.dispose();
    session.person?.dispose();
    canvas.hidden = true;
    labels.hidden = true;
    show(cameraError(reason, () => void startCamera()));
  }

  async function captureBackground(session: CameraSession): Promise<void> {
    const mine = beginSetup(session);
    const count = countdown();
    show(count.node);
    for (let seconds = COUNTDOWN_SECONDS; seconds > 0; seconds--) {
      count.show(seconds);
      await new Promise((resolve) => setTimeout(resolve, 1000));
      if (mine !== flow) return;
    }
    const capturing = progressPrompt("Capturing the background…");
    show(capturing.node);
    try {
      const plate = await capturePlate(session.video, PLATE_FRAMES, PLATE_INTERVAL_MS, (p) => {
        capturing.update(p);
      });
      if (mine !== flow) return;
      session.plate = plate;
      session.pipeline.setPlate(plate);
    } catch (error) {
      if (!(error instanceof Error)) throw error;
      failSetup(mine, error);
      return;
    }
    await adviseColour(session);
  }

  /** A setup step failed: offer a fresh start, unless the user has already moved on. */
  function failSetup(step: number, error: Error): void {
    warnInDebug(error);
    if (step === flow) endCamera("other");
  }

  function warnInDebug(error: Error): void {
    if (debugMode) console.warn(error);
  }

  /** Where the plate shows a person, if the segmenter is there to say. */
  function personInPlate(session: CameraSession): Float32Array | null {
    if (!session.person || !session.plate) return null;
    const { rgba, width, height } = session.plate;
    session.person.segment(new ImageData(rgba, width, height), {
      x: 0,
      y: 0,
      width: 1,
      height: 1,
    });
    return session.person.read();
  }

  async function adviseColour(session: CameraSession): Promise<void> {
    const mine = beginSetup(session);
    show(waiting("Looking at your background…"));
    let advice: ColorAdvice[];
    try {
      await session.segmenter;
      if (mine !== flow || !session.plate) return;
      advice = rankClothColors(session.plate, personInPlate(session));
    } catch (error) {
      if (!(error instanceof Error)) throw error;
      failSetup(mine, error);
      return;
    }
    show(
      advisorCard(advice, () => {
        calibrate(session);
      }),
    );
  }

  function calibrate(session: CameraSession): void {
    flow++;
    const prompt = calibrationPrompt();
    session.stage = { name: "calibrating", session: new CalibrationSession(), prompt };
    show(prompt.node);
  }

  function finishCalibration(session: CameraSession, calibration: CalibrationSession): void {
    const model = calibration.finish();
    if (!model) {
      toast("Not enough cloth in the box — try again");
      calibrate(session);
      return;
    }
    model.kScale = settings.kScale;
    session.pipeline.setModel(model);
    session.pipeline.reset();
    if (session.plate) {
      const leak = modelBackgroundLeak(model, session.plate, personInPlate(session));
      if (leak > LEAK_WARNING) toast("Parts of your background match this cloth");
    }
    session.stage = { name: "live" };
    refreshToolbar();
    show(toolbar.node);
  }

  function schedule(session: CameraSession): void {
    const next = (now: number, metadata?: VideoFrameCallbackMetadata) => {
      if (camera !== session) return;
      // The counter rises by more than 1 only when the page was too slow to take every frame.
      let skipped: boolean | null = null;
      if (metadata) {
        skipped =
          session.presentedFrames !== null && metadata.presentedFrames - session.presentedFrames > 1;
        session.presentedFrames = metadata.presentedFrames;
      }
      try {
        renderFrame(session, now, skipped);
      } catch (error) {
        // The one place a frame can fail (the segmenter, a pass, a resize of the targets).
        // Scheduling the next frame would repeat the failure or freeze on the last picture.
        if (!(error instanceof Error)) throw error;
        warnInDebug(error);
        endCamera("other");
        return;
      }
      schedule(session);
    };
    // Fires once per camera frame; the animation frame fallback may repeat one.
    if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
      session.video.requestVideoFrameCallback(next);
    } else {
      requestAnimationFrame(next);
    }
  }

  function renderFrame(session: CameraSession, now: number, skipped: boolean | null): void {
    const { stage, video, pipeline, recording } = session;
    perf.frame(now);
    if (stage.name !== "live") {
      pipeline.preview(video);
      if (stage.name === "calibrating") {
        stage.session.add(video, now);
        stage.prompt.update(stage.session.progress);
        if (stage.session.progress >= 1) finishCalibration(session, stage.session);
      }
      return;
    }
    pipeline.render(video, now, options);
    tiers.frame(now, skipped);
    if (stillRequested) {
      stillRequested = false;
      saveStill(canvas).catch((error: unknown) => {
        toast(error instanceof Error ? error.message : "The picture could not be saved");
      });
    }
    if (recording) {
      const seconds = Math.floor((performance.now() - recording.startedMs) / 1000);
      if (seconds !== recording.shownSeconds) {
        recording.shownSeconds = seconds;
        refreshToolbar();
      }
    }
    if (debugMode && env) {
      const error = env.gl.getError();
      if (error !== env.gl.NO_ERROR) console.warn(`WebGL error ${error}`);
    }
  }

  const shortcuts: Record<string, (() => void) | null> = {
    c: actions.cinematic,
    g: actions.guard,
    d: actions.debug,
    s: actions.still,
    r: actions.record,
  };
  // Switches for single stages, for comparing their effect with ?debug.
  const stageKeys: Record<string, "cleanup" | "temporal" | "refine" | "despill" | "photometric"> = {
    "1": "cleanup",
    "2": "temporal",
    "3": "refine",
    "4": "despill",
    "6": "photometric",
  };

  document.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey || event.repeat || root.hidden) return;
    const key = event.key.toLowerCase();
    if (key === "h") {
      perf.toggle();
      return;
    }
    if (camera?.stage.name !== "live") return;
    const stage = stageKeys[key];
    if (debugMode && stage) {
      options[stage] = !options[stage];
      toast(`${stage} ${options[stage] ? "on" : "off"}`);
      return;
    }
    shortcuts[key]?.();
  });

  canvas.addEventListener("webglcontextlost", () => {
    flow++;
    // Saves what was recorded so far; the recorder does not need the lost context.
    if (camera) void stopRecording(camera);
    camera?.stream.getTracks().forEach((track) => {
      track.stop();
    });
    camera = null;
    show(waiting("The graphics driver reset. Reload the page to start again."));
  });

  env = createGl(canvas);
  show(landing(env ? () => void startCamera() : null));
}
