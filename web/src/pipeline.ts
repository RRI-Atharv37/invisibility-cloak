// Runs the per-frame passes in order and owns the textures that live between them.

import type { ChromaModel } from "./color/chroma";
import { CAP, coverCrop, type Crop, PROC } from "./frame";
import type { GlEnv } from "./gl/context";
import { readTargetRGBA } from "./gl/reduce";
import {
  createPingPong,
  createTarget,
  createTexture,
  destroyTarget,
  type PingPong,
  type Target,
} from "./gl/target";
import { createChromaPass } from "./passes/chroma";
import { createCinematicPass } from "./passes/cinematic";
import { type CompositeInput, createCompositePass } from "./passes/composite";
import { createDebugGridPass } from "./passes/debugGrid";
import { createDownsamplePass } from "./passes/downsample";
import { createGuidedPass } from "./passes/guided";
import { createHysteresisPass } from "./passes/hysteresis";
import { createMirrorBlitPass } from "./passes/mirrorBlit";
import { createClosePass } from "./passes/morph";
import { createPhotometricPass } from "./passes/photometric";
import { createPlateUpdatePass } from "./passes/plateUpdate";
import { createTemporalPass } from "./passes/temporal";
import type { PerfHud } from "./perf";
import { type ColorTransform, fitColorTransform, IDENTITY } from "./photometric";
import type { PlateImage } from "./plate/capture";
import type { PersonSegmenter } from "./segmenter";

export interface PipelineOptions {
  cleanup: boolean;
  temporal: boolean;
  refine: boolean;
  despill: boolean;
  guard: boolean;
  photometric: boolean;
  cinematic: boolean;
  debug: boolean;
}

const SEGMENT_EVERY_N_FRAMES = 2;
const PLATE_UPDATE_EVERY_N_FRAMES = 2;
const AREA_EVERY_N_FRAMES = 10;
// Reading the samples back waits for the GPU, about 12 ms on an Intel UHD.
const FIT_EVERY_N_FRAMES = 3;
const AREA_WIDTH = 32;
const AREA_HEIGHT = 18;
const PRESENT_AREA = 0.005; // fraction of the frame the cloth must cover to count as there
const FADE_IN_FRAMES = 12;
const FADE_OUT_FRAMES = 8;

interface ProcTargets {
  frames: PingPong; // write: this frame; read: the previous one
  prob: Target;
  mask: PingPong;
  alpha: PingPong; // r: alpha, g: motion
  refined: Target;
  guided: ReturnType<typeof createGuidedPass> | null;
}

export function createPipeline(env: GlEnv, perf: PerfHud) {
  const { gl } = env;
  const downsample = createDownsamplePass(env);
  const chroma = createChromaPass(env);
  const hysteresis = createHysteresisPass(env);
  const close = createClosePass(env);
  const temporal = createTemporalPass(env);
  const photometric = createPhotometricPass(env);
  const composite = createCompositePass(env);
  const cinematic = createCinematicPass(env);
  const plateUpdate = createPlateUpdatePass(env);
  const mirrorBlit = createMirrorBlitPass(env);
  const debugGrid = createDebugGridPass(env);

  const videoTexture = createTexture(gl);
  const frame = createTarget(env, CAP.width, CAP.height, "rgba8");
  const plate = createPingPong(env, CAP.width, CAP.height, "rgba16f");
  const blended = createTarget(env, CAP.width, CAP.height, "rgba8");
  const shimmered = createTarget(env, CAP.width, CAP.height, "rgba8");
  const area = createTarget(env, AREA_WIDTH, AREA_HEIGHT, "rgba8");
  const areaPixels = new Float32Array(AREA_WIDTH * AREA_HEIGHT * 4);
  const blank = createTarget(env, 1, 1, "rgba8"); // stays black

  const createProcTargets = (width: number, height: number): ProcTargets => ({
    frames: createPingPong(env, width, height, "rgba8"),
    prob: createTarget(env, width, height, "r16f"),
    mask: createPingPong(env, width, height, "r16f"),
    alpha: createPingPong(env, width, height, "rgba16f"),
    refined: createTarget(env, width, height, "rgba16f"),
    // The guided filter's coefficients are signed, which 8-bit targets cannot hold.
    guided: env.floatTargets === "none" ? null : createGuidedPass(env, width, height),
  });
  const destroyProcTargets = (targets: ProcTargets) => {
    const { frames, prob, mask, alpha, refined, guided } = targets;
    for (const t of [frames.read, frames.write, mask.read, mask.write, alpha.read, alpha.write]) {
      destroyTarget(gl, t);
    }
    destroyTarget(gl, prob);
    destroyTarget(gl, refined);
    guided?.dispose();
  };

  let proc = createProcTargets(PROC.width, PROC.height);
  let model: ChromaModel | null = null;
  let segmenter: PersonSegmenter | null = null;
  let transform: ColorTransform = IDENTITY;
  let frameCount = 0;
  let hasHistory = false;
  let hasPerson = false;
  let cloakPresent = false;
  let presence = 0;

  const reset = () => {
    transform = IDENTITY;
    frameCount = 0;
    hasHistory = false;
    hasPerson = false;
    cloakPresent = false;
    presence = 0;
  };

  const cropOf = (video: HTMLVideoElement): Crop => {
    const crop = coverCrop(video);
    return {
      x: crop.x / video.videoWidth,
      y: crop.y / video.videoHeight,
      width: crop.width / video.videoWidth,
      height: crop.height / video.videoHeight,
    };
  };

  const upload = (video: HTMLVideoElement) => {
    // MediaPipe shares this context, so nothing about the unpack state can be assumed.
    gl.activeTexture(gl.TEXTURE0);
    gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.bindTexture(gl.TEXTURE_2D, videoTexture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);
    downsample.run(videoTexture, frame, cropOf(video));
  };

  const updatePresence = (alpha: WebGLTexture) => {
    if (frameCount % AREA_EVERY_N_FRAMES === 1) {
      downsample.run(alpha, area);
      readTargetRGBA(gl, area, areaPixels);
      let covered = 0;
      for (let i = 0; i < areaPixels.length; i += 4) if ((areaPixels[i] ?? 0) > 0.5) covered++;
      cloakPresent = covered > PRESENT_AREA * AREA_WIDTH * AREA_HEIGHT;
    }
    const step = cloakPresent ? 1 / FADE_IN_FRAMES : -1 / FADE_OUT_FRAMES;
    presence = Math.min(Math.max(presence + step, 0), 1);
  };

  return {
    reset,

    setPlate(image: PlateImage): void {
      const pixels = Float32Array.from(image.rgba, (v) => v / 255);
      for (const target of [plate.read, plate.write]) {
        gl.activeTexture(gl.TEXTURE0);
        gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
        gl.bindTexture(gl.TEXTURE_2D, target.tex);
        const { width, height } = image;
        if (target.format === "rgba8") {
          const bytes = new Uint8Array(image.rgba.buffer);
          gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, bytes);
        } else {
          gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RGBA, gl.FLOAT, pixels);
        }
      }
      reset();
    },

    setModel(next: ChromaModel): void {
      model = next;
    },

    /** Standard deviations of colour distance still counted as cloth. */
    setTolerance(kScale: number): void {
      if (model) model = { ...model, kScale };
    },

    setSegmenter(next: PersonSegmenter | null): void {
      segmenter = next;
    },

    setProcSize(width: number, height: number): void {
      if (proc.prob.w === width && proc.prob.h === height) return;
      destroyProcTargets(proc);
      proc = createProcTargets(width, height);
      hasHistory = false;
    },

    /** The plain mirrored camera, for the steps before the cloak is running. */
    preview(video: HTMLVideoElement): void {
      upload(video);
      mirrorBlit.run(frame.tex);
    },

    render(video: HTMLVideoElement, now: number, options: PipelineOptions): void {
      if (!model) return;
      const cloth = model;
      frameCount++;
      perf.time("upload", () => {
        upload(video);
        proc.frames.swap();
        downsample.run(frame.tex, proc.frames.write);
      });
      const current = proc.frames.write.tex;

      if (!options.guard) hasPerson = false;
      else if (segmenter && (!hasPerson || frameCount % SEGMENT_EVERY_N_FRAMES === 0)) {
        const active = segmenter;
        perf.time("person", () => {
          active.segment(video, cropOf(video));
        });
        hasPerson = true;
      }
      const person = hasPerson && segmenter ? segmenter.texture : null;

      perf.time("mask", () => {
        chroma.run(current, cloth, proc.prob);
        let mask = proc.prob.tex;
        if (options.cleanup) {
          hysteresis.run(proc.prob.tex, proc.mask);
          close.run(proc.mask);
          mask = proc.mask.read.tex;
        }
        temporal.run(
          {
            mask,
            frame: current,
            prevFrame: proc.frames.read.tex,
            person,
            smooth: options.temporal,
            reset: !hasHistory,
          },
          proc.alpha,
        );
        hasHistory = true;
      });

      let alpha = proc.alpha.read.tex;
      perf.time("refine", () => {
        if (options.refine && proc.guided) {
          proc.guided.run(alpha, current, proc.refined);
          alpha = proc.refined.tex;
        }
      });

      updatePresence(alpha);
      if (!options.photometric) {
        transform = IDENTITY;
      } else if (frameCount % FIT_EVERY_N_FRAMES === 0) {
        // Timed only on the frames it runs, so the HUD shows what one fit costs.
        perf.time("photometric", () => {
          const samples = photometric.run(current, plate.read.tex, alpha, person, proc.prob.tex);
          transform = fitColorTransform(samples, transform);
        });
      }

      let output = blended;
      perf.time("composite", () => {
        const input: CompositeInput = {
          frame: frame.tex,
          plate: plate.read.tex,
          alpha,
          presence,
          transform,
          despillDir: options.despill ? cloth.dir : [0, 0],
        };
        composite.run(input, blended);
        if (options.cinematic) {
          cinematic.run(blended.tex, input, now / 1000, shimmered);
          output = shimmered;
        }
        // Without a person map, someone standing still would be absorbed into the background.
        if (person && frameCount % PLATE_UPDATE_EVERY_N_FRAMES === 0) {
          plateUpdate.run(plate, frame.tex, alpha, person, proc.prob.tex, transform);
        }
      });

      perf.time("display", () => {
        if (options.debug) {
          debugGrid.run({
            frame: current,
            prob: proc.prob.tex,
            mask: alpha,
            person: person ?? blank.tex,
            plate: plate.read.tex,
            output: output.tex,
          });
        } else {
          mirrorBlit.run(output.tex);
        }
      });
    },

    dispose(): void {
      destroyProcTargets(proc);
      for (const t of [frame, plate.read, plate.write, blended, shimmered, area, blank]) {
        destroyTarget(gl, t);
      }
      gl.deleteTexture(videoTexture);
      for (const pass of [
        downsample,
        chroma,
        hysteresis,
        close,
        temporal,
        photometric,
        composite,
        cinematic,
        plateUpdate,
        mirrorBlit,
        debugGrid,
      ]) {
        pass.dispose();
      }
    },
  };
}

export type Pipeline = ReturnType<typeof createPipeline>;
