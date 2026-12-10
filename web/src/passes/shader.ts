import type { GlEnv } from "../gl/context";
import { createProgram, type Program } from "../gl/program";
import vertex from "../shaders/fullscreen.vert.glsl?raw";
import lab from "../shaders/lab.glsl?raw";

export function createPassProgram(env: GlEnv, fragment: string, name: string): Program {
  return createProgram(env.gl, vertex, fragment.replace("//#include lab", lab), name);
}
