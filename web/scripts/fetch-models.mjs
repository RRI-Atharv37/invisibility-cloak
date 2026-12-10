// Puts the segmentation model and the MediaPipe WASM files under public/, so the demo serves
// everything from its own origin.
import { copyFile, mkdir, readdir, rename, stat, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const web = join(dirname(fileURLToPath(import.meta.url)), "..");
const MODEL = "selfie_segmenter_landscape.tflite";
// The same commit the Python app pins in cloak/assets.py.
const MODEL_URL = `https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Landscape/resolve/f04c07a5598479d0b03c796c0806329e9fab4082/${MODEL}`;
const WASM_SOURCE = join(web, "node_modules", "@mediapipe", "tasks-vision", "wasm");
const WASM_TARGET = join(web, "public", "mediapipe", "1.3.0");

const exists = (path) =>
  stat(path).then(
    () => true,
    (error) => {
      if (error.code === "ENOENT") return false;
      throw error;
    },
  );

const modelPath = join(web, "public", "models", MODEL);
if (!(await exists(modelPath))) {
  const response = await fetch(MODEL_URL);
  if (!response.ok) throw new Error(`Model download failed: HTTP ${response.status}`);
  await mkdir(dirname(modelPath), { recursive: true });
  // Renamed into place so an interrupted download is not mistaken for the model.
  await writeFile(`${modelPath}.part`, new Uint8Array(await response.arrayBuffer()));
  await rename(`${modelPath}.part`, modelPath);
}

await mkdir(WASM_TARGET, { recursive: true });
for (const file of await readdir(WASM_SOURCE)) {
  const target = join(WASM_TARGET, file);
  if (!(await exists(target))) await copyFile(join(WASM_SOURCE, file), target);
}
