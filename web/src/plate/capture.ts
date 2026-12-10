import { CAP, coverCrop } from "../frame";
import type { MedianReply, MedianRequest } from "./median.worker";

export interface PlateImage {
  width: number;
  height: number;
  rgba: Uint8ClampedArray<ArrayBuffer>;
}

const CAPTURE_SHARE = 0.5; // of the progress bar; the median takes the rest

/** Per-pixel median of `n` camera frames, computed in a worker. */
export async function capturePlate(
  video: HTMLVideoElement,
  n: number,
  intervalMs: number,
  onProgress: (progress: number) => void,
): Promise<PlateImage> {
  const canvas = new OffscreenCanvas(CAP.width, CAP.height);
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("No 2D canvas for the background capture");

  const frames: ArrayBuffer[] = [];
  for (let i = 0; i < n; i++) {
    const crop = coverCrop(video);
    context.drawImage(video, crop.x, crop.y, crop.width, crop.height, 0, 0, CAP.width, CAP.height);
    frames.push(context.getImageData(0, 0, CAP.width, CAP.height).data.buffer);
    onProgress((CAPTURE_SHARE * (i + 1)) / n);
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }

  const worker = new Worker(new URL("./median.worker.ts", import.meta.url), { type: "module" });
  try {
    return await new Promise<PlateImage>((resolve, reject) => {
      worker.onerror = (event) => {
        reject(new Error(`Background capture failed: ${event.message}`));
      };
      worker.onmessage = (event: MessageEvent<MedianReply>) => {
        const reply = event.data;
        if (reply.type === "progress") {
          onProgress(CAPTURE_SHARE + (1 - CAPTURE_SHARE) * (reply.done / reply.total));
        } else {
          const rgba = new Uint8ClampedArray(reply.rgba);
          resolve({ width: reply.width, height: reply.height, rgba });
        }
      };
      const request: MedianRequest = { type: "median", ...CAP, frames };
      worker.postMessage(request, { transfer: frames });
    });
  } finally {
    worker.terminate();
  }
}
