// Frame geometry shared by everything that reads the camera.
export const CAP = { width: 1280, height: 720 };
export const PROC = { width: 640, height: 360 };

export interface Crop {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** The centred 16:9 part of the video, so a 4:3 camera is cropped rather than stretched. */
export function coverCrop(video: HTMLVideoElement): Crop {
  const { videoWidth: w, videoHeight: h } = video;
  const width = Math.min(w, (h * CAP.width) / CAP.height);
  const height = Math.min(h, (w * CAP.height) / CAP.width);
  return { x: (w - width) / 2, y: (h - height) / 2, width, height };
}
